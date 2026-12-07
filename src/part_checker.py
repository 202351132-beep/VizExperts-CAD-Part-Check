"""
CAD-vs-Real part presence checker  (VizExperts AI Developer Intern assignment, Problem 1)

Given
  * a photo of a physical assembly            (real image)
  * a render of the CAD model from the same view (CAD image)
  * a stencil mask rendered from the CAD model   (pixel value = part id)
  * a JSON mapping part names -> stencil value
decide for every part listed in the JSON whether it is present in the real image.

Each part gets one of these statuses:
  PRESENT      - the real image shows the part's CAD outline and it looks normal
  ABSENT       - no evidence of the part where the CAD says it should be
  SUSPECT      - something is there, but it looks unlike its identical sibling parts
                 (e.g. damaged / defaced / wrong part); flagged for a human
  NOT_IN_VIEW  - the part is listed in the JSON but hidden in this camera view
                 (0 or too few visible pixels in the mask), so it cannot be verified

Approach (no training data needed, so it is fully explainable):
  1. Shape evidence (R): the mask gives each part's exact expected outline. We look for
     real-image edges lying on that outline whose direction agrees with the outline
     ("oriented chamfer matching"). A small translation + rotation search absorbs
     slight CAD/photo misalignment and the fact that bolts/nuts can sit at any
     rotation about their own axis.
  2. Surround contrast (B): a missing part usually reveals the surface behind it, so
     the region looks like the ring around it.
  3. Sibling consistency: assemblies repeat parts (5 identical bolts ...). Shape
     evidence is compared with the best sibling, and appearance is compared with
     siblings that are already confirmed present. This catches empty holes and
     defaced parts that the absolute checks miss.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

# ----------------------------------------------------------------------------- config
NB = 8                      # edge-orientation bins over [0, 180)
EDGE_TOL_PX = 2.5           # an outline point is "supported" if a matching edge is this close
ROT_SEARCH_DEG = 30         # +/- rotation search for compact parts (bolt heads, nuts, washers)
LARGE_PART_FRAC = 0.05      # parts bigger than 5% of the image are treated as "bodies" (no rotation)

R_ABSENT = 0.15             # shape evidence below this -> ABSENT
B_ABSENT = 0.08             # region indistinguishable from its surroundings -> ABSENT
R_REL_ABSENT = 0.55         # shape evidence < 55% of best sibling (needs >= 3 siblings) -> ABSENT
Z_SUSPECT = 2.5             # appearance outlier vs confirmed-present siblings -> SUSPECT
MIN_SIBLINGS_FOR_REL = 3

STATUS_COLORS_BGR = {
    "PRESENT": (60, 200, 60),
    "ABSENT": (40, 40, 235),
    "SUSPECT": (0, 170, 255),
    "NOT_IN_VIEW": (160, 160, 160),
}


@dataclass
class PartResult:
    name: str
    stencil: int
    part_type: str
    visible_px: int
    status: str = "NOT_IN_VIEW"
    confidence: float = 0.0
    shape_evidence: float | None = None
    shape_vs_best_sibling: float | None = None
    surround_contrast: float | None = None
    sibling_outlier_z: float | None = None
    best_offset_px: tuple | None = None
    best_rotation_deg: int | None = None
    bbox_xywh: tuple | None = None
    reason: str = ""
    _mask: np.ndarray | None = field(default=None, repr=False)


# ----------------------------------------------------------------------------- io
def load_inputs(real_p, cad_p, mask_p, json_p):
    real = cv2.imread(real_p, cv2.IMREAD_COLOR)
    cad = cv2.imread(cad_p, cv2.IMREAD_COLOR) if cad_p else None
    m = cv2.imread(mask_p, cv2.IMREAD_UNCHANGED)
    if real is None or m is None:
        raise FileNotFoundError(f"Could not read {real_p} or {mask_p}")
    if m.ndim == 3:                       # stencil id is stored in one channel; others are 0
        m = m[..., :3].max(axis=2)
    if m.shape[:2] != real.shape[:2]:
        print(f"[warn] mask {m.shape[:2]} != real {real.shape[:2]}; resizing mask (nearest)")
        m = cv2.resize(m, (real.shape[1], real.shape[0]), interpolation=cv2.INTER_NEAREST)
    if cad is not None and cad.shape[:2] != real.shape[:2]:
        cad = cv2.resize(cad, (real.shape[1], real.shape[0]))
    with open(json_p) as f:
        j = json.load(f)
    parts = next(iter(j.values())) if isinstance(j, dict) else j
    return real, cad, m, parts


def part_type(name: str) -> str:
    """'large_washer_5' -> 'large_washer', 'Bolts_M8_4' -> 'bolts_m8', '...BRep_1.019' -> '...brep_1'."""
    return re.sub(r"[\s._-]\d+$", "", name.strip()).lower()


def clean_mask(binm: np.ndarray) -> np.ndarray:
    """Remove the anti-aliasing speckle that the renderer leaves along other parts' borders."""
    b = cv2.morphologyEx(binm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if n <= 1:
        return np.zeros(binm.shape, bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= max(20, 0.05 * areas.max())]
    return np.isin(lab, keep)


# ----------------------------------------------------------------------------- cues
def oriented_edge_distance_maps(gray_crop, floor=12.0):
    """Canny edges split into orientation bins; one distance transform per bin."""
    g = cv2.GaussianBlur(gray_crop, (0, 0), 1.6).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    hi = max(2 * floor, float(np.percentile(mag, 85)))   # adaptive, with a floor so flat paint gives no edges
    lo = max(floor, 0.4 * hi)
    edges = cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), lo, hi, L2gradient=True) > 0
    b = ((np.degrees(np.arctan2(gy, gx)) % 180.0) / (180 / NB)).astype(int) % NB
    dts = []
    for k in range(NB):  # allow +/- one bin (~22 deg) of orientation slack
        sel = edges & ((b == k) | (b == (k - 1) % NB) | (b == (k + 1) % NB))
        dts.append(cv2.distanceTransform((~sel).astype(np.uint8), cv2.DIST_L2, 3))
    return np.stack(dts), edges


def outline_with_normals(sub_mask):
    f = cv2.GaussianBlur(sub_mask.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    outline = cv2.morphologyEx(sub_mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    cy, cx = np.where(outline)
    nb = ((np.degrees(np.arctan2(gy[cy, cx], gx[cy, cx])) % 180.0) / (180 / NB)).astype(int) % NB
    return cy, cx, nb


def shape_evidence(dts, cy, cx, nb, r, rot, ctr):
    """Best fraction of outline points supported by an aligned real edge, over shifts/rotations."""
    h, w = dts.shape[1:]
    best = (0.0, 0, 0, 0)
    step = max(1, r // 6)
    yc, xc = ctr
    for a in (range(-rot, rot + 1, 5) if rot else [0]):
        t = np.radians(a)
        c, s = np.cos(t), np.sin(t)
        ry = yc + s * (cx - xc) + c * (cy - yc)
        rx = xc + c * (cx - xc) - s * (cy - yc)
        rb = ((nb * (180 / NB) + a) % 180 / (180 / NB)).astype(int) % NB
        for dy in range(-r, r + 1, step):
            for dx in range(-r, r + 1, step):
                yy = np.round(ry + dy).astype(int)
                xx = np.round(rx + dx).astype(int)
                ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
                sc = float((dts[rb[ok], yy[ok], xx[ok]] <= EDGE_TOL_PX).sum()) / len(cy)
                if sc > best[0]:
                    best = (sc, dx, dy, a)
    return best


def surround_contrast(lab_crop, edges, sub, other_parts):
    d = 2 * np.sqrt(sub.sum() / np.pi)
    k = int(max(5, 0.25 * d)) | 1
    ring = (cv2.dilate(sub.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~sub & ~other_parts
    if ring.sum() < 50:
        return None
    lc = lab_crop.astype(float)
    mi, mr = lc[sub].mean(0), lc[ring].mean(0)
    color = np.linalg.norm(mi - mr) / (lc[ring].std(0).mean() + 3)
    texture = 5 * abs(edges[sub].mean() - edges[ring].mean())
    return float(color + texture)


def appearance_descriptor(lab_crop, sub):
    """Rotation-invariant: radial lightness profile + spread/texture statistics."""
    ys, xs = np.where(sub)
    rr = np.hypot(ys - ys.mean(), xs - xs.mean())
    rr = rr / (rr.max() + 1e-6)
    L = lab_crop[..., 0][sub].astype(float)
    prof = []
    for i in range(6):
        sel = (rr >= i / 6) & (rr < (i + 1) / 6)
        prof.append(L[sel].mean() if sel.any() else L.mean())
    lap = np.abs(cv2.Laplacian(lab_crop[..., 0], cv2.CV_32F)[sub]).mean() * 4
    p10, p50, p90 = np.percentile(L, [10, 50, 90])
    return np.array(prof + [L.std(), lap, p50 - p10, p90 - p50])


DESC_SCALE = np.array([3] * 6 + [2, 2, 3, 3], float)  # noise floor per descriptor dimension


# ----------------------------------------------------------------------------- main logic
def analyse(real, mask, parts):
    H, W = mask.shape
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB)
    min_px = max(150, int(1.5e-5 * H * W))

    results, all_parts = [], np.zeros((H, W), bool)
    for p in parts:
        pm = clean_mask(mask == int(p["StencilValue"]))
        all_parts |= pm
        results.append(PartResult(p["Name"], int(p["StencilValue"]), part_type(p["Name"]), int(pm.sum()), _mask=pm))

    descs = {}
    for r in results:
        if r.visible_px == 0:
            r.reason = "part is not visible in this CAD view (0 mask pixels)"
            continue
        ys, xs = np.where(r._mask)
        r.bbox_xywh = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        if r.visible_px < min_px:
            r.reason = f"only {r.visible_px}px visible (< {min_px}); too small to verify"
            continue
        d = 2 * np.sqrt(r.visible_px / np.pi)
        large = r.visible_px > LARGE_PART_FRAC * H * W
        pad = int(0.6 * d) + 20 if not large else 40
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        sub = r._mask[y0:y1, x0:x1]
        dts, edges = oriented_edge_distance_maps(gray[y0:y1, x0:x1])
        cy, cx, nb = outline_with_normals(sub)
        sr = int(max(4, 0.06 * d)) if not large else 8
        R, dx, dy, ang = shape_evidence(dts, cy, cx, nb, sr, 0 if large else ROT_SEARCH_DEG,
                                        (ys.mean() - y0, xs.mean() - x0))
        r.shape_evidence, r.best_offset_px, r.best_rotation_deg = round(R, 3), (dx, dy), ang
        if not large:
            B = surround_contrast(lab[y0:y1, x0:x1], edges, sub, all_parts[y0:y1, x0:x1] & ~sub)
            r.surround_contrast = None if B is None else round(B, 3)
            descs[r.stencil] = appearance_descriptor(lab[y0:y1, x0:x1], sub)
        r.status = "PRESENT"   # provisional; refined below

    # ---- absolute checks
    for r in results:
        if r.status != "PRESENT":
            continue
        if r.shape_evidence < R_ABSENT:
            r.status, r.reason = "ABSENT", f"almost no real edges on the CAD outline (R={r.shape_evidence:.2f})"
        elif r.surround_contrast is not None and r.surround_contrast < B_ABSENT:
            r.status, r.reason = "ABSENT", f"region looks identical to its surroundings (B={r.surround_contrast:.2f})"

    # ---- sibling checks (same part type, similar visible size)
    groups = defaultdict(list)
    for r in results:
        if r.shape_evidence is not None and r.stencil in descs:
            groups[r.part_type].append(r)

    def similar(a, b):
        return 0.36 < a.visible_px / b.visible_px < 2.8   # ~0.6x-1.67x in diameter

    for r in results:
        if r.status != "PRESENT" or r.stencil not in descs:
            continue
        sib = [s for s in groups[r.part_type] if s.stencil != r.stencil and similar(s, r)]
        if len(sib) + 1 >= MIN_SIBLINGS_FOR_REL:
            best = max([s.shape_evidence for s in sib] + [r.shape_evidence])
            r.shape_vs_best_sibling = round(r.shape_evidence / best, 3)
            if r.shape_vs_best_sibling < R_REL_ABSENT:
                r.status = "ABSENT"
                r.reason = (f"outline evidence is only {100 * r.shape_vs_best_sibling:.0f}% of its best sibling "
                            f"(likely an empty hole / missing part)")

    for r in results:
        if r.status != "PRESENT" or r.stencil not in descs:
            continue
        peers = [s for s in groups[r.part_type]
                 if s.stencil != r.stencil and s.status == "PRESENT" and similar(s, r)]
        if len(peers) >= 2:
            P = np.stack([descs[s.stencil] for s in peers])
            med = np.median(P, 0)
            mad = np.median(np.abs(P - med), 0) + DESC_SCALE
            z = float(np.median(np.abs(descs[r.stencil] - med) / mad))
            r.sibling_outlier_z = round(z, 2)
            if z > Z_SUSPECT:
                r.status = "SUSPECT"
                r.reason = f"shape is there but appearance differs from {len(peers)} identical parts (z={z:.1f})"

    # ---- confidence: how far the deciding score is from its threshold (0.5 = on the fence, ~1 = clear)
    for r in results:
        if r.status == "NOT_IN_VIEW":
            continue
        if r.status == "PRESENT":
            m = [r.shape_evidence / R_ABSENT - 1]
            if r.surround_contrast is not None:
                m.append(r.surround_contrast / B_ABSENT - 1)
            if r.shape_vs_best_sibling is not None:
                m.append(r.shape_vs_best_sibling / R_REL_ABSENT - 1)
            if r.sibling_outlier_z is not None:
                m.append(Z_SUSPECT / max(r.sibling_outlier_z, 1e-3) - 1)
            margin = min(m)
            if not r.reason:
                r.reason = "CAD outline found in the real image"
        elif r.status == "ABSENT":
            m = [R_ABSENT / max(r.shape_evidence, 1e-3) - 1]
            if r.surround_contrast is not None:
                m.append(B_ABSENT / max(r.surround_contrast, 1e-3) - 1)
            if r.shape_vs_best_sibling is not None:
                m.append(R_REL_ABSENT / max(r.shape_vs_best_sibling, 1e-3) - 1)
            margin = max(m)
        else:  # SUSPECT
            margin = r.sibling_outlier_z / Z_SUSPECT - 1
        r.confidence = round(float(0.5 + 0.5 * np.tanh(2 * margin)), 2)
    return results


# ----------------------------------------------------------------------------- visualisation
def _put_label(img, text, org, color, scale):
    th = max(1, int(round(scale * 2)))
    (tw, tht), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    x = int(np.clip(x, 0, img.shape[1] - tw - 6))
    y = int(np.clip(y, tht + 6, img.shape[0] - 4))
    cv2.rectangle(img, (x - 3, y - tht - 5), (x + tw + 3, y + bl), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw(base, results, show, title, tint=0.45):
    out = base.copy()
    H, W = out.shape[:2]
    scale = max(0.6, W / 2600)
    thick = max(2, int(W / 900))
    for r in results:
        if r.status not in show or r._mask is None or r.visible_px == 0 or r.status == "NOT_IN_VIEW":
            continue
        col = np.array(STATUS_COLORS_BGR[r.status], float)
        if r.visible_px > LARGE_PART_FRAC * H * W:
            col_t = 0.15  # keep big bodies light so small parts stay readable
        else:
            col_t = tint
        out[r._mask] = (1 - col_t) * out[r._mask] + col_t * col
        cnts, _ = cv2.findContours(r._mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, STATUS_COLORS_BGR[r.status], thick, cv2.LINE_AA)
    placed = []  # simple label collision avoidance: nudge a label left until it no longer overlaps
    for r in sorted(results, key=lambda r: -r.visible_px):
        if r.status not in show or r.bbox_xywh is None or r.status == "NOT_IN_VIEW":
            continue
        if r.visible_px > LARGE_PART_FRAC * H * W:
            continue
        x, y, w, h = r.bbox_xywh
        text = f"#{r.stencil}"
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(round(scale * 2))))
        lx, ly = x, y - 6
        for _ in range(20):
            box = (lx - 3, ly - tht - 5, lx + tw + 3, ly + 5)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
            lx -= tw + 10
        placed.append((lx - 3, ly - tht - 5, lx + tw + 3, ly + 5))
        _put_label(out, text, (lx, ly), STATUS_COLORS_BGR[r.status], scale)
    _put_label(out, title, (15, int(45 * scale)), (255, 255, 255), scale * 1.3)
    return out


def make_report_panel(real, cad, results, case_name, max_w=2400):
    present = [r for r in results if r.status == "PRESENT"]
    absent = [r for r in results if r.status in ("ABSENT", "SUSPECT")]
    a = draw(real, results, {"PRESENT"}, "REAL: parts PRESENT")
    b = draw(cad, results, {"PRESENT"}, "CAD: parts PRESENT in real") if cad is not None else None
    c = draw(real, results, {"ABSENT", "SUSPECT"}, "REAL: parts ABSENT / SUSPECT")
    d = draw(cad, results, {"ABSENT", "SUSPECT"}, "CAD: where the missing parts should be") if cad is not None else None
    tiles = [[a, b], [c, d]] if cad is not None else [[a], [c]]
    rows = [np.hstack(t) for t in tiles]
    grid = np.vstack(rows)
    s = max_w / grid.shape[1]
    grid = cv2.resize(grid, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    # legend / table
    lines = [(f"{case_name}:  {len(present)} present,  "
              f"{sum(r.status == 'ABSENT' for r in results)} absent,  "
              f"{sum(r.status == 'SUSPECT' for r in results)} suspect,  "
              f"{sum(r.status == 'NOT_IN_VIEW' for r in results)} not in view (of {len(results)} listed)", (255, 255, 255))]
    for r in sorted(results, key=lambda r: ["ABSENT", "SUSPECT", "PRESENT", "NOT_IN_VIEW"].index(r.status)):
        if r.status == "NOT_IN_VIEW":
            continue
        lines.append((f"#{r.stencil:<3d} {r.status:8s} conf {r.confidence:.2f}  {r.name[:44]:44s}  {r.reason[:80]}",
                      STATUS_COLORS_BGR[r.status]))
    niv = [f"#{r.stencil}" for r in results if r.status == "NOT_IN_VIEW"]
    if niv:
        lines.append(("Not verifiable from this view: " + ", ".join(niv), STATUS_COLORS_BGR["NOT_IN_VIEW"]))
    lh = 30
    table = np.full((lh * len(lines) + 20, grid.shape[1], 3), 25, np.uint8)
    for i, (t, col) in enumerate(lines):
        cv2.putText(table, t, (15, 30 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 1, cv2.LINE_AA)
    return np.vstack([grid, table])


def save_outputs(out_dir, case_name, real, cad, results):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, case_name)
    cv2.imwrite(stem + "_report.jpg", make_report_panel(real, cad, results, case_name), [cv2.IMWRITE_JPEG_QUALITY, 90])
    small = lambda im: cv2.resize(im, None, fx=min(1, 1600 / im.shape[1]), fy=min(1, 1600 / im.shape[1]), interpolation=cv2.INTER_AREA)
    cv2.imwrite(stem + "_real_present.jpg", small(draw(real, results, {"PRESENT"}, "REAL: present")))
    cv2.imwrite(stem + "_real_absent.jpg", small(draw(real, results, {"ABSENT", "SUSPECT"}, "REAL: absent / suspect")))
    if cad is not None:
        cv2.imwrite(stem + "_cad_present.jpg", small(draw(cad, results, {"PRESENT"}, "CAD: present")))
        cv2.imwrite(stem + "_cad_absent.jpg", small(draw(cad, results, {"ABSENT", "SUSPECT"}, "CAD: absent / suspect")))
    rows = []
    for r in results:
        d = asdict(r)
        d.pop("_mask", None)
        rows.append(d)
    with open(stem + "_report.json", "w") as f:
        json.dump({"case": case_name, "parts": rows}, f, indent=2)
    with open(stem + "_report.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


# ----------------------------------------------------------------------------- cli
def discover(folder):
    """Supports both the shared data naming (BG/FG/Mask/0000.json) and the email naming (_Real/_CAD/_Mask/_PartNames...)."""
    def first(*pats):
        for p in pats:
            hits = sorted(glob.glob(os.path.join(folder, p)))
            if hits:
                return hits[0]
        return None
    return dict(
        real=first("*_Real.jp*g", "*_Real.png", "BG_*.png", "BG_*.jp*g"),
        cad=first("*_CAD.png", "FG_*.png", "FG_*.jp*g"),
        mask=first("*_Mask.png", "*_Mask.bmp", "Mask*.bmp", "Mask*.png"),
        json=first("*_PartNamesToPixelMap.json", "*.json"),
    )


def main():
    ap = argparse.ArgumentParser(description="Check which CAD parts are present in a real photo.")
    ap.add_argument("--dir", help="folder with real/CAD/mask/json (auto-discovered)")
    ap.add_argument("--real", help="real photo (overrides --dir discovery)")
    ap.add_argument("--cad", help="CAD render")
    ap.add_argument("--mask", help="stencil mask")
    ap.add_argument("--json", help="part-name -> stencil JSON")
    ap.add_argument("--name", help="case name used for output files")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    f = discover(a.dir) if a.dir else {}
    real_p, cad_p = a.real or f.get("real"), a.cad or f.get("cad")
    mask_p, json_p = a.mask or f.get("mask"), a.json or f.get("json")
    if not (real_p and mask_p and json_p):
        ap.error("need a real image, a mask and a json (via --dir or explicit paths)")
    name = a.name or os.path.splitext(os.path.basename(real_p))[0]

    real, cad, mask, parts = load_inputs(real_p, cad_p, mask_p, json_p)
    results = analyse(real, mask, parts)
    save_outputs(a.out, name, real, cad, results)

    print(f"\n=== {name} ===")
    for r in results:
        if r.status == "NOT_IN_VIEW":
            continue
        print(f"  #{r.stencil:<3d} {r.status:8s} conf={r.confidence:.2f}  {r.name:42s} {r.reason}")
    niv = [f"#{r.stencil}" for r in results if r.status == "NOT_IN_VIEW"]
    print(f"  not verifiable from this view: {', '.join(niv) if niv else 'none'}")
    print(f"  outputs -> {os.path.abspath(a.out)}/{name}_*")


if __name__ == "__main__":
    main()
