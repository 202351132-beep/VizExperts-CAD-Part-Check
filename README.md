# CAD vs Real: Part Presence Check

VizExperts, AI Developer Intern assignment. Submitted by **Shreyash Borkar** (IIIT Vadodara, B.Tech CSE 2027).

* **Problem 1 (working code):** `src/part_checker.py` decides, for every part in
  the JSON, whether it is present in the real photo, and highlights present /
  absent parts on both the real and the CAD image.
* **Problem 2 (architecture):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) covers
  verifying that present parts are at the correct location and have the correct dimensions.

## Quick start

```bash
pip install -r requirements.txt          # opencv-python, numpy
# copy the provided sample data into ./data (same structure as the shared Drive folder:
#   data/BG_00*.png, data/FG_00.png, data/Mask_00_00.bmp, data/0000.json, data/TestCase2/...)
bash run_all.sh                          # runs all 5 provided test images -> outputs/
```

Single case:

```bash
python src/part_checker.py --dir data/TestCase2 --name case2 --out outputs
# or explicit files
python src/part_checker.py --real data/BG_00_TestImage.png --cad data/FG_00.png \
       --mask data/Mask_00_00.bmp --json data/0000.json --out outputs
```

`--dir` auto-detects both the file naming in the shared folder (`BG_*` = real,
`FG_*` = CAD render, `Mask*.bmp`, `*.json`) and the naming in the assignment email
(`*_Real.jpeg`, `*_CAD.png`, `*_Mask.png`, `*_PartNamesToPixelMap.json`).

### Outputs per case

| File | Content |
|---|---|
| `<case>_report.jpg` | 2x2 panel: present parts on real + CAD, absent/suspect parts on real + CAD, and a per-part table |
| `<case>_real_present.jpg`, `<case>_cad_present.jpg` | Requirement 1: parts present, highlighted green |
| `<case>_real_absent.jpg`, `<case>_cad_absent.jpg` | Requirement 2: parts absent highlighted red (and suspect ones amber); the CAD view shows where they *should* be |
| `<case>_report.json` / `.csv` | Every part: status, confidence, the scores behind the decision, a human-readable reason |

## Results on the provided data

| Test image | What was changed | Result |
|---|---|---|
| `BG_00.png` | nothing (reference) | all 14 verifiable parts **PRESENT**, 0 false alarms |
| `BG_00_TestImage.png` | top-right bolt + washer removed | bolt #24 and washer #10 **ABSENT**; everything else present |
| `BG_00_TestImage2.png` | top-right bolt + washer shifted | all **PRESENT** (correct for Problem 1; the shift is a Problem 2 location error) |
| `BG_00_TestImage3.png` | top-left bolt head scribbled over | bolt #25 **SUSPECT** (shape there, appearance wrong); its washer correctly **PRESENT** |
| `TestCase2/BG_00.png` | two top plate bolts missing (empty holes) | bolts #30, #31 **ABSENT**; bottom bolts and side bolts **PRESENT** |

Each part gets one of four statuses:

* **PRESENT** - CAD outline found in the photo and the part looks normal
* **ABSENT** - no evidence of the part where the CAD says it should be
* **SUSPECT** - something is there but it looks different from identical sibling parts (damaged / wrong / defaced), so it is sent to a human
* **NOT_IN_VIEW** - listed in the JSON but hidden from this camera angle (0 or too few mask pixels). It is reported honestly rather than guessed.

## How it works

**Key observation:** the stencil mask is rendered from the same viewpoint as the
photo and lines up with it almost pixel-for-pixel. So the mask tells us exactly
*where* every part should appear in the photo, and *what outline* it should have.
The problem becomes: "is the expected thing actually visible at the expected place?"

The CAD render and the photo look very different (colours, materials, lighting),
so comparing pixel colours between them directly (e.g. SSIM / difference image)
is unreliable. Instead the method uses **geometry (edges and their direction)**,
which survives that domain gap.

1. **Mask clean-up.** The renderer leaves anti-aliasing speckle of other part IDs
   along boundaries; a morphological opening + small-component removal fixes it.
2. **Shape evidence R (oriented chamfer matching).** For each point on the
   part's CAD outline, is there an edge in the real photo within 2.5 px *whose
   direction agrees with the outline*? R is the fraction of outline points that
   are supported. Checking direction stops random texture (bedsheet, scribbles)
   from counting as evidence. A small translation search (about 6% of part size)
   absorbs slight misalignment, and a ±30° rotation search handles bolts and nuts,
   which can sit at any rotation about their own axis and still be correctly fitted.
3. **Surround contrast B.** When a part is missing, you see the surface behind
   it, so the region looks like the ring around it (Lab colour + edge density).
4. **Sibling consistency.** Assemblies repeat parts (5 identical bolts, 5 washers).
   * *Shape vs best sibling:* an empty hole still has some edges, but far fewer
     on the bolt's outline than a real bolt has. If R is under 55% of the best
     sibling's R (groups of 3+), the part is ABSENT.
   * *Appearance outlier:* a rotation-invariant descriptor (radial brightness
     profile + texture statistics) is compared with siblings that are
     **already confirmed present**, using a robust median/MAD z-score. Comparing
     only against confirmed siblings matters: in TestCase2, 2 of 4 bolts are
     missing, and a plain median would make the good bolts look like outliers.

**Decision rules:** `R < 0.15` or `B < 0.08` gives ABSENT; shape under 55% of the
best sibling gives ABSENT; appearance z > 2.5 gives SUSPECT; otherwise PRESENT.
Confidence reflects how far the deciding score is from its threshold.

### Why classical CV and not a neural network?
* No labelled training data was provided, and the method needs none.
* Every decision is explainable (the report states *why*: "almost no real edges on the CAD outline", "40% of its best sibling").
* Runs on CPU in a few seconds per image.
* A learned component (e.g. DINOv2 feature similarity or a segmentation model trained on synthetic CAD renders) is the natural upgrade and is described in the Problem 2 architecture.

### Limitations (honest)
* Assumes the CAD render/mask is already aligned with the photo, as in the provided
  data. For arbitrary photos a pose-estimation step is needed first (Problem 2, stage 2).
* Thresholds were set on the 5 provided images. More labelled examples are needed
  to calibrate them properly (a precision/recall curve per part type).
* A part with no siblings that leaves a very similar-looking hole could be missed.
  The relative-to-sibling check only applies to groups of 3+.
* Parts hidden in this view cannot be verified; they are reported as NOT_IN_VIEW.

## Repository layout

```
src/part_checker.py     Problem 1 implementation (single file, documented)
run_all.sh              runs all provided test cases
data/                   put the provided sample data here (BG_00*.png, FG_00.png, Mask_00_00.bmp, 0000.json, TestCase2/)  - not included to keep the zip small
outputs/                generated reports (images, JSON, CSV)
docs/ARCHITECTURE.md    Problem 2 architecture
docs/architecture.png   Problem 2 diagram
```
