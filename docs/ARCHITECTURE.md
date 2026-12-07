# Problem Statement 2: Architecture for location and dimension verification

**Goal:** for every part that Problem 1 marked as present, decide whether it is
**at the correct location** and has the **correct dimensions** compared with the CAD model.

Problem 1 asks whether a part is there. Problem 2 asks whether it is where the
design says it should be, at the size the design says it should be. The jump in
difficulty is **measurement**: we now need numbers in millimetres with a known
error bar, so the whole pipeline is built around a calibrated camera and a
CAD-to-photo registration that we can trust.

![Pipeline diagram](architecture.png)

---

## 1. Inputs

| Input | Why it is needed |
|---|---|
| Real photo(s) of the assembly | The thing being inspected |
| CAD model (STEP/mesh) with part tree, **not just a render** | Gives true 3D geometry, nominal dimensions and positions in mm |
| Design tolerances per part (from drawings / PMI / a config file) | Defines what counts as "correct" (e.g. bolt position ±1.5 mm) |
| Camera intrinsics (one-off checkerboard calibration) | Converts pixels into rays, and with depth or known geometry into mm |
| Optional: a second view or a depth camera | Needed for out-of-plane errors and true 3D dimensions |

The data given in this assignment (render, stencil mask, JSON) is exactly what
stage 2 below generates automatically from the CAD model, so the Problem 1 code
plugs straight into this design.

---

## 2. Pipeline

### Stage 1: Capture and pre-processing
* Fixed inspection station (jig + fixed camera + diffuse lighting) wherever
  possible. Repeatable viewpoints make everything downstream simpler and more
  accurate.
* Undistort using camera intrinsics; normalise exposure / white balance.

### Stage 2: Global pose estimation (CAD to photo registration)
This is the core step. We need the 6-DoF pose of the **main body** (box /
frame) relative to the camera.

1. **Coarse pose**: known fixture pose, or a learned pose estimator
   (e.g. FoundationPose / MegaPose-style render-and-compare), or 2D-3D
   keypoint matching (SuperPoint + LightGlue between the render and the photo,
   then PnP + RANSAC).
2. **Refinement**: render-and-compare optimisation. Render the CAD at the
   current pose, compare edges / silhouette with the photo (the same oriented
   edge matching used in Problem 1), and update the pose (Gauss-Newton or a
   differentiable renderer).
3. Pose is estimated from **large, rigid, reliably-present parts only** (the
   body, the side covers), never from the small parts we are about to judge.
   Otherwise a misplaced bolt would pull the pose towards itself and hide its
   own error.

Output: the camera pose, plus a re-rendered **stencil mask, depth map and
render** of the CAD at that exact pose. Each part's *expected* 2D outline,
centroid and size now has a known 3D meaning.

### Stage 3: Per-part observation (where is the part really?)
For each part that Problem 1 marked as PRESENT:

1. Crop an ROI around the expected location, enlarged by the search tolerance.
2. Find the part's **observed** outline in the photo:
   * classical: local edge-based template matching of the part's own CAD
     silhouette over translation / rotation / scale (an extension of the
     search already in `part_checker.py`);
   * learned (production): an instance-segmentation model (e.g. Mask R-CNN /
     YOLO-seg / SAM prompted with the expected box) trained on **synthetic
     renders from the CAD**, with domain randomisation (textures, lights,
     backgrounds) so that no manual labelling is needed.
3. Optionally do a **per-part 6-DoF refinement**: start the part at its nominal
   pose relative to the body and let render-and-compare move only that part.
   The resulting pose delta *is* the placement error.

### Stage 4: Measurement and comparison with the CAD
Everything is compared in **millimetres**, not pixels:

| Check | How it is measured |
|---|---|
| **Location** | Back-project the observed centroid onto the known CAD surface the part sits on (ray-plane intersection using the pose), or use depth. Error = distance between observed and nominal position. |
| **Orientation** | From the per-part pose (e.g. a tilted bracket). Ignored for rotationally symmetric parts such as bolts, nuts and washers. Problem 1 already searches over this rotation for exactly that reason. |
| **Dimensions** | Fit geometric primitives to the observed outline (circle for washers, hexagon for bolt heads, rectangle for plates). Measure the across-flats / diameter / width / height in mm using the pose. Compare with CAD nominal ± tolerance. |
| **Wrong part** | A dimension that matches a *different* part in the catalogue (an M8 bolt where an M10 is expected) is reported as "wrong part", not only "out of tolerance". |

Scale comes from the registration: once the body's pose is known, every pixel on
a known CAD surface has a known size in mm. A reference fiducial / ArUco marker
on the fixture provides an independent scale check.

### Stage 5: Decision and uncertainty
* Each measurement carries an uncertainty (propagated from pose covariance +
  edge localisation error, about 0.5 px).
* Verdict per part: `OK`, `MISPLACED`, `WRONG_SIZE`, `WRONG_PART`, or
  `UNCERTAIN`. A part is UNCERTAIN when the measurement error bar is larger
  than the tolerance, which is a signal to add a view rather than guess.
* Report: overlay of nominal vs. observed outlines, an arrow showing the
  displacement vector, a per-part table (nominal, measured, error, tolerance,
  verdict), and JSON for an MES / quality database.

### Stage 6: Feedback loop
* Operator confirmations and corrections are stored and used to tune thresholds
  and fine-tune the segmentation model.
* Track measurement repeatability (gauge R&R) on known-good assemblies to
  validate that the system is actually accurate enough for the tolerances.

---

## 3. Worked example from this dataset

`BG_00_TestImage2.png` is exactly the Problem 2 case: the top-right bolt
and washer are **present but shifted** down-right. Problem 1 correctly says
PRESENT. The pipeline above would:

1. register the box (the bolt is excluded from pose estimation),
2. find the bolt's observed outline. Its best match is offset by tens of
   pixels from the CAD position,
3. convert the offset to mm on the front-plate plane and compare it with the
   hole-position tolerance, giving **MISPLACED**, with a displacement arrow drawn.

---

## 4. Key design decisions and trade-offs

| Decision | Reason |
|---|---|
| Estimate pose from big rigid parts only | Avoids a faulty small part corrupting the reference frame |
| Measure in mm, not pixels | Tolerances are defined in mm, and pixel size varies with depth and pose |
| Synthetic training data from CAD | Every part, every variant, zero labelling. Domain randomisation bridges render-to-photo gap |
| Explicit `UNCERTAIN` output | A single 2D view cannot measure out-of-plane errors. Better to ask for another view than to pass a bad part |
| Classical method first, learned later | The classical method works on day one with no data. Learned modules replace stages once data exists |

## 5. Limitations of a single 2D view
* Depth / out-of-plane displacement (a bolt not fully tightened) is weakly
  observable from one view. Use a second camera, structured light or a depth
  sensor for that.
* Reflective metal parts (washers, bolt heads) produce specular highlights.
  Diffuse lighting or cross-polarisation helps.
* Occluded parts can only be verified from another view. The system should
  plan the views needed so that every critical part is visible in at least one.
