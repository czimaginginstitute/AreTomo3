# 3D feature-based tilt-angle refinement

## Context
Beam-induced motion can move each image's true tilt angle 2–3° from nominal, and AreTomo3 never refines per-tilt angles. The idea is to detect high-contrast features in an intermediate 3D volume, giving each a real (x, y, z), then find the per-tilt corrections δθ_t that maximize the summed standard deviation (sigma) of the 3D densities around all features.

This revision applies four requests:
1. The feature-based alignment sits **after global alignment and before patch alignment**.
2. Steps 1–2 run **between the second `mRefineAlign()` and `mPatchAlign()`** in `CAreTomoMain::mAlign`.
3. The code lives in its own folder, **`AreTomo/FeatAlign/`**.
4. The 3D coordinates and the intermediate volume are **saved for offline review**.

**Status (2026-12-23):** Phase 1 is committed. Phase 2 is implemented, uncommitted, and was run by the user on five series (see Phase 2). Phase 1 was then revised at the user's request: SART instead of WBP, 15 Å instead of 10 Å voxels, and only dark density in the score. Phase 2 was then revised too: corrections limited to ±3°, tilt order kept, accepted if the score improves by 0.5%. **Both revisions are uncommitted and have not been built or run by the user yet.** `-RefineTilt 1` and `2` do not change the alignment.

## Merit (summary)
Worth doing:
- The error is not modelled today. AreTomo3 refines one tilt axis and one alpha offset, never a per-tilt angle.
- The signal is several pixels at alignment binning for |θ| ≳ 30°, or for features well away from the mid-plane.
- Corrections of neighbouring tilt angles are linked by a kernel whose strength is learned from each series.

Risks:
- Low-tilt angles are only observable through z spread. Thin lamellae give a weak signal there, so the regularization carries them.
- Non-rigid doming is not modelled.
- A correction that varies smoothly with tilt is hardly determined by the data.
- The gain over current patch alignment must be measured (see Verification).

## Flow in `mAlign`
```
mCalcThickness(); mRefineAlign();   // existing global alignment
mFeatAlign();                       // NEW: 1 = detect, 2 = also solve,
                                    //      3 = also apply
  mProjAlign();                     // only if new angles were applied
mPatchAlign();                      // existing, unchanged
```
`mFeatAlign()` returns at once unless `-RefineTilt` is set. It also runs when `-AtPatch` is 0 0.

`-RefineTilt`: 0 = off (default), 1 = detect and save only. 2 = also refine tilt angles and report them. 3 = also apply them.

## Phase 1

### Step 1 – Intermediate volume (`CGenVolume`)
- Follow `Recon/CCalcVolThick.cpp::DoIt`: `Correct::CCorrTomoStack` (global alignment only, 0 patches) → `Recon::CDoSartRecon::DoIt` (all tilts; iterations and tilts per subset from `-Sart`, default 20 3) → `FlipVol(true)`.
- **SART instead of WBP** (user, 2026-12-23): it enforces positivity. A warning is printed if more than 10% of the voxels are zero, which means that the tilt images are not positive.
- Bin to about 15 Å/px, enough for the 100 Å short limit of the band-pass: `fBin = max(1, 15 / pixel size)`. Take the actual x and y binning from `CCorrTomoStack::GetBinning`, because sizes are rounded to even numbers. z uses the x binning.
- **The slab may be off-centre.** The volume is centred on the rotation axis, so use `volZ = m_iThickness + 2·|m_iOffsetZ| + margin` (margin 200 Å, i.e. 100 Å per side), not thickness + margin.
- Set `m_fPixSize` on the volume; the reconstruction does not do it.
- `GBackProj` (SART) reads the projection at x, `GBackProjWbp` at x + 0.5. `CFeatGeom::VoxToCent` and `GTargetSigma.cu` follow SART. They must be changed together if the reconstruction is changed again.

### Step 2 – 3D feature detection (`CDetectFeatures3D` + GPU kernels)
**Why it was replaced.** The first detector looked for small, compact, dense spots. On `Position_12_7` it missed most of the visible virus-like particles. The detector must work on any sample, so it must not depend on a particle size or shape. The new score asks whether the box around a voxel contains enough structure to fix its position in both x and y.

**Score**
1. **Band-pass:** 100–1000 Å (difference of Gaussians), set by the user on 2026-12-22; it was 60–2000 Å at first. The long limit keeps large features from being hollowed out.
2. **Dark density only:** values above 0 are set to 0, because dense features have low intensities. SART alone does not provide this, since the band-pass removes the average and makes half of the voxels negative again.
3. **Slopes:** `Gx = [V(x+1) − V(x−1)] / 2`, same for Gy. Two voxels each; V is already smoothed by the 100 Å low-pass.
4. **Average over the box:** Gxx, Gyy, Gxy are Gaussian-weighted means of Gx·Gx, Gy·Gy, Gx·Gy (not second derivatives). σ = box/4 in x–y (80 Å) and box/8 in z (40 Å). At 15 Å/voxel and ±3σ this sums 33 × 33 × 17 = 18,513 voxels. It is done one axis at a time.
5. **Eigenvalues** of [[Gxx, Gxy], [Gxy, Gyy]]: λ = (Gxx + Gyy)/2 ± √(((Gxx − Gyy)/2)² + Gxy²). The raw score is the smaller one, λ2.
6. **Normalize:** score = λ2 / median of λ2 inside the sample, away from the x–y borders. 1 = typical background.

| Inside the box | λ1 | λ2 (score) |
|---|---|---|
| Background | small | small |
| Straight edge or membrane, any angle | large | small |
| Compact, curved or complex feature | large | large |

Only x and y are used, because the missing wedge blurs z and the projections measure x–y shifts.

**Picking**
1. 3×3×3 local maxima on the GPU with score > 1.5. Refine the position with the existing centroid within 80 Å. It marks the centre of the box, not necessarily of a particle.
2. Reject: closer than 10% of the image size to an x or y edge of the volume, or of the raw image at the reference tilt (`fEdgeMargin`, never less than half a box in the volume), so that targets stay inside tilt images with large shifts; outside the slab `m_iOffsetZ ± m_iThickness/2`; any corner of the 320 Å box outside the raw image at the reference tilt.
3. Greedy non-maximum suppression, strongest first, 480 Å spacing.
4. Select up to 100 from 4 × 4 × 3 cells (x, y, z) spread over the area inside the margins, independent of `-AtPatch`: the best of every cell first, then the second best. Start at score ≥ 3 and lower the limit in steps of 0.25 to 1.5. If fewer than 100 pass, keep fewer rather than add noise.

The line, x–y elongation and z elongation checks and the local normalization are gone; λ2 replaces them.

**Evidence** (Python prototype, `Position_12_7`, 18 Å voxels, 60–2000 Å band-pass, no 10% margin). Targets picked in the EVN volume, then the same 320 Å box aligned to the ODD volume:

| Targets | Within 30 Å | Median CC | 10th percentile CC |
|---|---|---|---|
| Random | 57/100 | 0.26 | 0.05 |
| First detector's score | 88/100 | 0.47 | 0.23 |
| Structure score | 99/100 | 0.55 | 0.37 |

One tilt series only. It shows repeatable positions, not better tilt angles. The highest peak was 7.1× the median, against 2.1× in noise with the same spectrum.

**SART, 15 Å and dark density** (Python version, `Position_12_7`, 15 Å voxels, 100–1000 Å, 10% margin). Picked in the EVN half, checked in the ODD half. Dark: the box is darker than its surroundings in the ODD half.

| Volume | Score | Within 30 Å | Median CC | Dark | Clearly dark (> 1 std) |
|---|---|---|---|---|---|
| WBP | dark and bright | 97/100 | 0.68 | 87 | 45 |
| WBP | dark only | 99/100 | 0.70 | 97 | 72 |
| SART | dark and bright | 98/100 | 0.76 | 83 | 49 |
| SART | dark only (now used) | 100/100 | 0.74 | 99 | 76 |
| SART | random positions | 70/100 | 0.43 | | |

The two halves correlate at 0.54 for SART and 0.41 for WBP. One series only.

**Edge margin** (`Position_12_7`, WBP at 10 Å). The largest shift is 7.3% of the image size. Of the 100 targets saved before the margin, 66 are at least 10% from the edges and none of those leaves any tilt image. About 133 candidates remain after spacing (174 before), so 100 should still be available, with a slightly lower minimum score. These are estimates from the saved files.

All settings are named constants in `FeatParam` at the top of `CFeatAlignInc.h`; the thresholds are first estimates. Run `make clean` after changing them. If a GPU allocation fails or too few features are found, print a warning and continue to `mPatchAlign`.

### Review files (`CSaveFeatures`, written to `-OutDir`)
| File | Content |
|---|---|
| `<name>_Feat3D.mrc` | Intermediate SART volume, xyz, real pixel size in the header |
| `<name>_Feat3D_Score.mrc` | Structure score at every voxel, 1 = typical background |
| `<name>_Feat3D.csv` | One row per selected feature |
| `<name>_Feat3D.txt` | x y z in volume pixels, for IMOD `point2model` |

- The names avoid the `_Vol.mrc` ending so these files are not mistaken for final tomograms.
- CSV columns: id; voxel x, y, z; x, y, z in unbinned pixels from the rotation centre; raw x, y on the reference tilt; score; isotropy (λ2/λ1: 0 = straight edge, 1 = same in all directions); density (mean of the band-passed density in the box in std, negative = darker than the surroundings); grid cell; z layer.
- CSV `#` header: raw pixel size, binning, volume size, tilt axis, reference tilt and its section number in the raw MRC file, global shift at the reference tilt, slab limits, edge margin, z sign convention, meaning of score and isotropy.
- Write MRCs with `Mrc::CSaveMrc` as in `DataUtil/CAsyncSaveVol.cpp`; `CSaveTempMrc` hard-codes a 1 Å pixel.

To view:
```
point2model -circle 16 -scat <name>_Feat3D.txt <name>_Feat3D.mod
3dmod <name>_Feat3D.mrc <name>_Feat3D.mod
```

### Files
New in `AreTomo/FeatAlign/` (namespace `FeatAlign`):
- `CFeatAlignInc.h`, `CFeatAlignMain.cpp`, `CFeatGeom.cpp` (coordinate conversion), `CGenVolume.cpp`, `CDetectFeatures3D.cpp`, `CSaveFeatures.cpp`
- `GConvolve3D.cu`, `GBandPass3D.cu`, `GStructScore3D.cu`, `GFindPeaks3D.cu`

Modified:
- `AreTomo/CAreTomoMain.cpp`, `AreTomo/CAreTomoInc.h` – `mFeatAlign()`, with `CTimeStamp` records
- `CAtInput.cpp`, `CMcAreTomoInc.h`, `CAreTomo3Json.cpp` – `-RefineTilt`
- `makefile10`–`makefile13` – new sources next to the PatchAlign entries
- `Readme.txt` – change note

`makefile11` already lists `PatchAlign/GRandom2D.cu`, which does not exist, and lacks two FindCtf sources. The new files were added there, but it was not repaired.

## Phase 2: tilt angles from the sum of target sigmas
**Status (2026-12-23): implemented in C++, not committed.** Run by the user on five series with `-RefineTilt 3`, using the WBP volume at 10 Å (`ver239_003`):

| Series | Result | Largest correction |
|---|---|---|
| `Position_12_2` | applied | 0.40° |
| `Position_12_6` | applied | 0.40° |
| `Position_12_3`, `12_4`, `12_7` | rejected, within uncertainty | up to 0.15° |

Nine more series, `26feb20d/ver239_002`, also with the WBP volume at 10 Å and the old limits (±4° per round, rejected above 5°):

| Series | Old result | Score gain | Largest correction | Pairs out of order |
|---|---|---|---|---|
| `Position_3_10` | applied | 1.55% | 4.35° | 2 |
| `Position_3_7` | rejected | 0.88% | 1.29° | 0 |
| `Position_3_2` | rejected | 0.75% | 0.51° | 0 |
| `Position_3_3` | applied | 0.71% | 3.79° | 2 |
| `Position_3_15` | rejected | 0.69% | 5.35° | 1 |
| `Position_3_14` | rejected | 0.66% | 2.29° | 0 |
| `Position_3_6` | applied | 0.64% | 1.77° | 0 |
| `Position_3_11` | rejected | 0.49% | 0.95° | 0 |
| `Position_3_9` | rejected | 0.46% | 6.84° | 1 |

The gains of the first five series were 0.36% (`12_2`), 0.85% (`12_6`), 0.10% (`12_3`), 0.03% (`12_4`) and 0.12% (`12_7`).

- Corrections could exceed the search range because it was relative to the current correction and moved in every round. The shifts had no total limit either: 14 of 275 tilts ended above 30 Å.
- Shifts do not cancel the angle corrections in general (correlation −0.13 with the ShiftX that would do so). Single tilts are suspicious: `3_10` at 36° had −4.35° with 83 Å of shift and was also out of order.

**Revision (user, 2026-12-23):** (1) no correction outside ±3°; (2) an image collected at a lower tilt must stay at a lower tilt, because the stage was tilted further for the higher one; (3) accept if the score improves by at least 0.5%. If the gains stayed the same, 8 of the 14 series would be accepted. They will change with the new limits, targets and voxel size, so repeat the runs and compare.

**Score (user's choice).** J = sum over all targets of the standard deviation (sigma) of the 3D density in the 320 Å box, back-projected from all tilts with trial angles and shifts. Single targets are too weak to be located in single images (found in only 25–37% of cases), so all targets are used together.

**Prior (user's proposal, squared-exponential kernel).**
`cov(d_a, d_b) = S² exp[−(tilt_a − tilt_b)² / (2 L²)] + R² (if a = b)`
S and L: size and range of the smooth part. R: independent part of each image; without it, real errors of single images are smoothed away. S, L and R are chosen for each series by maximum marginal likelihood. The correction is zero at the reference tilt.

**Algorithm** (`CRefineTilts`)
1. Use the aligned, binned series of `CGenVolume` (15 Å). The boxes are sampled at every voxel. They are back-projected from ramp-filtered images here, not by SART. Clip outliers at 5 std, band-pass 100–1000 Å, ramp filter, scale to unit std.
2. For each tilt, take its contribution out of all boxes and find the highest J. The angle is scanned from −3° to 3° in 0.5° steps around the angle before refinement, in every round. The x and y shifts are scanned in steps of one voxel around the current ones, with their totals kept within ±30 Å. The variance comes from the disagreement among targets; a peak at the limit gets a large variance.
3. Combine all tilts with the prior, d = K (K + V)⁻¹ m, and move 0.8 of the way.
4. Apply the limits (`CTiltPrior::Limit`). Tilts out of order are moved to their average weighted by 1/variance, at least 0.1° apart (isotonic regression), separately on the two sides of the reference tilt, which stays at zero. Then corrections are clamped to ±3°, which does not change the order. The order is by signed angle; images on opposite sides are not compared.
5. Move 0.7 of the way to the best shift found **at the resulting angle**, not at the measured one, since a wrong angle can be offset by a shift. Rebuild the boxes.
6. Repeat until the largest change is below 0.1°, at most 6 rounds.
7. Remove the linear trend of the corrections with tilt; report it but do not apply it. Apply the limits again. Search the shifts once more.
8. Accept if J increased by at least 0.5% (`fMinGain`). There is no other check. A warning is printed if the rms correction is not larger than the rms half error.

| Option | Does | Alignment |
|---|---|---|
| `-RefineTilt 2` | Solve and write `<name>_TiltRefine.csv` | unchanged |
| `-RefineTilt 3` | Also apply if accepted: `SetTilt`, `AddShift`, one `mProjAlign()`, then `mPatchAlign()` | changed |

**Output:** `<name>_TiltRefine.csv` in `-OutDir`, one row per tilt.
- Header: result with the reason if rejected; applied or not; number of features; rounds; score before and after; gain in percent; limits; number of tilts measured at the limit; number of tilts moved to keep the order; fraction of the variance from images matching themselves; S, L and R of the prior; linear trend (not applied).
- Columns: raw section; tilt; correction; new tilt; measured correction (before the prior, with the trend); its uncertainty; half of the difference between the two halves of features; x and y shift in raw pixels, x perpendicular to the tilt axis.

**Files**
- New: `GTargetSigma.cu` (filtering, boxes, sigma scan), `CTiltPrior.cpp` (kernel), `CRefineTilts.cpp` (rounds, checks, output). Settings are in `RefineParam` in `CFeatAlignInc.h`.
- Modified: `CGenVolume.cpp` (keeps the aligned series), `CFeatAlignMain.cpp`, `AreTomo/CAreTomoMain.cpp`, `CAtInput.cpp`, `makefile10`–`makefile13`, `Readme.txt`.

**Prototype results** (10 Å voxels, targets of the WBP volume, 4 rounds; rms angle error in degrees, nominal angles taken as correct; the trend was not removed):

| Error added | Before | No prior | Kernel only | Kernel + independent |
|---|---|---|---|---|
| None | 0 | 0.27 | 0.26 | 0.00 |
| Independent | 1.35 | 0.45 | 1.34 | 0.47 |
| Smooth 1 | 0.77 | 0.80 | 0.83 | 0.81 |
| Smooth 2 | 0.89 | 0.65 | 0.58 | 0.63 |
| Stretch, 2° at 45° | 1.22 | 0.83 | 0.81 | 0.85 |

**Differences from the prototype, not tested in any form:** trend removal, the final shift search, the limits on angle, order and shift, the shift taken at the resulting angle, the acceptance rule, and the direct use of the AreTomo3 aligned series.

**Test of the limits** (`CTiltPrior::Limit` alone, compiled separately): 200,000 random cases and the nine result files above. Order, ±3° and zero at the reference held in all of them, and series that were already valid were not changed. Exception: images with the same nominal tilt are also kept in order, so different corrections of the two can be averaged.

**Known limits**
- J is what is maximized, so it usually rises a little. A gain of 0.5% does not prove better angles, and corrections smaller than their uncertainty can be accepted.
- Two neighbours that were out of order can end up only 0.1° apart. At least one of them was probably measured wrongly.
- Errors above 3° are not fully corrected. Many tilts at the limit point to another problem.
- A smooth trend with tilt is hardly determined, since a change of target heights has a similar effect. It is therefore not corrected.
- Weak samples are untested. In the prototype with another score, the strongest 20 targets carried much of the signal.
- The two halves share the same boxes and starting angles in each round, so their agreement is a lower limit of the uncertainty.
- CTF correction and the shift log still use the nominal angles (`CTiltSeries::m_pfTilts`). The `.aln` file and the reconstruction use the refined ones.
- A comparison with phase-randomized images was considered as another check and is not implemented.

**To test**
0. `-RefineTilt 2` on the 14 series above: `NewTilt` increases with `Tilt`, no correction above 3°, no shift above 30 Å, accepted exactly when the gain is at least 0.5%.
1. `-RefineTilt 2` on `Position_12_7`: corrections should be small or rejected. `.aln` identical to `-RefineTilt 1`.
2. Change the input angles by known amounts, with a different error for each image, and check that they are recovered.
3. `Position_242_2`, weak-contrast and thin samples, and series suspected of wrong angles.
4. `-RefineTilt 3`: tomogram quality and local alignment residuals with and without; RELION 5 angles where available.
5. Added time and GPU memory.

## Verification (Phase 1)
**Revision of 2026-12-23 (SART, 15 Å, dark only): not run yet.** To check on `Position_12_7`: `_Feat3D.mrc` has about 15 Å voxels and no negative values; `Density` is negative for nearly all targets; the targets land on the same objects in the raw reference image, which tests the half-voxel change; `.aln` is the same for `-RefineTilt 0` and `1`; added time.

**Structure score with WBP at 10 Å: run by the user on `Position_12_7`, with and without the 10% margin.**

Done, edge margin: 100 targets selected, all at least 10% from the x and y edges of the volume and the raw image, none outside any of the 31 tilt images, 44 of 48 cells filled.

Still to check:
1. Synthetic volume with blobs, hollow shells, a rod and a flat membrane: blobs and shells picked, the middle of the rod and membrane not. No picks on bright features.
2. `Position_12_7` and `Position_242_2` with `-RefineTilt 1`: review the picks in 3dmod, compare 320, 480 and 640 Å boxes, and check the coverage of the 48 cells.
3. Picks on the carbon edge or gold.
4. `.aln` identical for `-RefineTilt 0` and `1`; added time and peak GPU memory.
5. Thin and thick lamellae, strongly tilted samples, crowded cells, and series without gold.

**First detector** (`Position_242_2`). These apply to the unchanged parts only:

| Check | Result |
|---|---|
| Position in the raw image | average of the top 60 picks within about 5 raw pixels |
| `.aln` on a 4× binned copy | byte-identical for the original build, `-RefineTilt 0` and `1` |

Known limits:
- "Straight" means straight within the box. A strong, gently curved edge such as the carbon hole may still score moderately. If too many are picked, also require a minimum λ2/λ1.
- Bright features, such as holes, are no longer picked.
- SART needs positive tilt images. Series with zero mean are not suitable.
- Gold and ice contamination also have structure and score high. The cell selection limits how many are taken; Phase 2 does not screen them, so a few very strong ones can dominate the score.
- The 10% margin is fixed. A series with a larger shift can still lose targets in that tilt image.
- The score does not test the z accuracy, and Phase 2 keeps the target positions fixed.
- The slab limits are flat over the whole field and approximate, so tilted or uneven samples may give targets outside the sample.
