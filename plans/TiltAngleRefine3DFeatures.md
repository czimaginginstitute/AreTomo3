# 3D feature-based tilt-angle refinement

## Context
Beam-induced motion can move each image's true tilt angle 2–3° from nominal, and AreTomo3 never refines per-tilt angles. The idea is to detect high-contrast features in an intermediate 3D volume, giving each a real (x, y, z), then use their projections to solve for per-tilt corrections δθ_t.

This revision applies four requests:
1. The feature-based alignment sits **after global alignment and before patch alignment**.
2. Steps 1–2 run **between the second `mRefineAlign()` and `mPatchAlign()`** in `CAreTomoMain::mAlign`.
3. The code lives in its own folder, **`AreTomo/FeatAlign/`**.
4. The 3D coordinates and the intermediate volume are **saved for offline review**.

**Status (2026-12-22):** the Phase 1 code (Steps 1–2 plus review files) is complete but not committed. The detector in Step 2 was replaced on 2026-12-22 by a structure score; the user ran it on `Position_12_7` and the picks look improved. The 100–1000 Å band-pass is in use; **the 10% edge margin is implemented but has not been built or run yet**. Phase 1 does not change the alignment. Phase 2 (Steps 3–7) is not started and waits for those tests.

## Merit (summary)
Worth doing:
- The error is not modelled today. AreTomo3 refines one tilt axis and one alpha offset, never a per-tilt angle.
- The signal is several pixels at alignment binning for |θ| ≳ 30°, or for features well away from the mid-plane.
- The acquisition-order prior is new.

Risks:
- Low-tilt angles are only observable through z spread. Thin lamellae give a weak signal there, so the regularization carries them.
- Non-rigid doming is only captured to first order.
- The gain over current patch alignment must be measured (see Verification).

## Flow in `mAlign`
```
mCalcThickness(); mRefineAlign();   // existing global alignment
mFeatAlign();                       // NEW: Phase 1 = detect + save
mPatchAlign();                      // existing, unchanged
```
`mFeatAlign()` returns at once unless `-RefineTilt` is set. It also runs when `-AtPatch` is 0 0.

`-RefineTilt`: 0 = off (default), 1 = detect and save only. 2 = also refine angles; until Phase 2 it prints a notice and behaves as 1.

## Phase 1

### Step 1 – Intermediate volume (`CGenVolume`)
- Follow `Recon/CCalcVolThick.cpp::DoIt`: `Correct::CCorrTomoStack` (global alignment only, 0 patches) → `Recon::CDoWbpRecon::DoIt` → `FlipVol(true)`.
- Bin to about 10 Å/px: `fBin = max(1, 10 / pixel size)`. Take the actual x and y binning from `CCorrTomoStack::GetBinning`, because sizes are rounded to even numbers. z uses the x binning.
- **The slab may be off-centre.** The volume is centred on the rotation axis, so use `volZ = m_iThickness + 2·|m_iOffsetZ| + margin` (margin 200 Å, i.e. 100 Å per side), not thickness + margin.
- Set `m_fPixSize` on the volume; WBP does not do it.

### Step 2 – 3D feature detection (`CDetectFeatures3D` + GPU kernels)
**Why it was replaced.** The first detector looked for small, compact, dense spots. On `Position_12_7` it missed most of the visible virus-like particles. The detector must work on any sample, so it must not depend on a particle size, shape or contrast sign. The new score asks whether the box around a voxel contains enough structure to fix its position in both x and y.

**Score**
1. **Band-pass:** 100–1000 Å (difference of Gaussians), set by the user on 2026-12-22; it was 60–2000 Å at first. The long limit keeps large features from being hollowed out.
2. **Slopes:** `Gx = [V(x+1) − V(x−1)] / 2`, same for Gy. Two voxels each; V is already smoothed by the 100 Å low-pass.
3. **Average over the box:** Gxx, Gyy, Gxy are Gaussian-weighted means of Gx·Gx, Gy·Gy, Gx·Gy (not second derivatives). σ = box/4 in x–y (80 Å) and box/8 in z (40 Å). At 10 Å/voxel and ±3σ this sums 49 × 49 × 25 = 60,025 voxels, equivalent to about 11,400 evenly weighted ones. It is done one axis at a time.
4. **Eigenvalues** of [[Gxx, Gxy], [Gxy, Gyy]]: λ = (Gxx + Gyy)/2 ± √(((Gxx − Gyy)/2)² + Gxy²). The raw score is the smaller one, λ2.
5. **Normalize:** score = λ2 / median of λ2 inside the sample, away from the x–y borders. 1 = typical background.

| Inside the box | λ1 | λ2 (score) |
|---|---|---|
| Background | small | small |
| Straight edge or membrane, any angle | large | small |
| Compact, curved or complex feature | large | large |

Dark and bright features count equally. Only x and y are used, because the missing wedge blurs z and the projections measure x–y shifts.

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

**Edge margin** (`Position_12_7`). The largest shift is 7.3% of the image size. Of the 100 targets saved before the margin, 66 are at least 10% from the edges and none of those leaves any tilt image. About 133 candidates remain after spacing (174 before), so 100 should still be available, with a slightly lower minimum score. These are estimates from the saved files.

All settings are named constants in `FeatParam` at the top of `CFeatAlignInc.h`; the thresholds are first estimates. Run `make clean` after changing them. If a GPU allocation fails or too few features are found, print a warning and continue to `mPatchAlign`.

### Review files (`CSaveFeatures`, written to `-OutDir`)
| File | Content |
|---|---|
| `<name>_Feat3D.mrc` | Intermediate WBP volume, xyz, real pixel size in the header |
| `<name>_Feat3D_Score.mrc` | Structure score at every voxel, 1 = typical background |
| `<name>_Feat3D.csv` | One row per selected feature |
| `<name>_Feat3D.txt` | x y z in volume pixels, for IMOD `point2model` |

- The names avoid the `_Vol.mrc` ending so these files are not mistaken for final tomograms.
- CSV columns: id; voxel x, y, z; x, y, z in unbinned pixels from the rotation centre; raw x, y on the reference tilt; score; isotropy (λ2/λ1: 0 = straight edge, 1 = same in all directions); grid cell; z layer.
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

## Phase 2 (after your review; design retained)
**Status (2026-12-22): not started. On hold until Phase 1 has been tested on various tilt series.** Build the screening first, with the alignment unchanged, and review the surviving targets before refining any angle.

- **Step 3, projection model.** In the saved volume, u = x·cosθ + z·sinθ. `CFitPatchShifts::mCalcPatchZ` and `CAlignParam::CalcZInducedShift` use **−z·sinθ**, so z must be negated when shared with them. Then rotate by the tilt axis (`RotShift`) and add `GetShift`. The half-voxel x offset of `GBackProjWbp` is already handled in `CFeatGeom::VoxToCent`.
- **Step 4, measure.** Reproject each masked sub-volume (`Recon::GForProj`), cross-correlate with the tilt image, and keep the residual and the CC weight. **Leave the measured tilt out of the reference:** subtract that tilt's own back-projection from the 320 Å box before projecting it. In a pure-noise simulation (±45°, 3° steps, 60–400 Å) a 320 Å box still correlates at 0.43 with its own tilt and pulls the peak to zero shift; with the tilt left out it is about 0. (Simulated before the band-pass changed to 100–1000 Å.) **Screen the targets here:** drop those that do not correlate consistently across the tilts or whose residuals do not follow a single 3D position; 20–50 good ones are enough.
- **Step 5, score.** Scan δ over ±3° in 0.1° steps per tilt after removing that tilt's common translation; fit a quadratic for curvature.
- **Step 6, regularized solve.** Data term + λ₀ (size) + λ₁ (neighbouring tilts) + λ₂ (acquisition order), with the reference tilt fixed. Solve with `Util_LinEqs`.
- **Step 7, refine positions.** Alternate with Steps 5–6 two or three times, with a weak z prior. Write angles with `SetTilt`, then rerun `mProjAlign()` once. `mPatchAlign()` follows naturally with the new angles, so it no longer needs a rerun.
- **Raw-angle users.** CTF correction and the global-shift log read `CTiltSeries::m_pfTilts`, not `CAlignParam`; decide then which should see refined angles.
- **Outputs.** Record δθ_t in a log and in the metrics.

## Verification (Phase 1)
**New detector: run by the user on `Position_12_7`, without the 10% margin.** Still to check:
1. Synthetic volume with blobs, hollow shells, a rod and a flat membrane: blobs and shells picked, the middle of the rod and membrane not. Same picks with inverted contrast.
2. `Position_12_7` and `Position_242_2` with `-RefineTilt 1`: review the picks in 3dmod, repeat the EVN/ODD test at 10 Å voxels, compare 320, 480 and 640 Å boxes, and check the coverage of the 48 cells.
3. Edge margin: every target at least 10% from the x and y edges of the volume and the raw image, none outside any tilt image, and about 100 targets still selected.
4. Picks on the carbon edge or gold.
5. `.aln` identical for `-RefineTilt 0` and `1`; added time and peak GPU memory.
6. Thin and thick lamellae, strongly tilted samples, crowded cells, and series without gold.

**First detector** (`Position_242_2`). These apply to the unchanged parts only:

| Check | Result |
|---|---|
| Position in the raw image | average of the top 60 picks within about 5 raw pixels |
| `.aln` on a 4× binned copy | byte-identical for the original build, `-RefineTilt 0` and `1` |

Known limits:
- "Straight" means straight within the box. A strong, gently curved edge such as the carbon hole may still score moderately. If too many are picked, also require a minimum λ2/λ1.
- Gold and ice contamination also have structure and score high. The cell selection limits how many are taken; Phase 2 screening must reject those that do not track.
- The 10% margin is fixed. A series with a larger shift can still lose targets in that tilt image.
- The score does not test the z accuracy; Phase 2 refines positions.
- The slab limits are flat over the whole field and approximate, so tilted or uneven samples may give targets outside the sample.

Phase 2 keeps the original tests: recover a synthetic ±2° random walk to below 0.3° RMS, and compare FSC, high-tilt CTF scores and RELION 5 angles where available.
