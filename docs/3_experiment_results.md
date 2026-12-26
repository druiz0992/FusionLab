# 3. Experiment results

Updated 2026-12-25. Main development sequence: one 85-second walking capture.
The original-walk table uses the same tracks/calibration, stride five and seed zero.
The separate recapture experiments below state their own frame selection.
This is development evidence, not independent validation or trajectory ground truth.

## What was tried

| Variant | Losses | Segments | Longest tracked span | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Baseline monocular VO | 50 | 51 | 7.17 s | Does not reconstruct the walk |
| Refine pose before acceptance | 51 | 52 | 6.67 s | No continuity gain; recount also checks positive depth |
| Parallax/track-survival keyframes | 50 | 51 | 8.00 s | Stronger admitted angles, but no reduction in losses |
| Third-view validation only | 51 | 52 | 8.00 s | No continuity gain alone |
| Landmark-only multiview refinement | 30 | 31 | 8.50 s | Main observed continuity gain; jumps remain |
| Validation plus landmark refinement | 30 | 31 | 8.82 s | Similar loss count; larger step-ratio flags |
| Landmark refinement plus local BA | 29 | 30 | 10.83 s | Modest additional gain; still fragmented |

**Conclusion:** point-coordinate refinement provided most of the gain here.
Neither keyframe scheduling nor pose-acceptance order solved fragmentation.
No experimental variant has been promoted to CLI default.

## What the diagnostics say

These are from the original walk at stride five. The words are explained in
[words used in these docs](1_project_overview.md#words-used-in-these-docs).

- **Why tracking was lost (baseline, 50 losses).** In 33, the pose agreed with
  too small a share of the visible map (`low_pnp_inlier_ratio`); in 7, with too
  few landmarks overall (`too_few_pnp_inliers`); in 10, the camera saw fewer than
  20 mapped landmarks (`too_few_visible_landmarks`). These name the gate that
  failed, not the cause.
- **Landmarks were made from nearly parallel rays.** 73% of new landmarks had a
  triangulation angle under 2°, so their distances were uncertain. Parallax
  keyframes lowered this to 56%, but the keyframe was still mostly moved because
  tracks were running out, not because there was enough parallax.
- **Bundle adjustment rarely helped the current frame.** It was kept in 35 of
  130 attempts. 94 were refused because, although the window fitted better, the
  current frame fitted its whole map worse. Keep that guard.
- **The diagnostics reproduce the run.** Re-running the estimator gave all 513
  saved poses again. A constant-velocity guess was possible at 415 frames, and
  the gyro could be integrated over 435 intervals (assuming aligned clocks).
- **A constant-velocity guess would not have saved a loss.** At none of the 23
  losses where it was available did it pass the support gates. The visual pose
  fitting better is partly expected, because the map was built from the images.
- **The camera's turning matches the gyro's.** The median difference in rotation
  angle was 0.47°. This compares angles only, not axes, and does not prove the
  visual trajectory right.
- **A big jump near a stop is not always wrong.** Large differences from the
  constant-velocity guess near stops can happen while many landmarks support the
  pose. Don't turn such a ratio into an automatic rejection rule.

## Established monocular reference on the walking capture

ORB-SLAM3 was run on 2026-10-18 in monocular full-SLAM mode, using the same
provisional calibration and 640×360 unrotated images. No IMU/depth/GPS was used.

| Input | Tracked frames | Longest uninterrupted span | Tracking-to-nontracking events | Observed maps |
| --- | ---: | ---: | ---: | ---: |
| Every RGB frame (~30 FPS) | 1426/2565 (55.6%) | 10.93 s | 7 | 8 |
| Every fifth frame (~6 FPS) | 206/513 (40.2%) | 8.49 s | 6 | 5 |

Both runs completed all selected frames. ORB also loses tracking; fewer loss
events do not establish better continuity because its recovery/initialization
policy differs. FusionLab's inspected BA run tracks 446/513 frames (86.9%) but
restarts 29 times. Neither result establishes trajectory accuracy. Common failure
periods warrant image/calibration inspection; the cause is not established.

See the [comparison and tracking timeline](../data/sessions/walking/20261017T183215.982977Z-45b7f9c2/analysis/comparisons/orbslam3/README.md)
and [reproducible external driver](../benchmarks/orbslam3/README.md). These are
single runs with relocalization, loop closure and multiple maps enabled in ORB;
they do not replace calibrated ground-truth benchmark validation.

## Textured recapture with reported return to start

Capture `20261018T131057.054271Z-8e72c47e`, evaluated 2026-10-18 with the same
calibration and 640×360 estimation pixels:

| Method | Tracked frames | Losses | Longest span |
| --- | ---: | ---: | ---: |
| ORB-SLAM3, all RGB frames | 1963/2080 (94.4%) | 1 | 51.73 s |
| ORB-SLAM3, stride 5 | 331/416 (79.6%) | 3 | 18.53 s |
| FusionLab refinement + BA, stride 5/seed 0 | 364/416 (87.5%) | 21 | 7.00 s |
| FusionLab refinement + BA, stride 1/seed 0 | 1956/2080 (94.0%) | 22 | 17.50 s |

Native loss/recovery semantics differ. The matched-stride ORB run has longer
continuous spans despite lower frame coverage; rapid reinitialization is not
continuous localization. The stronger full-rate result indicates that frame
subsampling also matters. Single runs do not establish repeatability or accuracy.
GPS is not precise enough here to validate the user-reported closed route, and
all runs remain split across independent maps/segments. [Report and timeline](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/analysis/comparisons/monocular/README.md).

The full-rate follow-up improves frame coverage and longest span but leaves
22 losses versus 21. Median tracked-segment span decreases from 2.17 to 0.67 s.
18/22 losses are insufficient visible mapped landmarks; the full-rate audit has
89.4% of admitted landmark observations below 2 degrees parallax, versus 44.6%
at stride five. BA accepts 450/638 attempts versus 12/108; its five-frame window
and every-third-frame schedule have different physical time horizons at full rate.
This motivates a focused landmark/map-maintenance investigation without claiming
an isolated cause or better independent accuracy. [Full-rate results and timeline](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/analysis/comparisons/monocular/README.md#fusionlab-full-rate-experiment).

## Map maintenance at full rate

Investigated 2026-10-21 with `fusionlab diagnose-map` on both walks: same tracks,
calibration, refinement + BA, seed 0; ORB-SLAM3 full-rate states for the overlap.
The original walk's full-rate FusionLab runs were new. Development data only.

| Walk | Stride | Keyframes | Tracked | Losses | Losses while ORB tracked | Longest span |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Textured | 5 | baseline | 87.5% | 21 | 19 | 7.00 s |
| Textured | 1 | baseline | 94.0% | 22 | 11 | 17.50 s |
| Textured | 1 | **parallax** | 94.7% | 15 | 4 | 29.63 s |
| Original | 5 | baseline | 86.9% | 29 | 7 | 10.83 s |
| Original | 1 | baseline | 95.4% | 19 | 6 | 15.41 s |
| Original | 1 | **parallax** | 95.7% | 12 | 5 | 15.41 s |

What the diagnostics show (medians per frame unless stated):

- **Enough features are followed; few become landmarks.** About 400 tracks are
  visible at nearly every loss (lowest 91, original walk). Only 3–9% of them are
  mapped at the loss, and 27–37% while tracking.
- **At full rate, baseline keyframes are too close together.** The keyframe moves
  whenever a frame adds a landmark, so it is only 1–2 frames old. Between such
  close frames the rays are nearly parallel: 90–93% of candidates are refused
  for an angle under 1°, and 88–89% of those admitted are under 2°. Stride five
  hides this, because one step spans five camera frames.
- **Usable angles are left unused.** On the textured walk, 256 visible tracks
  already reach 2° against their own first view while only 109 are mapped; 40%
  of tracks reach 2°, usually within 4 frames. The original walk offers much
  less (12%), which fits with most of its losses also being ORB-SLAM3 losses.
- **Most losses are map starvation.** At full rate, 16–18 of 19–22 losses are
  too few visible mapped landmarks. That count collapses over 5–10 frames while
  about 300 candidates per frame are refused for too small an angle.
- **Older landmarks made from close views drift.** At 13 of 14 geometric losses
  (textured walk, stride five), older landmarks fit the candidate pose much
  worse than recent ones: typically 4–14 px, up to 100 px, against 1–4 px.
- **Hard stretches cause repeated restarts.** Nine one-frame segments on the
  textured walk fall in 52.6–55.6 s, the one window where ORB-SLAM3 also reports
  "recently lost"; the keyframe policy does not change them.

**Parallax keyframes at full rate** (an existing variant, previously tested only at
stride five) reduce losses on both walks (22→15, 19→12), remove the geometric-loss
category, raise mapped landmarks while tracking (109→137, 108→156) and lower
low-parallax rejections (0.90→0.47, 0.93→0.55). This is a continuity gain on
development data, not demonstrated accuracy. **Retained as a candidate; not a
default.** Angles use the runs' own estimated rotations (gyro agreement about
0.5°). Reports: [textured](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/analysis/comparisons/map_maintenance/README.md),
[original](../data/sessions/walking/20261017T183215.982977Z-45b7f9c2/analysis/comparisons/map_maintenance/README.md).

## Triangulating from each track's first view

Tested 2026-12-25. New landmarks used to be triangulated against one reference
keyframe, typically one frame old, so the viewing rays were nearly parallel.
`--landmark-policy first-view` triangulates each track against the frame where it
was **first seen**, which gives it the widest angle available, and also refines
positions like `refinement`. The 1° acceptance limit is unchanged.

Walks: the two SensorStream walks above, plus two Stray Scanner walks (21 s and
25 s) with ARKit poses as reference. Each setting ran five times per walk,
skipping the first 0–4 camera frames. The table gives the median number of
losses, with the lowest and highest in brackets.

| Walk | Stride | baseline | `refinement` | `refinement` + `parallax` keyframes | **`first-view`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stray 1 | 1 | 16 (15–17) | 6 (6–8) | 2 (2–2) | **0** (0–0) |
| Stray 2 | 1 | 20 (20–20) | 9 (6–10) | 3 (2–4) | **1** (1–1) |
| Original | 1 | 62 (61–63) | 32 (32–32) | 21 (21–24) | **11** (11–12) |
| Textured | 1 | 51 (51–56) | 28 (28–30) | 23 (22–24) | **14** (14–16) |
| Stray 1 | 5 | 10 (10–13) | 4 (2–5) | 4 (2–4) | **2** (2–3) |
| Stray 2 | 5 | 16 (14–18) | 5 (4–6) | **4** (2–6) | 5 (4–6) |
| Original | 5 | 48 (47–50) | 29 (28–30) | 30 (26–32) | **27** (23–28) |
| Textured | 5 | 27 (25–31) | 17 (16–21) | 19 (17–21) | **14** (10–15) |

- **At full rate it lost tracking least on all four walks**, with no overlap
  between its range and any other in the table. At stride five the gain is smaller
  and the ranges overlap.
- **Accuracy is about the same as `refinement` + `parallax`,** not better. Over
  1 s against ARKit at full rate: rotation median 0.31° and 1.25° (Stray 1, 2)
  against 0.33° and 1.65°; translation 6 and 13 cm against 4 and 13 cm.
- **Raising the acceptance limit was rejected.** `refinement` with a 2° limit had
  more losses than with 1° in all eight cases (single runs). `first-view` lost
  tracking more with 2° than with 1° in all eight, and with 3° in seven.
- **First view without refinement was rejected:** between 26 % fewer and
  7 % more losses than baseline (single runs). Adding `parallax` keyframes to `first-view` did not help either.

**Fast turns are the largest remaining error.** On Stray 2 at full rate, one turn
of about 60°/s (10–11.5 s) puts VO up to 20° off over 0.5 s, while ARKit and the
integrated phone gyro agree within 0.6°. Over the whole walk VO's median
difference from the gyro is 0.95° (0.24° on Stray 1). This is a diagnostic comparison, not sensor fusion.

**Unseen walk (Stray 3, 2026-12-25).** A 43 s walk through a home at night,
recorded after the choice was made: plain doors, near-darkness, a sudden bright
room and turns up to 110°/s. Same procedure, median losses (lowest–highest):

| Stride | baseline | `refinement` | `refinement` + `parallax` keyframes | **`first-view`** |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 59 (58–59) | 37 (37–39) | 29 (29–32) | **21** (21–21) |
| 5 | 40 (36–42) | 20 (19–22) | 23 (21–28) | **18** (17–19) |

- `first-view` again lost tracking least, clearly at full rate and narrowly at
  stride five. At full rate the shifted starts gave almost identical runs, so
  they count as one result, not five.
- It tracked 87 % of frames at full rate; the longest segment was 9.3 s. Of its 21
  losses, 18 had too few landmarks left (16) or too few that fit (2), which
  better triangulation cannot fix.
- ARKit is not a reliable reference here: near 5 s and 13 s it differs from the
  integrated gyro by up to 41° over 0.5 s while VO stays within about 3°. Where
  ARKit and the gyro agree, VO's worst errors are 14–20° over 0.5 s (32–38 s).

**Recommended experimental setting: `--landmark-policy first-view --stride 1`.**
It is not a CLI default: the four walks above are development data, and Stray 3 is
a single hard walk. A normally lit unseen walk is still needed. ARKit is a
reference, not ground truth. `--seed` did not change any result in these runs
(poses were identical for seeds 0–2), so repeating seeds does not measure
variation; shifting the start frame does.

## Guiding turns with the gyro

Tested 2026-12-25 on the three Stray Scanner walks. `--gyro` holds PnP's rotation
close to what the phone's gyro measured
([how it works](5_camera_and_visual_odometry.md#optional-guiding-turns-with-the-gyro)).
All rows use `first-view`. Five shifted starts per setting; medians, with the
lowest and highest losses in brackets. Rotation and position errors are over 1 s
against ARKit: the median, the 90th percentile and, for rotation, the largest.

| Walk | Stride | Gyro | Losses | Longest segment | Rotation error (°) | Position error (cm) |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Stray 1 | 1 | no | 0 (0–0) | 20.8 s | 0.31 / 0.88 / 3.1 | 4.4 / 11.9 |
| | | **yes** | 0 (0–0) | 20.8 s | **0.18 / 0.48 / 0.8** | 3.9 / 12.6 |
| Stray 2 | 1 | no | 1 (1–1) | 12.7 s | 1.24 / 4.15 / 35.7 | 9.6 / 19.7 |
| | | **yes** | 1 (1–1) | 13.8 s | **0.29 / 0.64 / 1.2** | **2.1 / 6.4** |
| Stray 3 | 1 | no | 21 (21–21) | 9.3 s | 2.16 / 19.18 / 37.7 | 14.1 / 77.6 |
| | | **yes** | 19 (19–19) | 16.9 s | **0.45 / 0.79 / 2.1** | **7.0 / 23.3** |
| Stray 1 | 5 | no | 2 (2–3) | 10.9 s | 0.43 / 2.97 / 6.5 | 2.6 / 10.0 |
| | | **yes** | 1 (1–2) | 11.0 s | **0.22 / 0.52 / 0.9** | **1.7 / 3.8** |
| Stray 2 | 5 | no | 5 (4–6) | 6.8 s | 1.19 / 4.16 / 14.2 | 4.9 / 13.9 |
| | | **yes** | 2 (2–3) | 11.0 s | **0.26 / 0.70 / 1.1** | **1.8 / 5.2** |
| Stray 3 | 5 | no | 18 (17–19) | 7.0 s | 1.78 / 7.49 / 14.9 | 9.1 / 36.3 |
| | | **yes** | 15 (13–20) | 7.9 s | **0.44 / 0.90 / 2.1** | **5.1 / 20.1** |

- **Fast turns are no longer the largest error.** The worst rotation error over
  1 s fell from 35.7° to 1.2° on Stray 2 and from 37.7° to 2.1° on Stray 3.
- **Position improved too,** in every case except Stray 1 at full rate, where it
  is unchanged. The gyro does not measure position, so this is the more
  independent sign that the poses are better.
- **It barely changes the number of losses on the hard walk** (21 to 19 at full
  rate). Most happen because too few landmarks are visible, which a gyro cannot
  fix.
- **It needs a good map.** With baseline landmarks the gyro reduced the errors
  but increased losses at full rate on Stray 2 (20 to 24) and Stray 3 (59 to 82).

How to read the scores: ARKit uses the same phone's gyro, so agreeing better in
rotation is partly expected and is not independent proof. Intervals where ARKit
and the gyro differ by more than 2° over 1 s were left out for every setting
(only Stray 3, about one in six); ARKit had jumped there. Position is scored at
each segment's own scale, taken from ARKit. Only intervals inside one segment
count, so settings are scored on slightly different intervals.

**Tried in a prototype and not built:** starting each segment with the gyro's
rotation gave no consistent gain on top of this, and predicting where features
move from the gyro did not change how many survived (79.5 % without, 79.0 % with
per frame on Stray 3). A looser weight (σ of 0.1° or 0.3° per frame) gave larger
errors than 0.01–0.03°.

**Retained as the best candidate; not a default.** The weight was chosen on these
three walks, so it needs unseen ones. Runs, inputs and the comparison script:
`analysis/runs/gyro_2026-12-25/` in each walk.

## Correcting the phone's lens distortion

Tested 2026-12-26 on the three Stray Scanner walks: zero distortion (what the
importer assumed) → the measured lens
([how it was measured](5_camera_and_visual_odometry.md#stray-scanner-lens)).
Same `first-view` runs, shifted starts and scoring as in the gyro section above.
Medians, with the lowest and highest losses in brackets; errors are over 1 s
against ARKit.

| Walk | Stride | Gyro | Losses | Rotation median (°) | Position median (cm) | Position 90th percentile (cm) |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Stray 1 | 1 | no | 0 (0–0) → 1 (1–1) | 0.31 → 0.35 | 4.4 → 3.0 | 11.9 → 8.1 |
| Stray 1 | 1 | yes | 0 (0–0) → 0 (0–0) | 0.18 → 0.18 | 3.9 → 1.5 | 12.6 → 5.8 |
| Stray 2 | 1 | no | 1 (1–1) → 1 (1–2) | 1.24 → 1.00 | 9.6 → 5.3 | 19.7 → 18.0 |
| Stray 2 | 1 | yes | 1 (1–1) → 1 (1–1) | 0.29 → 0.28 | 2.1 → 1.6 | 6.4 → 6.5 |
| Stray 3 | 1 | no | 21 (21–21) → 25 (25–25) | 2.16 → 1.49 | 14.1 → 8.4 | 77.6 → 74.8 |
| Stray 3 | 1 | yes | 19 (19–19) → 24 (24–24) | 0.45 → 0.47 | 7.0 → 3.8 | 23.3 → 19.2 |
| Stray 1 | 5 | no | 2 (2–3) → 1 (1–2) | 0.43 → 0.33 | 2.6 → 2.4 | 10.0 → 5.5 |
| Stray 1 | 5 | yes | 1 (1–2) → 1 (1–2) | 0.22 → 0.18 | 1.7 → 1.2 | 3.8 → 2.9 |
| Stray 2 | 5 | no | 5 (4–6) → 5 (3–6) | 1.19 → 0.87 | 4.9 → 4.2 | 13.9 → 13.7 |
| Stray 2 | 5 | yes | 2 (2–3) → 2 (1–3) | 0.26 → 0.24 | 1.8 → 1.5 | 5.2 → 4.3 |
| Stray 3 | 5 | no | 18 (17–19) → 19 (16–21) | 1.78 → 1.50 | 9.1 → 8.8 | 36.3 → 41.1 |
| Stray 3 | 5 | yes | 15 (13–20) → 17 (15–17) | 0.44 → 0.45 | 5.1 → 3.0 | 20.1 → 12.2 |

- **Position improved in all twelve comparisons** at the median, most at full
  rate, where it fell by 24–61 %. The 90th percentile improved in ten.
- **Losses rose on the hard walk:** 19 to 24 with the gyro at full rate, 21 to 25
  without. Elsewhere they changed by at most one. The cause has not been
  investigated.
- Rotation with the gyro is unchanged, as expected: the gyro sets it.

An earlier fit without board points near the image corners was sometimes worse
than no correction, so a lens file must cover the corners. A hand-made guess that
kept the shift flat outside the measured area scored slightly better than the
measured lens on some walks at stride 5; three walks cannot separate such small
differences.

**Retained as an explicit option (`import-stray --lens`); not a default.** Runs:
`analysis/runs/lens_measured_2026-12-26/` in each walk; scripts and scores:
`data/sessions/rgb_calibration/stray_lens_2026-12-26/`.

## Simulated drone flight (quadlab)

First run on simulated data with exact ground truth, 2026-12-25. quadlab (the
drone simulator next to this project) flew its 20 s `square` mission through
`worlds/textured_yard.json` (brick walls, a speckled floor) with a 320 × 240
pinhole camera at 10 Hz, perfect calibration and no image effects.
`robotlab-export-euroc` wrote it as a EuRoC sequence, and FusionLab ran
`import-euroc` → `track-features --display-rotation 0` → `visual-odometry
--stride 1 --seed 0` (baseline policies) → `evaluate-trajectory`.

| Frames | Tracked | Losses | Segments (span, RMSE after alignment) |
| ---: | ---: | ---: | --- |
| 201 | 181 (90%) | 3 | 1.9 s, 0.10 m; 4.2 s, 0.06 m; 11.7 s, 0.49 m |

Relative pose error over 1 s (151 pairs): rotation median 0.80°, translation
median 0.16 m at the fitted scale. Per segment the rotation median is 3.76°,
0.32° and 1.16°: the short first segment turns worst. The position-fitted
rotation score gave 23–29° for the same segments, which is the alignment
ambiguity, not the estimate ([evaluate](7_benchmarking.md#evaluate)).

Even on clean, perfectly calibrated images, tracking breaks three times in
20 s, so the losses on the phone walks are not only caused by blur or
calibration. One run, simulated scene: development evidence, not validation.
How to make such sequences: [benchmarking](7_benchmarking.md#simulated-sequences-from-quadlab).

## Where to inspect the evidence
## Where to inspect the evidence

Subsequent inspection found nearly featureless walls at several ORB loss windows
and visible blur during others. Fixed selected intrinsics were also checked on
35/28 accepted views from two earlier captures: median view held-out-corner RMS
was 0.132/0.240 px in original pixels. This is evidence against a gross mismatch
on that calibration setup, not independent validation of the walking camera mode.
The captures share a screen target; a fresh printed-target check remains pending.
See the [calibration and image review](../data/sessions/walking/20261017T183215.982977Z-45b7f9c2/analysis/comparisons/calibration_review/README.md).

Use the walking capture's [analysis index](../data/sessions/walking/20261017T183215.982977Z-45b7f9c2/README.md).
Canonical current outputs are in `analysis/current/`:

| Output | Role |
| --- | --- |
| `tracks/` | Rotated feature overlays and unrotated image-coordinate tracks |
| `baseline/` | Original estimator comparison |
| `landmark_refinement/` | Main improvement without BA |
| `local_ba/` | Latest joint-refinement run and replay |
| `diagnostics/` | Ranked events, plots, images and gyro/CV comparisons |
| `imu_baselines/` | Orientation and position experiments |

`analysis/comparisons/` retains machine-readable A/B tables. Superseded exports and
other variants are in `analysis/archive/`. The capture's `analysis/README.md`
explains retained folders; the consolidation manifest maps old output paths to
their canonical locations. Do not read every intermediate `poses.jsonl` to
understand status.

## Measurement limits

The user supplied a 25.15 m route intended to return to its start. It has no
per-leg timestamps or camera-frame alignment and is not a pointwise reference.
Reported distances have an 18 cm closure discrepancy and were preserved unchanged.
Independent segment scales prohibit a full-walk metric drift score.

IMU orientation/phone agreement is about 0.63° RMS. Uncorrected IMU integration
produced about 194.3 m path length and 190.4 m horizontal endpoint displacement.
These are separate baselines, not fused inputs or independent ground truth.
