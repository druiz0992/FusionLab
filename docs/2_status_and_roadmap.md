# 2. Status and roadmap

Updated 2026-12-25. Current milestone: **camera-only monocular VO research baseline**.
This document covers what works, what does not, and planned work;
[3. Experiment results](3_experiment_results.md) holds the evidence tables. The
words are explained in [words used in these docs](1_project_overview.md#words-used-in-these-docs).

**In short:** FusionLab can record the phone's sensors, calibrate its camera, follow
image features, and estimate the camera's motion from images alone. But the motion
estimate keeps breaking: on an 85 s walk it restarts about 30 times, each piece has
its own unknown scale, and there is no complete or metric trajectory yet. The gyro
can optionally guide VO's turns; acceleration, depth and GPS are recorded but not
yet used to help.

## What works

| Area | Current capability |
| --- | --- |
| Acquisition | IMU, GPS, RGB and rear depth recording over tested Wi-Fi/USB paths; inspection and shutdown draining |
| IMU baselines | Gyro integration and exploratory position integration; separate from VO |
| RGB calibration | Provisional 1920×1080 checkerboard fit, 34 views, 61% coverage, tilt up to 41°, held-out RMS 0.47 px |
| Visual frontend | Persistent LK feature tracks and two-view geometric diagnostics |
| Monocular VO | Triangulated landmarks, PnP, explicit losses/reinitialization and experimental refinements |
| Visualization | Source overlays, active segment-local path, diagnostics and portable/Rerun exports |
| Diagnostics | Failure reports, common-map CV comparison, spatial support and gyro angle checks |
| Benchmarking | EuRoC cam0 import and per-segment ground-truth evaluation (tested on generated fixtures and one simulated quadlab flight) |

Selected capture: [walking data index](../data/sessions/walking/20261017T183215.982977Z-45b7f9c2/README.md).
Selected calibration remains `needs_review`; it has not been independently validated
or silently applied to every camera recording.

## What does not work yet

On the original walking capture, the selected local-BA run has **29 tracking losses and
30 independent segments** over about 85 seconds. Its longest tracked span is
10.83 s. All scales are arbitrary and independent per segment. There is no valid
whole-walk trajectory, metric accuracy result or ground-truth-aligned evaluation.

VO uses RGB only unless `--gyro` is given, which adds rotation from the gyro.
Acceleration, depth and GPS do not contribute motion constraints. Independent IMU
experiments and gyro diagnostic plots do not constitute fusion.

## Limitation register

| ID | Problem, in plain words | Tried so far | Next |
| --- | --- | --- | --- |
| L1 | Tracking is lost often: the pose fails the support gates | Failure reports; trying pose acceptance and keyframe variants | Test on data with ground truth (EuRoC, quadlab) and against ORB-SLAM3; look at the frames just before losses |
| L2 | Landmarks are made from views too close together, so their distances are poor and the map runs out ("starves") | Third-view validation; refining landmark positions; `diagnose-map` (2026-10-21) showed that keyframes too close together starve the map | Validate `first-view` triangulation on new walks; check parallax keyframes on ground truth |
| L3 | Bundle adjustment fits the window better but often makes the current frame fit its whole map worse | Robust local BA with fixed anchor poses; updates that make the current frame worse are refused | Make the window's goal agree with the whole map; don't just remove the guard |
| L4 | Some poses jump, and the constant-velocity check can't tell if the jump is wrong | Comparing pose guesses on the same map; image reports of the largest jumps | Review jumps with weak support or rotation that disagrees with the gyro; test on other recordings |
| L5 | Camera calibration and sensor timing are uncertain | Checkerboard fit; depth units measured by experiment; gyro angle checks | Validate the calibration on a new capture; measure camera-to-IMU rotation and time offset; align RGB and depth |
| L6 | No real-world scale, and pieces can't be joined | Each piece is labelled and kept separate | Use depth for scale, or properly started visual-inertial odometry; relocalization and loop closure later |
| L7 | Unknown how well it works on other data | Synthetic tests; one main development walk; one simulated quadlab flight | Benchmarks and new real recordings; never tune to one route |
| L8 | The phone's acceleration has gravity already removed, but IMU preintegration (Forster) needs raw specific force | Identified; Stray Scanner recordings do keep gravity | Get raw specific force before preintegrating phone data |

## Defaults and recommended inspected run

CLI defaults remain baseline pose acceptance, baseline keyframe policy, baseline
landmark policy, BA disabled, stride five and seed zero. The inspected run uses
`landmark_policy=refinement` with BA enabled. It is an experiment to inspect,
not a new default or a production recommendation. For new experiments use
`landmark_policy=first-view` at stride one
([evidence](3_experiment_results.md#triangulating-from-each-tracks-first-view)).

Source-space residual summaries can precede BA; selected-window BA costs and
common-map post-BA diagnostics are different quantities. They must not be compared
as if they were a single independent accuracy metric.

## Reference check on the phone capture

ORB-SLAM3 provides an external monocular comparison on the existing walk.
At 640×360 it tracked 55.6% of full-rate frames (longest span 10.93 s), and 40.2%
of stride-five frames (8.49 s). It also loses tracking and creates multiple maps.
Different recovery policies prevent ranking methods by loss counts alone. See
[experiment results](3_experiment_results.md#established-monocular-reference-on-the-walking-capture).
This reinforces inspecting shared failure windows and calibration/image assumptions;
it does not establish the cause or independently validate either trajectory.

Image review on 2026-10-18 found plain-wall views and blurred turns around several
losses. The fixed calibration also gave low residuals on two earlier captures
(median view held-out-corner RMS 0.132/0.240 px), weakening the gross-miscalibration
hypothesis for that setup. Shared screen-target errors and walking camera-mode
changes remain unresolved. Next physical step: a separate printed-target
verification capture, evaluated without refitting; see the
[procedure](5_camera_and_visual_odometry.md#validate-an-existing-fit-without-refitting).

## New textured walks

The earlier textured recording `20261018T125813.647700Z-7b9ace2a`
accumulated 45.1 s receive backlog in its prior audit; its recorded directory is
no longer present in this workspace. The [latest recapture](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/README.md)
contains 69.34 s RGB, 12.29 s backlog growth, no protocol errors, and all 4,035
camera/depth assets verified. It includes IMU and GPS; this was not an RGB-only
throughput isolation experiment. Source timestamps are regular enough for offline VO.

On the recapture, ORB-SLAM3 full rate tracks 94.4% with a longest span of 51.73 s
(one loss, two maps). At stride five it sustains 18.53 s (three losses, four maps).
FusionLab refinement + BA at stride five sustains only 7.00 s with 21 losses and
22 independent segments. See the [comparison](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/analysis/comparisons/monocular/README.md).
The comparison report also links a source-timed ORB camera/3D-path Rerun replay,
with independent map panels and no accuracy claim. This exposes an estimator/frontend
continuity gap even with a common frame selection; the full-rate result also
highlights the effect of temporal subsampling.

User reports starting/ending at the same place. GPS endpoints differ by 9.56 m,
with reported covariance-axis scales about 14.18/4.73 m; this does not verify route
accuracy. Multiple maps/segments and untimed endpoints preclude a valid simple
closure score.

The follow-up FusionLab stride-one run processes all 2,080 frames: 94.0% tracked,
22 losses/23 segments, longest span 17.50 s versus 7.00 s at stride five. Median
segment span falls from 2.17 to 0.67 s; fragmentation remains. Of 22 losses, 18
lack enough visible mapped landmarks; 89.4% of admitted landmark observations
have <2-degree triangulation angle, versus 44.6% at stride five. These diagnostics
motivate inspecting map refresh, landmark baseline and observation management,
not simply loosening gates. The same frame-based BA settings cover less time at
full rate, so this is not a time-normalized optimization ablation. See the
[full-rate experiment](../data/sessions/walking_textured/20261018T131057.054271Z-8e72c47e/analysis/comparisons/monocular/README.md#fusionlab-full-rate-experiment).
No estimator defaults were changed. Independent trajectory accuracy remains unvalidated.

## Next work

**Unfinished (2026-12-25): code cleanup before per-track triangulation.** The user
asked to finish cleaning before more algorithm work. Done (each step proven
byte-identical with `scripts/output_parity.sh`, 257 files): every function typed
and mypy enforcing it; every public function documented; layers without cycles
(`fusionlab/pipelines/`, checked by `tests/unit/test_import_layers.py`); one PnP
acceptance rule (`pnp.passes_support_gates`); the VO estimator split into
`LandmarkMap` and `LocalBundleWindow`; the motion diagnostics split into checks,
replay and report; and the five longest functions split (receiver `_receive`,
viewer `api.publish` and `rerun_backend.publish`, `integrate_position`,
`export_capture`), each also compared old against new on the same inputs. The
receiver was checked over local TCP only, not with a live phone. Next actions:
1. Remaining functions over 40 lines (50, the longest 67, 2026-12-25): every
   function over 50 lines that mixed several jobs is split. The rest are single
   steps made long by docstrings, result dictionaries or argument lists
   (`run_odometry`, `estimate_motion`, `diagnose_run`, `refine_landmark`).
   `scripts/output_parity.sh` now also covers capture inspection, calibration,
   the IMU baselines, `diagnose-map` and the viewer export (563 files).
2. Then item 2 below: per-track triangulation as an opt-in landmark variant.

The misleading trajectory rotation score is resolved (2026-12-25):
`evaluate-trajectory` now reports the relative pose error, whose rotation part
needs no alignment ([benchmarking](7_benchmarking.md#evaluate)).

**Unfinished (2026-10-18): real EuRoC benchmark run.** EuRoC cam0 import and
timestamp-associated ground-truth evaluation are implemented and tested on
generated fixtures ([workflow](7_benchmarking.md)). The real MH_01_easy run is
blocked on dataset access: the legacy download host timed out and the current ETH
archive returned a rate-limit page. On 2026-10-21 the legacy host still timed out
and the ETH Research Collection (via the dataset DOI) returned HTTP 429 to automated
requests, so `data/benchmarks/euroc/` is still absent. The dataset must be downloaded
in a browser. Next action: obtain the extracted sequence, run the two documented
configurations and record coverage, losses and per-segment aligned errors in the
experiment results.

1. Establish a calibrated ground-truth benchmark and a credible reference method
   before accumulating more phone-specific tweaks.
2. Map maintenance (diagnosed 2026-10-21, [results](3_experiment_results.md#map-maintenance-at-full-rate)):
   losses are mostly map starvation from 1–2-frame triangulation baselines while
   usable parallax goes unused. Per-track triangulation was added on 2026-12-25
   as `--landmark-policy first-view` and roughly halves the remaining losses at
   full rate ([results](3_experiment_results.md#triangulating-from-each-tracks-first-view)).
   It also lost tracking least on one unseen, hard walk (2026-12-25), so it is the
   recommended experimental setting at stride one. Before making it a default,
   test it on a normally lit unseen walk (`scripts/process_inbox.py` scores every
   new one). Fast turns were the largest remaining error; guiding them with the
   gyro (`--gyro`, 2026-12-25) removed most of it on the three Stray walks
   ([results](3_experiment_results.md#guiding-turns-with-the-gyro)) and needs the
   same unseen-walk test. Correcting the phone's measured lens distortion
   (`import-stray --lens`, 2026-12-26) reduced position errors on all three but
   added losses on the hard one
   ([results](3_experiment_results.md#correcting-the-phones-lens-distortion));
   finding out why comes before making it a default. What remains is losses where too few landmarks are
   visible, and segments that stay unconnected afterwards. Candidates after that:
   bootstrap hysteresis for single-frame
   segments in hard windows, and culling/re-refining drifting older landmarks.
   `parallax` keyframes stay a candidate until EuRoC shows accuracy.
3. Validate on a separate recording. Gate any new default on continuity, geometric
   consistency, failures and independent accuracy, not only fewer resets.
4. Proceed to depth assistance or IMU fusion after their geometry/time assumptions
   are validated. They should be separate comparable methods, not hidden patches.

## Roadmap

The sequence below distinguishes implemented experiments from planned methods.
See [1. Project overview](1_project_overview.md) for the current implementation.

| Step | Algorithm | Status / prerequisite |
| --- | --- | --- |
| 1 | Gyroscope orientation integration | Implemented experimental baseline |
| 2 | IMU position dead reckoning | Implemented; substantial drift |
| 3 | Visual feature tracking | Implemented initial Shi–Tomasi/LK method |
| 4 | Monocular visual odometry | **In progress:** fragmented experimental estimator; refinements and diagnostics implemented |
| 5 | Depth-assisted visual odometry | Planned; validate RGB–depth geometry, units and timing first |
| 6a | Error-state EKF | Planned; explicit motion/observation models and independently characterized inputs |
| 6b | SO(3) foundations and IMU preintegration | Planned; can start with synthetic specific-force measurements independently of camera calibration |
| 6c | Factor-graph visual–inertial estimation | Planned; Forster implementation track alongside EKF |
| 7 | Loop closure and pose-graph optimization | Planned |
| 8 | Mapping | Deferred until localization machinery is usable; real captures or real floor-plan imagery |
| 9 | Particle-filter localization | Planned; requires an existing map and observation model |

### Shared experimental interfaces

The eventual algorithm boundary should specify replayable inputs, explicit units,
frames and timestamps; outputs should carry poses, status and uncertainty only
when estimated. Methods must use common evaluation data and explicit alignment.
The standalone viewer API already provides the rendering boundary; a general
interchangeable algorithm/pipeline framework is not implemented yet.

### Forster implementation track

Target: [Forster et al., On-Manifold Preintegration for Real-Time Visual-Inertial
Odometry](https://rpg.ifi.uzh.ch/docs/TRO16_forster.pdf).

1. SO(3) exponential/logarithm maps, perturbations and Jacobians; numerical tests.
2. Preintegrated rotation, velocity and position between keyframes; known-motion tests.
3. Covariance propagation, bias Jacobians and first-order bias correction;
   Monte Carlo and reintegration comparisons.
4. Pose/velocity/bias states, inertial residuals, priors and batch factor-graph tests.
5. Calibrated visual constraints, scale/gravity/velocity/bias initialization and
   structureless visual factors; joint visual–inertial estimation.
6. Incremental smoothing and relinearization; compare against batch estimates,
   benchmark ground truth and later phone captures.

This is one estimator track, not a replacement for EKF or other experiments.
Preintegration does not require completing EKF first. The phone currently supplies
acceleration experimentally supported as gravity compensated; the paper assumes
specific force with gravity handled by the estimator. Resolve that mismatch for
phone data. Synthetic tests can use the correct model immediately.

Camera–IMU geometry/timing, noise conventions and independent validation remain
prerequisites. The existing local visual BA is not the paper's inertial graph.
