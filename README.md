# FusionLab

A Python 3.12 laboratory for learning and comparing localization algorithms on
recordings from an iPhone running the SensorStream app (IMU, GPS, RGB camera and
rear depth). No ROS2 needed.

**Current milestone:** experimental camera-only monocular visual odometry. It still
loses tracking and does not yet reconstruct a walk continuously; see
[status](docs/2_status_and_roadmap.md).

This file explains how to install and run everything. Design, results and plans
are in the [numbered documents](#documentation-map).

## How the pieces fit together

```text
 iPhone ──► sensor-stream listen --record ──► capture folder
                                               (camera/, depth/, events.jsonl, metadata.json)
                                                    │
     checkerboard capture ──► calibrate-camera ──► calibration.json
                                                    │
                    capture ──► track-features ──► tracks.jsonl   (2-D feature tracks)
                                                    │
        tracks + calibration ──► visual-odometry ──► poses.jsonl   (camera trajectory)
                                                    │
               ┌────────────────────────────────────┼─────────────────────────┐
           diagnose-vo                         diagnose-map          evaluate-trajectory
     (motion checks vs. gyro)          (why the map ran out)      (score vs. ground truth)
```

Three programs are installed:

| Program | Role |
| --- | --- |
| `sensor-stream` | Receive, record and inspect phone data |
| `fusionlab` | Processing and algorithms: calibration, tracking, VO, IMU baselines, evaluation |
| `fusion-viewer` | Open portable viewer logs in Rerun |

The words used in this file and in the docs (VO, track, landmark, PnP,
segment, ...) are explained with examples in
[words used in these docs](docs/1_project_overview.md#words-used-in-these-docs).

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,odometry,viewer,plot,live,benchmark]"
```

That installs everything. To install less, start from the base `-e .` (enough for
capture) and add extras:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `tracking`, `calibration` | OpenCV, NumPy | Feature tracking, camera calibration |
| `odometry` | OpenCV, NumPy, SciPy | VO, landmark refinement, bundle adjustment |
| `benchmark` | PyYAML, NumPy, SciPy, OpenCV, Matplotlib | EuRoC import and evaluation |
| `plot` | Matplotlib | `--plot` outputs |
| `viewer` | Rerun SDK 0.39.0 | `--viewer`, `--rrd`, `fusion-viewer open` |
| `live` | Pillow | Live camera preview (Linux also needs `python3-tk`) |
| `dev` | black, mypy | Formatting and type checking |

Run all commands from the project root with `.venv` active. Every command supports
`--help`.

## Try it in one minute (no phone, no downloads)

Recordings are not in the Git repository, so a fresh clone has no data. This
generates a small synthetic EuRoC-format sequence with exact ground truth and runs
the full pipeline on it:

```bash
DEMO=data/benchmarks/synthetic_demo
python scripts/make_synthetic_euroc.py "$DEMO/source"
fusionlab import-euroc "$DEMO/source" --output-dir "$DEMO/capture"
fusionlab track-features "$DEMO/capture" --display-rotation 0 \
  --output-dir "$DEMO/capture/analysis/current/tracks"
fusionlab visual-odometry --tracks "$DEMO/capture/analysis/current/tracks/tracks.jsonl" \
  --calibration "$DEMO/capture/calibration.json" --stride 1 --seed 0 \
  --output-dir "$DEMO/capture/analysis/runs/baseline"
fusionlab evaluate-trajectory "$DEMO/capture/analysis/runs/baseline" \
  --groundtruth "$DEMO/capture/groundtruth.json" \
  --output-dir "$DEMO/capture/analysis/comparisons/baseline"
```

Open `$DEMO/capture/analysis/comparisons/baseline/report.md` and `trajectory.svg`.
The output folders must not already exist; delete `$DEMO` to run it again. The scene
is simple dots on gray, so the score shows that the pipeline runs, not real-world
accuracy.

## Workflow with your own phone recording

Each step writes into a **new** output folder. Put experiments under the capture's
`analysis/runs/<name>/`, not `/tmp`, and never reuse a folder (see
[data layout](docs/1_project_overview.md#data-layout)). The examples use these
variables; set them to your own paths:

```bash
CAPTURE=data/sessions/new_experiment/<recorded-folder>
CALIBRATION=data/sessions/my_calibration/<recorded-folder>/calibration/calibration.json
```

On the original development machine, the selected inputs are listed in the
[data index](data/README.md). A calibration must match the camera, zoom and
processing, not just the resolution.

### 1. Record

```bash
# Wi-Fi: phone and laptop on the same 5 GHz network; the app sends to the laptop's LAN IP, port 5678.
sensor-stream listen --record --output-dir data/sessions/new_experiment
# USB, with a live camera preview:
sensor-stream listen --transport usb --live --record --output-dir data/sessions/new_experiment
```

Turn on the sensors you want in the app. Press Ctrl+C to stop; the listener drains
and saves the remaining samples. Each recording becomes a new timestamped folder
inside `--output-dir`. USB needs usbmuxd, a data-capable cable, an unlocked phone
and trust/pairing when requested. Use 5 GHz Wi-Fi for the camera: on 2.4 GHz the
images fell further and further behind. See
[Wi-Fi or USB](docs/4_sensors_and_acquisition.md#wi-fi-or-usb).

### 2. Check what was recorded

```bash
sensor-stream inspect "$CAPTURE" --plot      # summary, plus analysis.png in the capture
fusionlab visualize "$CAPTURE"               # browse camera, depth and IMU in Rerun
```

### 3. Calibrate the camera (once per camera setup)

```bash
fusionlab calibration-target                 # printable checkerboard in docs/calibration_target/
fusionlab calibrate-camera CHECKERBOARD_CAPTURE --square-mm 25
fusionlab validate-calibration SECOND_CHECKERBOARD_CAPTURE CHECKERBOARD_CAPTURE/calibration/calibration.json \
  --output-dir NEW_VALIDATION_FOLDER
```

Record the checkerboard with step 1 first. Measure the printed squares yourself and
pass that size. `calibrate-camera` writes `calibration.json` and corner images to
`CHECKERBOARD_CAPTURE/calibration/`. `validate-calibration` scores that fit on a
**separate** capture. Full procedure:
[camera calibration](docs/5_camera_and_visual_odometry.md#camera-calibration).

### 4. Track features

```bash
fusionlab track-features "$CAPTURE" --output-dir "$CAPTURE/analysis/runs/tracks" \
  --display-rotation 90 --rrd "$CAPTURE/analysis/runs/tracks/replay.rrd"
TRACKS="$CAPTURE/analysis/runs/tracks/tracks.jsonl"
```

Writes `tracks.jsonl`, `summary.json` and overlay images. `--display-rotation`
only rotates overlays for viewing; tracking coordinates are unchanged.

### 5. Run visual odometry

```bash
OUTPUT="$CAPTURE/analysis/runs/vo_refinement_ba"
fusionlab visual-odometry --tracks "$TRACKS" --calibration "$CALIBRATION" \
  --landmark-policy refinement --bundle-adjustment --seed 0 \
  --output-dir "$OUTPUT" --rrd "$OUTPUT/replay.rrd"
python -m rerun "$OUTPUT/replay.rrd"
```

Writes `poses.jsonl`, `summary.json`, `failures.md` (each tracking loss) and
`geometry_audit.md`. The replay shows camera overlays, a segment-local XZ path and
tracking diagnostics. Units are **arbitrary**, not metres, and the path clears at
each tracking loss.

This example uses the experimental configuration that was inspected most, not the
CLI defaults. Before choosing variants, read
[defaults and the inspected run](docs/2_status_and_roadmap.md#defaults-and-recommended-inspected-run)
and [experiment results](docs/3_experiment_results.md).

### 6. Find out why it failed

```bash
fusionlab diagnose-vo "$OUTPUT" --capture "$CAPTURE" \
  --output-dir "$CAPTURE/analysis/runs/motion_checks"
fusionlab diagnose-map "$OUTPUT" --output-dir "$CAPTURE/analysis/runs/map_checks"
```

- `diagnose-vo` re-runs the saved configuration, checks that it reproduces, then
  compares each pose with a constant-velocity prediction and with the gyro. It
  writes a ranked browser report, `index.html`. With BA it can take minutes.
- `diagnose-map` reads the saved run without re-running it. For each tracking loss
  it reports visible tracks versus mapped landmarks, triangulation outcomes, the
  age of the reference keyframe and the parallax available to each track.

## Other tools

### Score against real ground truth (EuRoC)

Download a sequence (e.g. `MH_01_easy`, ASL format) as described in
[benchmarking](docs/7_benchmarking.md#euroc-monocular-benchmark), then run the same
commands as in [Try it in one minute](#try-it-in-one-minute-no-phone-no-downloads)
with `SOURCE=data/benchmarks/euroc/source/MH_01_easy` and
`CAPTURE=data/benchmarks/euroc/MH_01_easy`. Use `--stride 1` on EuRoC. How to read
the report: [benchmarking](docs/7_benchmarking.md). The external ORB-SLAM3 driver:
[benchmarks/orbslam3](benchmarks/orbslam3/README.md).

### Record away from the laptop (Stray Scanner + Dropbox)

When you only have the phone, record with the free
[Stray Scanner](https://github.com/strayrobots/scanner) app instead of
SensorStream. It records on the phone, and Apple's own tracking (ARKit) gives a
reference path to score VO against. ARKit is not true ground truth, but it is
good enough to see whether VO follows the walk.

1. Record in Stray Scanner.
2. In the app, share the recording and save it to Dropbox, in the `FusionLab`
   folder (any subfolder works; a `.zip` works too).
3. Wait. The laptop checks every 10 minutes. Results appear in
   `FusionLab/results/<name>/` on Dropbox: open `STATUS.txt` first (OK or
   FAILED and why, with the main numbers), then `report.md` and
   `trajectory.svg` in the folder of each VO setting.

On the laptop this is `scripts/process_inbox.py`, run by cron. It waits until
Dropbox reports "Up to date" and the recording has not changed for 5 minutes,
moves it to `data/sessions/stray/<name>/source` (freeing Dropbox space), and
runs `import-stray` → `track-features --display-rotation 0`, then
`visual-odometry` → `evaluate-trajectory` once per setting listed in `VARIANTS`
in the script, so settings can be compared on every walk. A failed
recording stays in Dropbox and is not retried until it changes. Its log is in
`~/.local/state/fusionlab/inbox.log`.

Run the same steps by hand on one recording:

```bash
fusionlab import-stray path/to/recording --output-dir data/sessions/stray/walk/capture
```

On the phone it was measured with, add
`--lens data/calibrations/iphone17pro_stray_lens.json` to correct lens distortion
([how it was measured](docs/5_camera_and_visual_odometry.md#stray-scanner-lens)).

Then continue as in [Track features](#4-track-features) with `--display-rotation 0`.
To guide VO's turns with the phone's gyro, add `--gyro` and the capture
([how it works](docs/5_camera_and_visual_odometry.md#optional-guiding-turns-with-the-gyro)):

```bash
CAPTURE=data/sessions/stray/walk/capture
fusionlab visual-odometry --tracks "$CAPTURE/analysis/runs/tracks/tracks.jsonl" \
  --calibration "$CAPTURE/calibration.json" --landmark-policy first-view --stride 1 \
  --gyro "$CAPTURE" --output-dir "$CAPTURE/analysis/runs/vo_gyro"
```

Not imported yet: LiDAR depth.

### IMU baselines

These are separate baselines, not sensor fusion, and they do not feed VO
(`visual-odometry --gyro` is separate).

```bash
fusionlab orientation "$CAPTURE" --viewer                      # gyro integration vs phone orientation
fusionlab dead-reckoning "$CAPTURE" --acceleration-unit g --viewer --route "$CAPTURE/route.json"
fusionlab replay "$CAPTURE" --speed 1 --acceleration-unit g    # IMU samples as JSON lines
```

### Two-frame geometry checks

```bash
fusionlab two-view "$CAPTURE" --tracks "$TRACKS" --frame-a 1000 --frame-b 1010 \
  --output-dir "$CAPTURE/analysis/runs/two_view"
fusionlab camera-motion --tracks "$TRACKS" --calibration "$CALIBRATION" \
  --frame-a 1000 --frame-b 1010 --output-dir "$CAPTURE/analysis/runs/motion"
```

`two-view` is uncalibrated geometry between two frames. `camera-motion` gives the
calibrated rotation and translation direction between them.

### Capture diagnostics

```bash
sensor-stream replay-camera "$CAPTURE"       # browser replay: source vs receive timing
sensor-stream analyze-depth "$CAPTURE" --plot
```

### Viewer examples

```bash
python examples/viewer_producer.py               # writes demo.fvl
fusion-viewer open demo.fvl
python examples/localization_demo.py --output localization-demo.fvl
fusion-viewer open localization-demo.fvl --rrd localization-demo.rrd
```

These are synthetic rendering demos, not algorithms. See [viewer](docs/6_viewer.md).

## Command reference

Defaults are shown in brackets. `--viewer` opens Rerun, `--rrd PATH` writes a Rerun
file without a GUI, and `--export-log DIR` writes a portable viewer log instead.

### `sensor-stream`

**`listen`**: receive and optionally record.
- `--transport {wifi,usb}` [wifi]
- Wi-Fi: `--host` [0.0.0.0], `--port` [5678]
- USB: `--usb-port` (port on the phone) [2345], `--usb-udid` (pick one of several phones)
- `--record`, `--output-dir` [data/sessions; needs `--record`]
- `--duration SECONDS`: stop after this time; the timer starts when the listener
  starts, including the wait for a connection [unlimited]
- `--live`: camera preview window; `--display-rotation {0,90,180,270}` rotates the
  preview only
- `--queue-capacity` [4096], `--overflow-policy {raise,drop_oldest}` [raise]
- `--print-samples`

**`inspect CAPTURE`**: summarize a capture. `--plot` (saves `analysis.png` in the
capture), `--plot-output PATH` (implies `--plot`).

**`replay-camera CAPTURE`**: browser replay of source vs receive timing.
`--output HTML` [CAPTURE/camera_replay.html].

**`analyze-depth CAPTURE`**: depth validity and timestamp-paired RGB edges.
`--output-dir`, `--tolerance-ms` [20], `--camera-stream` (when there are several),
`--edge-threshold` (raw depth units) [100], `--plot`.

### `fusionlab`: captures and IMU

**`visualize CAPTURE`**: `--rrd`, `--export-log`, `--depth-metres-per-unit`
(explicit depth scale, e.g. `0.001` for the tested rear depth).

**`orientation CAPTURE`**: `--max-gap SECONDS` (restart integration across larger
gaps) [0.1], `--inverse-reference` (treat the phone quaternion as world-to-body),
`--plot`, `--plot-output`, `--output JSONL`, `--viewer`, `--rrd`, `--export-log`.

**`dead-reckoning CAPTURE`**: `--acceleration-unit {g,m/s2}` (required),
`--bias-interval START END` (a stationary interval you have checked, in seconds
from the first sample), `--stationary START END` (repeatable; resets velocity),
`--max-gap` [0.1], `--route route.json` (shown separately, not aligned), `--plot`,
`--plot-output`, `--output`, `--summary-output`, `--viewer`, `--rrd`, `--export-log`.

**`replay CAPTURE`**: `--speed` (0 immediate, 1 recorded timing, 2 twice as fast)
[0], `--acceleration-unit {g,m/s2}` (also output SI samples).

### `fusionlab`: calibration

**`calibration-target`**: `--output-dir` [docs/calibration_target].

**`calibrate-camera CAPTURE`**: `--square-mm` (required; measured printed square),
`--columns`/`--rows` (inner corners, not squares) [9×6], `--stride` [15],
`--max-views` [40], `--camera-stream`, `--output-dir` [CAPTURE/calibration].

**`validate-calibration CAPTURE CALIBRATION_JSON`**: `--output-dir` (required, new),
`--stride` [60], `--max-views` [40], `--image-list` (a previous `detections.json`
whose `accepted_images` replace stride sampling).

### `fusionlab`: tracking and VO

**`track-features CAPTURE`**: `--output-dir` (required), `--max-width` [640],
`--max-features` [400], `--max-frames` (for quick tests), `--camera-stream`,
`--display-rotation {0,90,180,270}` (overlays only), `--viewer`, `--rrd`.

**`two-view CAPTURE`**: `--tracks`, `--output-dir` (required), `--frame-a` [0],
`--frame-b` [10], `--display-rotation`.

**`camera-motion`**: `--tracks`, `--calibration`, `--output-dir` (required),
`--frame-a` [1000], `--frame-b` [1010].

**`visual-odometry`**: `--tracks`, `--calibration`, `--output-dir` (required), plus:

| Option | Values [default] |
| --- | --- |
| `--pose-acceptance` | [`baseline`], `refined` |
| `--keyframe-policy` | [`baseline`], `parallax` |
| `--landmark-policy` | [`baseline`], `validation`, `refinement`, `multiview`, `first-view` |
| `--bundle-adjustment` | off unless given |
| `--gyro CAPTURE` | off unless given; experimental |
| `--camera-from-imu FILE` | [`CAPTURE/camera_from_imu.json`]; JSON 3×3 rotation for `--gyro` |
| `--stride` | [5] (use 1 on EuRoC) |
| `--seed` | [0] |
| `--max-frames`, `--viewer`, `--rrd` | quick tests and visualization |

### `fusionlab`: diagnostics and evaluation

**`diagnose-vo RUN_DIR`**: `--capture`, `--output-dir` (required),
`--imu-offset-ms` (shift camera timestamps when looking up IMU samples),
`--camera-from-imu FILE` (JSON 3×3 rotation; without it only rotation magnitudes
are compared).

**`diagnose-map RUN_DIR`**: `--output-dir` (required), `--tracks`/`--calibration`
(override the paths saved in the run; older runs saved historical paths),
`--reference-states` (ORB-SLAM3 `states.csv`, to report its state at each loss).

**`import-euroc SOURCE`**: `--output-dir` (required). `SOURCE` is an extracted ASL
sequence or its `mav0/` folder.

**`import-stray SOURCE`**: `--output-dir` (required), `--pose-axes` (camera axes of
the recorded poses: `opencv` = x right, y down, z forward, which is what Stray
writes; `arkit` = x right, y up, z backward) [opencv], `--lens FILE` (this
phone's measured lens distortion) [none]. `SOURCE` is a Stray Scanner recording folder (`rgb.mp4`,
`odometry.csv`). Writes frames as JPEG, intrinsics at the video's resolution
(lens distortion zero without `--lens`) and the ARKit poses as `groundtruth.json`.

**`evaluate-trajectory RUN_DIR`**: `--groundtruth`, `--output-dir` (required),
`--max-gap-ms` (largest ground-truth gap to interpolate) [50], `--rpe-delta-s`
(relative pose error compares motion over this many seconds) [1].

### `fusion-viewer`

**`open LOG`**: open a portable log in Rerun; `--rrd PATH` exports instead.

## Development

### Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v                    # full suite
PYTHONPATH=src python -m unittest discover -s tests/unit -t tests         # unit only (fast)
PYTHONPATH=src python -m unittest discover -s tests/integration -t tests  # integration only
PYTHONPATH=src python -m unittest discover -s tests -p test_policies.py   # one file
```

- `tests/unit/` mirrors the source tree (`sensor_stream`, `fusionlab`,
  `fusion_viewer`, `benchmarks`).
- `tests/integration/` covers end-to-end capture, pipelines and viewer exports.
- Shared fixtures are in `tests/support/`.

Tests that need a missing optional extra are skipped, so install all extras before
validating algorithms. Passing tests check behavior on synthetic fixtures; they do
not establish real-world localization accuracy.

### Formatting and type checking

```bash
python -m black --workers 1 src tests examples benchmarks   # generated Protobuf is excluded
python -m mypy src/fusionlab/vision/rays.py                 # check the modules you change
```

mypy is configured in `pyproject.toml`; OpenCV, SciPy and Rerun are treated as
untyped. The project is not yet mypy-clean as a whole (progress is in the
[status note](docs/2_status_and_roadmap.md#next-work)). Fully annotated modules
should also pass with `--disallow-untyped-defs`. These are the VO estimator, `pnp`,
`triangulation`, local BA, calibrated motion, feature tracking, VO motion
diagnostics, the VO replay, ground-truth evaluation and the EuRoC importer. Array
annotations use `fusionlab._typing` aliases imported under `TYPE_CHECKING`, so
NumPy stays optional at runtime.

### Refactor output parity

```bash
scripts/output_parity.sh REFERENCE_SRC CANDIDATE_SRC WORK_DIR
```

For refactors that should not change behavior. It runs the walking-capture
commands (tracking, VO policy variants, two-view, camera-motion, diagnose-vo) and
the synthetic EuRoC pipeline with both source trees, then compares every output
byte for byte. Make `REFERENCE_SRC` from a `git worktree add --detach` checkout of
the previous commit. It needs the local walking capture.

### Data layout audit

```bash
python3 scripts/restore_data_layout.py --check
```

Checks that the recorded data consolidation is intact. `--restore` reverses those
moves; do not use it just to validate. Read the [data index](data/README.md) first.

## Documentation map

| Document | Contents |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Working rules for every development session |
| [docs/1_project_overview.md](docs/1_project_overview.md) | Purpose, packages, source map, data layout |
| [docs/2_status_and_roadmap.md](docs/2_status_and_roadmap.md) | What works, what fails, what comes next |
| [docs/3_experiment_results.md](docs/3_experiment_results.md) | Measured outcomes of each attempted variant |
| [docs/4_sensors_and_acquisition.md](docs/4_sensors_and_acquisition.md) | Sensor conventions, acquisition API, wire protocol |
| [docs/5_camera_and_visual_odometry.md](docs/5_camera_and_visual_odometry.md) | Calibration, feature tracking, VO pipeline |
| [docs/6_viewer.md](docs/6_viewer.md) | Standalone viewer API |
| [docs/7_benchmarking.md](docs/7_benchmarking.md) | EuRoC and ORB-SLAM3 comparisons, evaluation conventions |
| [data/README.md](data/README.md) | Active captures, selected results, archive |
