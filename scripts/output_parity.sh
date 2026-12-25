#!/bin/bash
# Behavior-neutral refactor check: run the pipeline commands with two source
# trees on the same real inputs and compare every output file byte for byte.
# A generated EuRoC-format sequence (scripts/make_synthetic_euroc.py) also runs
# import-euroc → track-features → visual-odometry → evaluate-trajectory, since
# the real EuRoC data are not in the workspace.
#
# Usage: scripts/output_parity.sh REFERENCE_SRC CANDIDATE_SRC WORK_DIR
#   REFERENCE_SRC  e.g. a `git worktree add --detach /tmp/ref HEAD` checkout's src/
#   CANDIDATE_SRC  usually ./src (the working tree)
#   WORK_DIR       new scratch directory for outputs (not under data/)
#
# Paths that name the output directory are normalized before comparing.
# Also covered: diagnose-map, capture inspection (sensor-stream inspect,
# analyze-depth, replay-camera), calibration target/fit/validation, the IMU
# orientation and dead-reckoning baselines, and the viewer export (visualize).
# Known nondeterminism: checkerboard.pdf CreationDate (skipped below) and
# OpenCV calibration noise (compared with a tolerance below). SVG dates and
# element IDs are pinned below.
set -euo pipefail
reference=$(realpath "$1"); candidate=$(realpath "$2"); work=$3
root=$(cd "$(dirname "$0")/.." && pwd)
walk=$root/data/sessions/walking/20261017T183215.982977Z-45b7f9c2
tracks=$walk/analysis/current/tracks/tracks.jsonl
calibration=$root/data/sessions/rgb_calibration/20261018T071611.049465Z-3cb5f83c/calibration/calibration.json

run_suite() {
    local src=$1 out=$2
    local py="env PYTHONPATH=$src MPLBACKEND=Agg MPLCONFIGDIR=$work/mplconfig SOURCE_DATE_EPOCH=0 $root/.venv/bin/python -m fusionlab"
    mkdir -p "$out"
    $py track-features "$walk" --output-dir "$out/tracks" --max-frames 40 > "$out/tracks.stdout"
    $py two-view "$walk" --tracks "$tracks" --frame-a 1000 --frame-b 1010 --output-dir "$out/two_view" > "$out/two_view.stdout"
    $py camera-motion --tracks "$tracks" --calibration "$calibration" --frame-a 1000 --frame-b 1010 --output-dir "$out/motion" > "$out/motion.stdout"
    vo() { local name=$1; shift; $py visual-odometry --tracks "$tracks" --calibration "$calibration" --output-dir "$out/$name" "$@" > "$out/$name.stdout"; }
    vo baseline --max-frames 120
    vo local_ba --max-frames 120 --landmark-policy refinement --bundle-adjustment
    vo refined --max-frames 150 --pose-acceptance refined
    vo parallax --max-frames 150 --keyframe-policy parallax
    vo validation --max-frames 150 --landmark-policy validation
    vo multiview --max-frames 150 --landmark-policy multiview --bundle-adjustment
    vo stride1 --max-frames 150 --stride 1 --landmark-policy refinement --bundle-adjustment
    $py diagnose-vo "$out/local_ba" --capture "$walk" --output-dir "$out/diag" > "$out/diag.stdout"
    $py import-euroc "$work/euroc_source" --output-dir "$out/euroc" > "$out/euroc.stdout"
    $py track-features "$out/euroc" --display-rotation 0 --output-dir "$out/euroc_tracks" > "$out/euroc_tracks.stdout"
    $py visual-odometry --tracks "$out/euroc_tracks/tracks.jsonl" --calibration "$out/euroc/calibration.json" \
        --stride 1 --seed 0 --output-dir "$out/euroc_vo" > "$out/euroc_vo.stdout"
    $py evaluate-trajectory "$out/euroc_vo" --groundtruth "$out/euroc/groundtruth.json" \
        --output-dir "$out/euroc_eval" > "$out/euroc_eval.stdout"
    $py diagnose-map "$out/local_ba" --tracks "$tracks" --calibration "$calibration" \
        --output-dir "$out/map" > "$out/map.stdout"
    run_inspection "$src" "$out"
}

# Capture inspection, calibration, IMU baselines and the viewer export, on small
# archived recordings (data/README.md).
run_inspection() {
    local src=$1 out=$2
    local env_="env PYTHONPATH=$src MPLBACKEND=Agg MPLCONFIGDIR=$work/mplconfig SOURCE_DATE_EPOCH=0 $root/.venv/bin/python"
    local py="$env_ -m fusionlab" ss="$env_ -m sensor_stream" archive=$root/data/archive
    local cap=$archive/sensor_validation/rgb_depth_imu_usb/20261017T135543.510290Z-5d1bb1d1
    local gps=$archive/sensor_validation/gps_stationary/20261017T125220.359684Z-fb8c8f5e
    local imu=$archive/sensor_validation/stand/20261017T103705.799161Z-5e2ee2c0
    local slide=$archive/sensor_validation/slide_30cm/20261017T122557.998465Z-fef96df9
    local board=$root/data/sessions/rgb_calibration/20261018T071611.049465Z-3cb5f83c
    local second=$archive/calibration/20261018T071254.770740Z-aeef5133
    $ss inspect "$cap" --plot --plot-output "$out/inspect_cap.png" > "$out/inspect_cap.stdout"
    $ss inspect "$gps" --plot --plot-output "$out/inspect_gps.png" > "$out/inspect_gps.stdout"
    $ss analyze-depth "$cap" --output-dir "$out/depth" --plot > "$out/depth.stdout"
    $ss replay-camera "$cap" --output "$out/replay.html" > "$out/replay.stdout"
    $py orientation "$imu" --plot --plot-output "$out/orientation.png" \
        --output "$out/orientation.jsonl" --export-log "$out/orientation_log" > "$out/orientation.stdout"
    $py dead-reckoning "$slide" --acceleration-unit g --bias-interval 0 1 --plot \
        --plot-output "$out/dr.png" --export-log "$out/dr_log" > "$out/dr.stdout"
    $py visualize "$cap" --export-log "$out/visualize_log" --depth-metres-per-unit 0.001 > "$out/visualize.stdout"
    $py calibration-target --output-dir "$out/target" > "$out/target.stdout"
    $py calibrate-camera "$board" --square-mm 25 --stride 40 --output-dir "$out/calib" > "$out/calib.stdout"
    $py validate-calibration "$second" "$out/calib/calibration.json" --output-dir "$out/calib_val" > "$out/calib_val.stdout"
}

[ -e "$work" ] && { echo "WORK_DIR must be new: $work" >&2; exit 2; }
mkdir -p "$work/mplconfig"
# Fixed SVG element IDs (otherwise random per run); SOURCE_DATE_EPOCH fixes dates.
echo "svg.hashsalt: output-parity" > "$work/mplconfig/matplotlibrc"
"$root/.venv/bin/python" "$root/scripts/make_synthetic_euroc.py" "$work/euroc_source"
run_suite "$reference" "$work/reference"
run_suite "$candidate" "$work/candidate"
# Calibration outputs vary between identical runs (OpenCV threading): about
# 1e-11 relative in the intrinsics, up to ~3e-6 in the float32 per-view errors.
# Compare their text with every number (and the SHA-256 of the noisy
# calibration file) replaced, and the numbers to 1e-4.
same_within_noise() {
    "$root/.venv/bin/python" - "$1" "$2" "$work" <<'PY'
import re, sys
from math import isclose
work = sys.argv[3]
texts = [
    re.sub(
        r"[0-9a-f]{64}",
        "SHA256",
        open(path).read().replace(f"{work}/reference", "OUT").replace(f"{work}/candidate", "OUT"),
    )
    for path in sys.argv[1:3]
]
number = r"-?\d+\.\d+(?:[eE][-+]?\d+)?"
if re.sub(number, "#", texts[0]) != re.sub(number, "#", texts[1]):
    sys.exit(1)
pairs = zip(re.findall(number, texts[0]), re.findall(number, texts[1]))
sys.exit(0 if all(isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6) for a, b in pairs) else 1)
PY
}
compared=0; differing=0
while IFS= read -r file; do
    compared=$((compared + 1))
    if ! cmp -s "$work/reference/$file" "$work/candidate/$file" \
        && ! diff -q <(sed "s|$work/reference|OUT|g" "$work/reference/$file") \
                     <(sed "s|$work/candidate|OUT|g" "$work/candidate/$file") > /dev/null \
        && ! { [[ $file == ./calib* ]] \
               && same_within_noise "$work/reference/$file" "$work/candidate/$file"; }; then
        echo "DIFFERS: $file"; differing=$((differing + 1))
    fi
done < <(cd "$work/reference" && find . -type f ! -name checkerboard.pdf | sort)
echo "$compared files compared, $differing differ"
[ "$differing" -eq 0 ]
