"""Process Stray Scanner recordings that arrive in a Dropbox folder, unattended.

Meant to run every few minutes from cron while you are away from the laptop:
record on the phone with Stray Scanner, save the recording into the Dropbox
`FusionLab` folder, and the results appear in `FusionLab/results/<name>/` on
the phone a few minutes later. Nothing needs to be done on the laptop.

What one run does:

1. Finds recordings anywhere under the inbox root (default `~/Dropbox/FusionLab`,
   except its `results/` folder): a folder holding `odometry.csv` and
   `rgb.mp4`, or a `.zip` of one.
2. Skips any recording changed in the last `--settle-min` minutes (it may still
   be syncing) and any already processed (remembered in the state file, by
   path, size and modification time, so a re-uploaded recording is processed
   again).
3. For each new recording: moves it out of Dropbox into
   `data/sessions/stray/<name>/source` (this frees Dropbox space; a `.zip` is
   extracted there, refusing unsafe paths and links), then runs
   import-stray → track-features, then visual-odometry → evaluate-trajectory
   against the ARKit reference poses once per entry of VARIANTS, so settings
   can be compared on every walk.
4. Writes `results/<name>/`: `STATUS.txt` (OK or FAILED and why, and one
   summary per variant), `log.txt`, and per variant a folder with `report.md`,
   `trajectory.svg` and `summary.json`. A failed recording stays in
   the inbox and is not retried until it changes.

Only one run works at a time (a lock file); a run that finds the lock taken
exits at once. Output of each run is appended to the log file.

Usage: python scripts/process_inbox.py [--inbox DIR] [--sessions DIR]
       [--state FILE] [--settle-min N] [--dry-run]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = Path.home() / ".local/state/fusionlab"
RESULTS = "results"
# A zip may not unpack to more than this (bytes); guards against zip bombs.
MAX_UNZIPPED_BYTES = 20 * 1024**3
# Longest any one pipeline step may run (seconds).
STEP_TIMEOUT_S = 3 * 3600
LOG_TAIL_LINES = 40
# VO settings run on every recording: folder name → visual-odometry options.
# `{capture}` stands for the imported capture's folder.
VARIANTS: dict[str, list[str]] = {
    "baseline": [],
    "refinement": ["--landmark-policy", "refinement"],
    # Works best on every camera frame (docs/3_experiment_results.md).
    "first-view-full-rate": ["--landmark-policy", "first-view", "--stride", "1"],
    # The same, with each turn guided by the phone's gyro.
    "first-view-gyro": [
        *("--landmark-policy", "first-view", "--stride", "1"),
        *("--gyro", "{capture}"),
    ],
}
DROPBOX_CLI = Path.home() / ".local/bin/dropbox.py"


def main() -> int:
    """Parse arguments, take the lock, and process every ready recording."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inbox", type=Path, default=Path.home() / "Dropbox/FusionLab")
    parser.add_argument("--sessions", type=Path, default=ROOT / "data/sessions/stray")
    parser.add_argument("--state", type=Path, default=STATE_DIR / "inbox.json")
    parser.add_argument("--settle-min", type=float, default=5.0)
    parser.add_argument(
        "--dry-run", action="store_true", help="List what would be processed"
    )
    args = parser.parse_args()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with (args.state.parent / "inbox.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0  # an earlier run is still working
        if not dropbox_idle():
            _log("Dropbox is still syncing; trying again next run")
            return 0
        state = _load_state(args.state)
        for recording in find_recordings(args.inbox):
            key = _fingerprint(recording)
            if state.get(str(recording)) == key:
                continue
            if time.time() - key["newest_mtime"] < args.settle_min * 60:
                _log(f"waiting for {recording} to finish syncing")
                continue
            if args.dry_run:
                print(recording)
                continue
            ok = process(recording, args.inbox / RESULTS, args.sessions)
            if not ok:
                state[str(recording)] = key  # do not retry until it changes
                _save_state(args.state, state)
    return 0


def dropbox_idle() -> bool:
    """True when the Dropbox client reports "Up to date" (or is not installed
    here, e.g. when the inbox is a plain folder)."""
    if not DROPBOX_CLI.exists():
        return True
    result = subprocess.run(
        [sys.executable, str(DROPBOX_CLI), "status"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.stdout.startswith("Up to date")


def find_recordings(inbox: Path) -> list[Path]:
    """Stray recording folders and `.zip` files under `inbox`, outside
    `results/`, oldest first."""
    found: list[Path] = []
    if not inbox.is_dir():
        return found
    for path in sorted(inbox.rglob("*")):
        if RESULTS in path.relative_to(inbox).parts[:1]:
            continue
        if any(part.startswith(".") for part in path.relative_to(inbox).parts):
            continue  # Dropbox temporary and hidden files
        if path.is_dir() and _is_recording(path):
            if not any(parent in found for parent in path.parents):
                found.append(path)
        elif path.is_file() and path.suffix.lower() == ".zip":
            found.append(path)
    return sorted(found, key=lambda p: _fingerprint(p)["newest_mtime"])


def _is_recording(folder: Path) -> bool:
    return (folder / "odometry.csv").is_file() and (folder / "rgb.mp4").is_file()


def _fingerprint(path: Path) -> dict[str, Any]:
    """Total size and newest change time of a file or folder. The change
    time (ctime) counts too: Dropbox may keep the phone's older mtime."""
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    stats = [p.stat() for p in files] or [path.stat()]
    return {
        "bytes": sum(s.st_size for s in stats),
        "newest_mtime": max(max(s.st_mtime, s.st_ctime) for s in stats),
    }


def process(recording: Path, results_root: Path, sessions: Path) -> bool:
    """Move, import, analyse and report one recording; True on success."""
    name = f"{_safe_name(recording)}-{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    session = sessions / name
    results = results_root / name
    results.mkdir(parents=True)
    log = results / "log.txt"
    _log(f"processing {recording} as {name}")
    _write_status(results, "WORKING", f"Started {_now()} from {recording.name}")
    is_zip = recording.is_file()
    try:
        source = _take_recording(recording, session / "source")
        _pipeline(source, session, log)
        for variant in VARIANTS:
            _publish(session / "analysis" / variant / "eval", results / variant)
        _write_status(results, "OK", _comparison(results))
        if is_zip:
            recording.unlink()  # last step: its contents are in the session
        _log(f"done {name}")
        return True
    except Exception as error:  # report every failure on the phone
        tail = log.read_text().splitlines()[-LOG_TAIL_LINES:] if log.exists() else []
        _write_status(
            results, "FAILED", f"{error}\n\nLast log lines:\n" + "\n".join(tail)
        )
        _log(f"failed {name}: {error}")
        if not is_zip and not recording.exists() and (session / "source").is_dir():
            # A moved folder goes back to the inbox (a zip is never moved).
            shutil.move(str(session / "source"), str(recording))
        return False


def _take_recording(recording: Path, destination: Path) -> Path:
    """Move a folder (or extract a zip) to `destination`; the recording folder."""
    destination.parent.mkdir(parents=True)
    if recording.is_dir():
        shutil.move(str(recording), str(destination))
        return destination
    extract_zip(recording, destination)
    folders = [p for p in [destination, *destination.rglob("*")] if p.is_dir()]
    matches = [p for p in folders if _is_recording(p)]
    if len(matches) != 1:
        raise ValueError(f"{recording.name} holds {len(matches)} recordings, not 1")
    return matches[0]


def extract_zip(archive: Path, destination: Path) -> None:
    """Extract an untrusted zip: refuse absolute or `..` paths, links, and
    archives that unpack to more than MAX_UNZIPPED_BYTES."""
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        if sum(m.file_size for m in members) > MAX_UNZIPPED_BYTES:
            raise ValueError(f"{archive.name} unpacks to more than the size limit")
        destination.mkdir()
        root = destination.resolve()
        for member in members:
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"{archive.name}: unsafe path {member.filename!r}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"{archive.name}: links are not accepted")
        zipped.extractall(destination)


def _pipeline(source: Path, session: Path, log: Path) -> None:
    """Import and track once, then run and score VO with every variant."""
    capture, analysis = session / "capture", session / "analysis"
    tracks = analysis / "tracks"
    _run_step(log, "import-stray", source, "--output-dir", capture)
    _run_step(
        log,
        "track-features",
        capture,
        "--output-dir",
        tracks,
        "--display-rotation",
        0,
    )
    for variant, options in VARIANTS.items():
        run = analysis / variant
        _run_step(
            log,
            "visual-odometry",
            "--tracks",
            tracks / "tracks.jsonl",
            "--calibration",
            capture / "calibration.json",
            "--output-dir",
            run / "vo",
            "--seed",
            0,
            *(option.replace("{capture}", str(capture)) for option in options),
        )
        _run_step(
            log,
            "evaluate-trajectory",
            run / "vo",
            "--groundtruth",
            capture / "groundtruth.json",
            "--output-dir",
            run / "eval",
        )


def _run_step(log: Path, *arguments: str | int | Path) -> None:
    """Run one `fusionlab` command, appending its output to the log."""
    words = [str(argument) for argument in arguments]
    with log.open("a") as output:
        output.write(f"\n$ fusionlab {' '.join(words)}\n")
        output.flush()
        result = subprocess.run(
            [sys.executable, "-m", "fusionlab", *words],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg"},
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=STEP_TIMEOUT_S,
        )
    if result.returncode != 0:
        raise RuntimeError(f"{words[0]} failed (exit code {result.returncode})")


def _publish(evaluation: Path, results: Path) -> None:
    """Copy the evaluation report, plot and summary to the results folder."""
    results.mkdir()
    for name in ("report.md", "trajectory.svg", "summary.json"):
        if (evaluation / name).exists():
            shutil.copy2(evaluation / name, results / name)


def _comparison(results: Path) -> str:
    """The variants' headline numbers, one block each, for STATUS.txt."""
    blocks = [
        f"[{variant}]\n{_short_summary(results / variant / 'summary.json')}"
        for variant in VARIANTS
    ]
    blocks.append("Reference: ARKit tracking, not ground truth.")
    return "\n\n".join(blocks)


def _short_summary(path: Path) -> str:
    """A few plain lines from one evaluation summary."""
    summary = json.loads(path.read_text())
    continuity = summary["continuity"]
    longest = continuity["longest_tracked_segment_span_s"] or 0.0
    lines = [
        f"Tracked: {summary['tracking_frame_fraction']:.0%} of "
        f"{summary['processed_frames']} frames",
        f"Tracking losses: {continuity['tracking_losses']}",
        f"Longest unbroken stretch: {longest:.1f} s",
    ]
    # Null when no stretch lasts long enough to compare motion over 1 s.
    rotation = summary["relative_pose_error"]["rotation_deg"]
    if rotation is not None:
        lines.append(f"Rotation error over 1 s (median): {rotation['median']:.2f} deg")
    return "\n".join(lines)


def _write_status(results: Path, status: str, details: str) -> None:
    (results / "STATUS.txt").write_text(f"{status}\n\n{details}\n")


def _safe_name(path: Path) -> str:
    """File-system-safe name from a recording's folder or zip name."""
    stem = path.stem if path.is_file() else path.name
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "recording"


def _load_state(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _log(message: str) -> None:
    print(f"{_now()} {message}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
