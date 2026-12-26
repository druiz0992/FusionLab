"""Commands that read recordings: IMU replay, and EuRoC and Stray Scanner import."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fusionlab.cli._common import Commands


def register(commands: Commands) -> None:
    """Add this module's subcommands to `commands`."""
    replay = commands.add_parser("replay", help="Replay IMU samples as JSON lines")
    replay.add_argument("capture", type=Path)
    replay.add_argument(
        "--speed",
        type=float,
        default=0,
        help="0: immediate; 1: recorded receive timing; 2: twice as fast",
    )
    replay.add_argument(
        "--acceleration-unit",
        choices=("g", "m/s2"),
        help="Explicitly interpret acceleration and emit processed SI samples alongside raw data; gyro assumed rad/s",
    )
    replay.set_defaults(handler=run_replay)

    euroc = commands.add_parser(
        "import-euroc", help="Import EuRoC cam0 and ground truth"
    )
    euroc.add_argument("source", type=Path)
    euroc.add_argument("--output-dir", type=Path, required=True)
    euroc.set_defaults(handler=run_import_euroc)

    stray = commands.add_parser(
        "import-stray",
        help="Import a Stray Scanner iPhone recording (video, ARKit poses)",
    )
    stray.add_argument("source", type=Path, help="Recording folder with rgb.mp4")
    stray.add_argument("--output-dir", type=Path, required=True)
    stray.add_argument(
        "--pose-axes",
        choices=("arkit", "opencv"),
        default="opencv",
        help="Camera axes of the recorded poses (opencv: x right, y down, "
        "z forward, as Stray writes them; arkit: x right, y up, z back)",
    )
    stray.add_argument(
        "--lens",
        type=Path,
        metavar="FILE",
        help="Measured lens distortion of this phone (JSON); default: none",
    )
    stray.set_defaults(handler=run_import_stray)


def run_replay(args: argparse.Namespace) -> None:
    """Print a capture's IMU samples at the recorded pace (times `--speed`)."""
    asyncio.run(_print_replay(args.capture, args.speed, args.acceleration_unit))


async def _print_replay(
    path: Path, speed: float, acceleration_unit: Literal["g", "m/s2"] | None = None
) -> None:
    """Print raw IMU samples, or processed SI samples when a unit is given."""
    from fusionlab.inertial.measurements import MeasurementConvention, convert_imu
    from fusionlab.recordings.replay import replay

    convention = MeasurementConvention(acceleration_unit) if acceleration_unit else None
    async for sample in replay(path, speed=speed):
        if convention:
            processed = asdict(convert_imu(sample, convention))
            print(json.dumps({"type": "ProcessedImuSample", **processed}), flush=True)
        else:
            print(json.dumps({"type": "ImuSample", **asdict(sample)}), flush=True)


def run_import_euroc(args: argparse.Namespace) -> None:
    """Convert a EuRoC sequence into a FusionLab capture and print its metadata."""
    from fusionlab.recordings.euroc import import_sequence

    print(json.dumps(import_sequence(args.source, args.output_dir), indent=2))


def run_import_stray(args: argparse.Namespace) -> None:
    """Convert a Stray Scanner recording into a FusionLab capture and print
    its metadata."""
    from fusionlab.recordings.stray import import_recording

    metadata = import_recording(
        args.source, args.output_dir, pose_axes=args.pose_axes, lens=args.lens
    )
    print(json.dumps(metadata, indent=2))
