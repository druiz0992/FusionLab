"""Portable viewer log v1: JSONL declarations and content-addressed assets."""

import json
from hashlib import sha256
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from .models import (
    Message,
    RunSpec,
    FrameSpec,
    SampleTime,
    ScalarSample,
    OrientationSample,
    ImageSample,
    DepthSample,
    SegmentBoundary,
    Map2D,
    Pose2D,
    Trajectory2D,
    Particles2D,
)


class LogSink:
    """Write typed events to JSONL and deduplicate binary assets by SHA-256."""

    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=False)
        self.path = path
        # Sequence numbers preserve declaration/message order and detect missing rows.
        self.sequence = 0
        self.file = (path / "events.jsonl").open("x", encoding="utf-8")
        (path / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "status": "writing"})
        )

    def write(self, type_name: str, run: str, payload: dict[str, Any]) -> None:
        """Append one numbered record; NaN and infinity are refused."""
        self.file.write(
            json.dumps(
                {
                    "schema_version": 1,
                    "sequence": self.sequence,
                    "type": type_name,
                    "run_id": run,
                    "payload": payload,
                },
                allow_nan=False,
            )
            + "\n"
        )
        self.sequence += 1

    def register_run(self, run: RunSpec) -> None:
        """Record a run declaration."""
        self.write("RunSpec", run.id, asdict(run))

    def register_frame(self, run: str, frame: FrameSpec) -> None:
        """Record a frame declaration."""
        self.write("FrameSpec", run, asdict(frame))

    def publish(self, run: str, message: Message) -> None:
        """Record a message; image and depth bytes go to a shared asset file."""
        data = asdict(message)
        if isinstance(message, (ImageSample, DepthSample)):
            raw = data.pop("data")
            # Keep large payloads out of JSON and reuse identical asset bytes.
            digest = sha256(raw).hexdigest()
            relative = f"assets/{digest}.bin"
            target = self.path / relative
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                target.write_bytes(raw)
            data["asset"] = {"path": relative, "sha256": digest, "size": len(raw)}
        self.write(type(message).__name__, run, data)

    def flush(self) -> None:
        """Flush the events file."""
        self.file.flush()

    def close(self) -> None:
        """Close the events file and mark the manifest complete."""
        self.file.close()
        (self.path / "manifest.json").write_text(
            json.dumps(
                {"schema_version": 1, "status": "complete", "records": self.sequence}
            )
        )


MESSAGE_CLASSES = {
    c.__name__: c
    for c in (
        ScalarSample,
        OrientationSample,
        ImageSample,
        DepthSample,
        SegmentBoundary,
        Map2D,
        Pose2D,
        Trajectory2D,
        Particles2D,
    )
}


def read_log(path: Path) -> Iterator[tuple[str, RunSpec | FrameSpec | Message]]:
    """Yield typed records in sequence, verifying asset containment and hashes.

    Raises ValueError for an unknown schema, a missing or reordered record, an
    unsupported message type, or an asset outside the log or not matching its
    recorded size and SHA-256.
    """
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported viewer log schema")
    with (path / "events.jsonl").open() as file:
        for index, line in enumerate(file):
            record = json.loads(line)
            if record.get("schema_version") != 1 or record.get("sequence") != index:
                raise ValueError("Invalid log version/sequence")
            name, run, data = record["type"], record["run_id"], record["payload"]
            if name == "RunSpec":
                yield run, RunSpec(**data)
            elif name == "FrameSpec":
                yield run, FrameSpec(**data)
            else:
                yield run, _message(path, name, data)


def _message(path: Path, name: str, data: dict[str, Any]) -> Message:
    """Rebuild one message from its JSON payload, reading its asset if any."""
    if name not in MESSAGE_CLASSES:
        raise ValueError("Unsupported viewer log message")
    if "asset" in data:
        data["data"] = _read_asset(path, data.pop("asset"))
    # JSON loses dataclass and tuple types. Rebuild the public message shapes
    # before yielding records to the client for validation and playback.
    data["time"] = SampleTime(**data["time"])
    if name == "OrientationSample":
        data["quaternion_xyzw"] = tuple(data["quaternion_xyzw"])
    if name == "Map2D":
        data["walls"] = tuple(tuple(tuple(p) for p in wall) for wall in data["walls"])
    if name == "Pose2D":
        data["xy"] = tuple(data["xy"])
    if name == "Trajectory2D":
        data["points"] = tuple(tuple(p) for p in data["points"])
    if name == "Particles2D":
        data["poses"] = tuple(tuple(p) for p in data["poses"])
        data["weights"] = tuple(data["weights"])
    message: Message = MESSAGE_CLASSES[name](**data)
    return message


def _read_asset(path: Path, asset: dict[str, Any]) -> bytes:
    """An asset's bytes, checked to lie inside the log and to match its
    recorded size and SHA-256."""
    target = (path / asset["path"]).resolve()
    if not target.is_relative_to(path.resolve()):
        raise ValueError("Asset escapes recording")
    raw = target.read_bytes()
    if len(raw) != asset["size"] or sha256(raw).hexdigest() != asset["sha256"]:
        raise ValueError("Asset integrity failure")
    return raw
