"""Optional Rerun 0.39 backend. All SDK imports stay behind this boundary."""

from pathlib import Path
from typing import Any

from .models import (
    FrameSpec,
    Message,
    RunSpec,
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

# A dynamic entity's value is cleared after this long without a new sample.
STALE_NS = 500_000_000
# Pose dot and arrow colours (RGB) by role.
POSE_COLORS = {
    "estimate": [255, 170, 30],
    "reference": [70, 180, 255],
    "ground_truth": [80, 230, 100],
}


class RerunSink:
    """Translate validated viewer messages into Rerun entities and timelines."""

    def __init__(
        self,
        *,
        output: Path | None = None,
        spawn: bool = False,
        layout_profile: str = "default",
    ) -> None:
        try:
            import rerun as rr
            import rerun.blueprint as rb
            import numpy as np
        except ImportError as exc:
            raise ValueError(
                'Install viewer support: pip install -e ".[viewer]"'
            ) from exc
        if layout_profile not in ("default", "odometry"):
            raise ValueError("Unknown viewer layout profile")
        self.layout_profile = layout_profile
        self.rr, self.np = rr, np
        self.stream = rr.RecordingStream("fusion-viewer")
        self.last: dict[Any, Any] = {}
        self.segments: dict[Any, Any] = {}
        self.rb = rb
        self.runs: list[str] = []
        # (run, frame) pairs with 2-D localization content, and their units.
        self.localization_frames: set[tuple[str, str]] = set()
        self.frame_units: dict[tuple[str, str], str] = {}
        self.orientation_entities: set[tuple[str, str]] = set()
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            self.stream.save(output)
        if spawn:
            self.stream.spawn(memory_limit="1GB")
        if not output and not spawn:
            raise ValueError("Select an output recording or viewer window")

    def _contents(self, group: str) -> list[str]:
        """Entity queries for `group` in every run.

        Rerun queries select a literal subtree with a trailing /**, so run IDs
        are expanded explicitly rather than with a wildcard mid-path.
        """
        return [f"/runs/{run}/{group}/**" for run in self.runs]

    def _layout(self) -> Any:
        """Build explicit entity queries and isolate unrelated spatial frames."""
        if self.layout_profile == "odometry":
            return self._odometry_layout()
        return self._default_layout()

    def _odometry_layout(self) -> Any:
        """One camera view, one active-segment path view whose contents reset
        to the active segment, and the tracking status over time."""
        rb = self.rb
        return rb.Blueprint(
            rb.Vertical(
                rb.Horizontal(
                    rb.Spatial2DView(
                        name="Camera / tracking status", contents=self._contents("rgb")
                    ),
                    rb.Spatial2DView(
                        name="Active segment XZ — arbitrary units",
                        contents=self._contents("localization"),
                    ),
                ),
                rb.TimeSeriesView(
                    name="Tracking: 0 initializing, 1 tracking, 2 lost",
                    contents=self._contents("signals"),
                ),
            ),
            rb.TimePanel(timeline="playback"),
            auto_layout=False,
            auto_views=False,
        )

    def _default_layout(self) -> Any:
        """One 2-D view per localization frame, then camera, depth and
        orientation views, then signal and timing plots."""
        rb = self.rb
        return rb.Blueprint(
            rb.Vertical(
                *self._localization_views(),
                rb.Horizontal(
                    rb.Spatial2DView(name="RGB", contents=self._contents("rgb")),
                    rb.Spatial2DView(
                        name="Depth (raw unless scale supplied)",
                        contents=self._contents("depth"),
                    ),
                    *self._orientation_views(),
                ),
                rb.Horizontal(
                    rb.TimeSeriesView(
                        name="Acceleration / gyro", contents=self._contents("signals")
                    ),
                    rb.TimeSeriesView(
                        name="Timing / GPS", contents=self._contents("diagnostics")
                    ),
                ),
            ),
            rb.TimePanel(timeline="playback"),
            auto_layout=False,
            auto_views=False,
        )

    def _localization_views(self) -> list[Any]:
        """One 2-D view per (run, spatial frame), labelled with its units."""
        return [
            self.rb.Spatial2DView(
                name=f"Localization: {run}/{frame} ({self.frame_units.get((run, frame), 'm')})",
                origin=f"/runs/{run}/localization/{frame}",
                contents="$origin/**",
            )
            for run, frame in sorted(self.localization_frames)
        ]

    def _orientation_views(self) -> list[Any]:
        """One 3-D view per orientation entity, or one shared view if none."""
        views = [
            self.rb.Spatial3DView(
                name=f"{run}: {entity}", contents=f"/runs/{run}/{entity}/**"
            )
            for run, entity in sorted(self.orientation_entities)
        ]
        return views or [
            self.rb.Spatial3DView(
                name="Phone orientation (no translation)",
                contents=self._contents("orientation"),
            )
        ]

    def register_run(self, run: RunSpec) -> None:
        """Add the run to the layout and log its label as metadata."""
        self.runs.append(run.id)
        self.stream.send_blueprint(self._layout(), make_active=True, make_default=True)
        self.stream.log(
            f"metadata/{run.id}",
            self.rr.TextDocument(
                run.label
                + "\nOrientation is a device estimate; no calibrated camera frustum or depth point cloud."
            ),
            static=True,
        )

    def register_frame(self, run: str, frame: FrameSpec) -> None:
        """Remember the frame's units and log its axes description."""
        self.frame_units[(run, frame.id)] = frame.units
        self.stream.log(
            f"metadata/{run}/{frame.id}", self.rr.TextDocument(frame.axes), static=True
        )

    def _time(self, time: SampleTime) -> None:
        """Set Rerun's playback timeline to the sample time."""
        self.stream.set_time(
            "playback", duration=self.np.timedelta64(time.ticks_ns, "ns")
        )

    def publish(self, run: str, message: Message) -> None:
        """Log one message as the matching Rerun entity.

        Steps: update the layout for a new orientation entity or spatial frame,
        clear the run when its segment changes, check the entity's clock and
        order, expire a stale value, then draw the payload.
        """
        time = message.time
        if isinstance(message, OrientationSample):
            self._add_orientation_entity((run, message.entity_id))
        self._start_segment(run, time)
        path = self._entity_path(run, message)
        key = (run, message.entity_id)
        self._expire_stale(key, path, message)
        self.last[key] = time
        self._log_payload(run, path, message)

    def _send_layout(self) -> None:
        """Make the current layout the active and default blueprint."""
        self.stream.send_blueprint(self._layout(), make_active=True, make_default=True)

    def _add_orientation_entity(self, entity: tuple[str, str]) -> None:
        """A new orientation entity gets its own 3-D view in the layout."""
        if entity not in self.orientation_entities:
            self.orientation_entities.add(entity)
            self._send_layout()

    def _start_segment(self, run: str, time: SampleTime) -> None:
        """Set the playback time; clear stale geometry when the segment changes
        (a reconnect) instead of implying continuity."""
        previous_segment = self.segments.get(run)
        self._time(time)
        if previous_segment is not None and previous_segment != time.segment_id:
            self.stream.log(f"runs/{run}", self.rr.Clear(recursive=True))
        self.segments[run] = time.segment_id

    def _entity_path(self, run: str, message: Message) -> str:
        """Entity path; each metric frame gets its own subtree (and view) so
        unrelated XY coordinates never share a misleading origin."""
        if not isinstance(message, (Map2D, Pose2D, Trajectory2D, Particles2D)):
            return f"runs/{run}/{message.entity_id}"
        frame = (run, message.frame_id)
        if frame not in self.localization_frames:
            self.localization_frames.add(frame)
            self._send_layout()
        return f"runs/{run}/localization/{message.frame_id}/{message.entity_id}"

    def _expire_stale(self, key: tuple[str, str], path: str, message: Message) -> None:
        """Check the entity's clock and order; clear it after a half-second gap.

        A common display timeline requires the producer to align clocks first.
        Without the clear, Rerun would keep showing a dynamic entity's last
        value until its next sample (maps are static and never expire).
        """
        time, previous = message.time, self.last.get(key)
        if not previous:
            return
        if time.clock_id != previous.clock_id:
            raise ValueError("Explicit clock alignment required")
        if time.ticks_ns < previous.ticks_ns:
            raise ValueError("Backend expects monotonically ordered entity timestamps")
        if isinstance(message, Map2D) or time.ticks_ns - previous.ticks_ns <= STALE_NS:
            return
        self.stream.set_time(
            "playback",
            duration=self.np.timedelta64(previous.ticks_ns + STALE_NS, "ns"),
        )
        self.stream.log(path, self.rr.Clear(recursive=True))
        self._time(time)

    def _log_payload(self, run: str, path: str, message: Message) -> None:
        """Draw the message with the Rerun archetype of its type."""
        if isinstance(message, Map2D):
            self._log_lines(path, message.walls, [180, 180, 180], minimum=1)
        elif isinstance(message, Pose2D):
            self._log_pose(path, message)
        elif isinstance(message, Trajectory2D):
            self._log_lines(path, [message.points], [255, 170, 30], minimum=2)
        elif isinstance(message, Particles2D):
            self._log_particles(path, message)
        elif isinstance(message, ScalarSample):
            self.stream.log(path, self.rr.Scalars(message.value))
        elif isinstance(message, ImageSample):
            self.stream.log(
                path,
                self.rr.EncodedImage(
                    contents=message.data, media_type=message.encoding
                ),
            )
        elif isinstance(message, DepthSample):
            self._log_depth(path, message)
        elif isinstance(message, OrientationSample):
            self._log_orientation(path, message)
        elif isinstance(message, SegmentBoundary):
            self.stream.log(f"runs/{run}", self.rr.Clear(recursive=True))
            self.stream.log("events", self.rr.TextLog(message.reason))

    def _log_lines(
        self, path: str, strips: Any, color: list[int], *, minimum: int
    ) -> None:
        """Line strips (map walls, a path), or a clear when there are too few
        (`minimum`: walls need one strip, a path two points)."""
        count = len(strips) if minimum == 1 else len(strips[0])
        if count >= minimum:
            self.stream.log(path, self.rr.LineStrips2D(strips, colors=color))
        else:
            self.stream.log(path, self.rr.Clear(recursive=True))

    def _log_pose(self, path: str, message: Pose2D) -> None:
        """A dot coloured by role, with a 0.4-unit heading arrow."""
        from math import cos, sin

        color = POSE_COLORS[message.role]
        self.stream.log(path, self.rr.Points2D([message.xy], colors=color, radii=0.08))
        heading = message.heading_rad
        self.stream.log(
            path + "/heading",
            self.rr.Arrows2D(
                origins=[message.xy],
                vectors=[[0.4 * cos(heading), 0.4 * sin(heading)]],
                colors=color,
            ),
        )

    def _log_particles(self, path: str, message: Particles2D) -> None:
        """Particles as dots and heading arrows, larger and brighter by weight."""
        from math import cos, sin

        if not message.poses:
            self.stream.log(path, self.rr.Clear(recursive=True))
            return
        np = self.np
        # Relative visual emphasis only; this does not renormalize the
        # producer's probability distribution or change its estimates.
        weights = np.asarray(message.weights)
        weights = weights / weights.max()
        colors = np.array(
            [[100, 100 + int(155 * w), 255, 80 + int(175 * w)] for w in weights],
            dtype="uint8",
        )
        xy = [p[:2] for p in message.poses]
        self.stream.log(
            path, self.rr.Points2D(xy, colors=colors, radii=0.025 + 0.04 * weights)
        )
        self.stream.log(
            path + "/headings",
            self.rr.Arrows2D(
                origins=xy,
                vectors=[[0.15 * cos(p[2]), 0.15 * sin(p[2])] for p in message.poses],
                colors=colors,
            ),
        )

    def _log_depth(self, path: str, message: DepthSample) -> None:
        """A depth image; zero, negative and non-finite pixels are hidden.

        The declared byte order and pixel type are decoded before reshaping to
        rows; the float copy allows invalid pixels to become NaN.
        """
        np = self.np
        dtype = ("<" if message.byte_order == "little" else ">") + (
            "u2" if message.encoding == "16UC1" else "f4"
        )
        image = (
            np.frombuffer(message.data, dtype=dtype)
            .astype("float32")
            .reshape(message.height, message.width)
        )
        image[~np.isfinite(image) | (image <= 0)] = np.nan
        # Rerun expects raw units per metre; the public API stores metres per unit.
        scale = message.metres_per_unit
        self.stream.log(
            path, self.rr.DepthImage(image, meter=1 / scale if scale else None)
        )

    def _log_orientation(self, path: str, message: OrientationSample) -> None:
        """A rotation and three 0.2-unit axis arrows (X red, Y green, Z blue)."""
        rr = self.rr
        self.stream.log(
            path,
            rr.Transform3D(quaternion=rr.Quaternion(xyzw=message.quaternion_xyzw)),
        )
        self.stream.log(
            path + "/axes",
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]],
                colors=[[255, 60, 60], [60, 255, 60], [60, 100, 255]],
                labels=["X", "Y", "Z"],
            ),
        )

    def flush(self) -> None:
        """Flush the recording stream."""
        self.stream.flush()

    def close(self) -> None:
        """Disconnect the recording stream."""
        self.stream.disconnect()
