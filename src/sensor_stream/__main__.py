"""`python -m sensor_stream`, the same as the `sensor-stream` command."""

# Support `python -m sensor_stream` through the same CLI entry point.
from .cli import main

main()
