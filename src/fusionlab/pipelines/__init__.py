"""Pipelines: whole runs over saved data, from inputs to output files.

Each pipeline reads its inputs (a recording, tracks, a calibration), runs an
algorithm from `fusionlab.vision`, writes results and reports, and can feed the
viewer. Algorithms never import from here, the reports or the viewer, so they
stay reusable on their own (`docs/1_project_overview.md`).
"""
