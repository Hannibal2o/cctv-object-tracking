# Third-Party License Inventory

This application (`cctv_segmentation.py` and `trackers.py`) is built for commercial CPU-only deployment using only permissive, non-copyleft dependencies. No GPL or AGPL libraries are used by the tracking application.

| Component | Version | License | Purpose |
| --- | --- | --- | --- |
| `opencv-contrib-python` | 4.10.0.84 | Apache License 2.0 | Video I/O, GUI display, mouse events, `TrackerCSRT`, `TrackerKCF` |
| `numpy` | 1.26.4 | BSD 3-Clause License | Array math and bounding-box validation |
| Python Standard Library | 3.10 | PSF License | Threading, CLI parsing, CSV export, timing |

## Notes
- OpenCV's CSRT and KCF implementations in `opencv-contrib-python` are distributed under the **Apache License 2.0**.
- Legacy files (`cctv_segmentation_qtinysam_backup.py`, `TinySAM/`, and `weights/`) are retained in the workspace as requested and are not imported or executed by the OpenCV tracking application.
