# YOLO Cat Detector

Local cat detection for images, videos, and live webcam using **Ultralytics YOLO26**
(the latest YOLO model, released January 2026). Filters detections to cats only
(COCO class 15) and saves annotated output.

## Why YOLO26

YOLO26 is an end-to-end, **NMS-free** detector with the new MuSGD optimizer. It runs
up to ~43% faster on CPU than prior versions and has improved small-object accuracy —
ideal for running cat detection locally without a GPU.

## Requirements

- **Python 3.11 or 3.12.** ultralytics and PyTorch do not yet publish wheels for
  Python 3.14+, so the virtualenv must be built with 3.11 or 3.12. `install.sh`
  selects a compatible interpreter automatically and refuses to proceed if only
  3.14+ is available. On macOS: `brew install python@3.12`.

## Setup

One-step setup (selects a compatible Python, creates `inputs/`, `outputs/`,
`models/`, a virtualenv, installs deps, and pre-caches the model weights):

```bash
./install.sh
```

`install.sh` prefers `python3.12`, then `python3.11`. To pin a specific
interpreter: `PYTHON=/path/to/python3.12 ./install.sh`.

Or set up manually (use a 3.11/3.12 interpreter explicitly):

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The model weights (`yolo26n.pt`) download automatically on first run.

## Batch processing

Drop any number of photos/videos into `inputs/` and process them all at once.
Annotated results are written to `outputs/` with a timestamp prefix, and a
summary (files processed, cats detected, average confidence) is printed.

```bash
# Process everything currently in inputs/
python batch_process.py

# Keep watching inputs/ and process new files as they are added
python batch_process.py --watch

# Override the confidence threshold for the batch
python batch_process.py --conf 0.35
```

Supported inputs: images (`.jpg`, `.png`, `.webp`) and videos (`.mp4`, `.mov`,
`.avi`). The model is loaded once per run and reused across all files. Batch
directories and defaults are configurable in `config.yaml`
(`inputs_dir`, `outputs_dir`, `model`, `conf`).

## Single-file usage

```bash
# Image -> saves output/<name>_cats.jpg
python cat_detector.py photo.jpg

# Video -> saves output/<name>_cats.mp4
python cat_detector.py clip.mp4

# Live webcam (press q to quit)
python cat_detector.py 0

# Custom confidence threshold (default 0.5)
python cat_detector.py photo.jpg --conf 0.35

# Show a preview window for image/video too
python cat_detector.py clip.mp4 --show

# Use a larger model variant for higher accuracy
python cat_detector.py photo.jpg --model yolo26s.pt
```

## Configuration

Defaults live in `config.yaml` so you can change the model without editing code:

```yaml
model: yolo26n.pt   # swap to yolo26s/m/l/x.pt, or fall back to yolo11n.pt
conf: 0.5
out_dir: output
```

CLI flags (`--model`, `--conf`, `--out-dir`) override the config file when given.
Point at a different config with `--config path/to/config.yaml`.

## CLI options

| Argument     | Default            | Description                                       |
|--------------|--------------------|---------------------------------------------------|
| `source`     | (required)         | Image/video path, or webcam index (e.g. `0`).     |
| `--conf`     | from `config.yaml` | Confidence threshold (0.0–1.0).                   |
| `--model`    | from `config.yaml` | YOLO weights (`n`/`s`/`m`/`l`/`x` variants).      |
| `--out-dir`  | from `config.yaml` | Directory for annotated output files.             |
| `--config`   | `./config.yaml`    | Path to the config file.                          |
| `--show`     | off                | Display a preview window (always on for webcam).  |

## Notes

- Only cats (COCO class 15) are detected; all other classes are filtered out.
- Output directory is created automatically.
- Webcam mode does not write a file; press `q` to stop.
