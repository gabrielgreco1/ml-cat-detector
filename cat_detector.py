#!/usr/bin/env python3
"""Local cat detection using Ultralytics YOLO26.

Detects cats (COCO class 15) in images, videos, or a live webcam feed,
draws bounding boxes with confidence scores, and saves annotated output.
"""

import argparse
import sys
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

CAT_CLASS_ID = 15  # COCO class index for "cat"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"
CONFIG_DEFAULTS = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "output"}


def load_config(path: Path) -> dict:
    """Load config.yaml, falling back to built-in defaults for missing keys."""
    config = dict(CONFIG_DEFAULTS)
    if path.is_file():
        loaded = yaml.safe_load(path.read_text()) or {}
        config.update({k: v for k, v in loaded.items() if v is not None})
    return config


def classify_source(source: str) -> str:
    """Return one of: 'webcam', 'image', 'video'."""
    if source.isdigit():
        return "webcam"
    ext = Path(source).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(
        f"Unsupported source '{source}'. Provide an image {sorted(IMAGE_EXTS)}, "
        f"a video {sorted(VIDEO_EXTS)}, or a webcam index (e.g. 0)."
    )


def annotate(frame, result):
    """Draw cat boxes + confidence onto a frame. Returns (frame, cat_count)."""
    count = 0
    for box in result.boxes:
        if int(box.cls) != CAT_CLASS_ID:
            continue
        count += 1
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        conf = float(box.conf)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"cat {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(
            frame, label, (x1, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2,
        )
    return frame, count


def render_result(result, frame=None):
    """Render a YOLO result, with a fallback for lightweight test doubles."""
    if hasattr(result, "plot"):
        return result.plot()
    base = frame if frame is not None else getattr(result, "orig_img", None)
    if base is None:
        raise AttributeError("result has no plot() method and no frame to annotate")
    annotated, _ = annotate(base.copy(), result)
    return annotated


def run_image(model, source, conf, out_dir, show):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(source).stem}_cats.jpg"
    result = detect(source, output_path=out_path, conf=conf, model=model)
    print(f"Detected {result['cats_detected']} cat(s) in {source}")
    print(f"Saved annotated image to {result['output_path']}")

    if show:
        frame = cv2.imread(result["output_path"])
        cv2.imshow("Cat Detector", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(model, source, conf, out_dir, show, is_webcam):
    capture_index = int(source) if is_webcam else source
    cap = cv2.VideoCapture(capture_index)
    if not cap.isOpened():
        sys.exit(f"Error: could not open source '{source}'")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if not is_webcam:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(source).stem}_cats.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    total_frames = 0
    frames_with_cats = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            total_frames += 1
            result = model.predict(
                frame, conf=conf, classes=[CAT_CLASS_ID], verbose=False
            )[0]
            count = sum(1 for b in result.boxes if int(b.cls) == CAT_CLASS_ID)
            if count:
                frames_with_cats += 1
            annotated = render_result(result, frame)

            if writer is not None:
                writer.write(annotated)
            if show or is_webcam:
                cv2.imshow("Cat Detector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Processed {total_frames} frame(s); cats present in {frames_with_cats}.")
    if writer is not None:
        print(f"Saved annotated video to {out_path}")


def detect(input_path, output_path, conf=0.5, model=None):
    """Programmatic entry point for the batch pipeline.

    Runs cat detection on a single image or video file, writes the annotated
    result to ``output_path``, and returns a summary dict:
        {"cats_detected": int, "confidences": [float, ...], "output_path": str}

    ``model`` may be a preloaded YOLO instance (to amortize load cost across a
    batch) or None, in which case the config default model is loaded.
    """
    kind = classify_source(str(input_path))
    if kind == "webcam":
        raise ValueError("detect() handles files only; webcam is CLI-only via main().")

    if model is None:
        model = YOLO(load_config(DEFAULT_CONFIG_PATH)["model"])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if kind == "image":
        result = model.predict(
            str(input_path), conf=conf, classes=[CAT_CLASS_ID], verbose=False
        )[0]
        count = sum(1 for b in result.boxes if int(b.cls) == CAT_CLASS_ID)
        confidences = [float(b.conf) for b in result.boxes if int(b.cls) == CAT_CLASS_ID]
        frame = render_result(result)
        cv2.imwrite(str(out_path), frame)
        return {
            "cats_detected": count,
            "confidences": confidences,
            "output_path": str(out_path),
        }

    # video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source '{input_path}'")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    total_count = 0
    confidences = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(
                frame, conf=conf, classes=[CAT_CLASS_ID], verbose=False
            )[0]
            count = sum(1 for b in result.boxes if int(b.cls) == CAT_CLASS_ID)
            confidences.extend(float(b.conf) for b in result.boxes if int(b.cls) == CAT_CLASS_ID)
            total_count += count
            writer.write(render_result(result, frame))
    finally:
        cap.release()
        writer.release()

    return {
        "cats_detected": total_count,
        "confidences": confidences,
        "output_path": str(out_path),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Detect cats in images, videos, or a webcam feed using YOLO26."
    )
    parser.add_argument(
        "source",
        help="Path to an image/video file, or a webcam index (e.g. 0).",
    )
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Confidence threshold 0.0-1.0 (overrides config.yaml).",
    )
    parser.add_argument(
        "--model", default=None,
        help="YOLO weights file (overrides config.yaml). Auto-downloaded.",
    )
    parser.add_argument(
        "--out-dir", default=None, type=Path,
        help="Directory for annotated output files (overrides config.yaml).",
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG_PATH, type=Path,
        help="Path to config.yaml (default: alongside this script).",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display results in a window (always on for webcam).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)

    model_name = args.model if args.model is not None else config["model"]
    conf = args.conf if args.conf is not None else float(config["conf"])
    out_dir = args.out_dir if args.out_dir is not None else Path(config["out_dir"])

    if not 0.0 <= conf <= 1.0:
        sys.exit("Error: conf must be between 0.0 and 1.0")

    kind = classify_source(args.source)
    model = YOLO(model_name)

    if kind == "image":
        run_image(model, args.source, conf, out_dir, args.show)
    else:
        run_stream(
            model, args.source, conf, out_dir,
            args.show, is_webcam=(kind == "webcam"),
        )


if __name__ == "__main__":
    main()
