#!/usr/bin/env python3
"""Batch-process every image/video in inputs/ and write annotated results to outputs/.

Run once over everything currently present:
    python batch_process.py

Watch inputs/ and process new files as they appear:
    python batch_process.py --watch

The heavy lifting (model load + annotation) lives in cat_detector.detect().
This module only handles file discovery, dispatch, output naming, and the
run summary — keeping the data pipeline decoupled from the detection logic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from cat_detector import DEFAULT_CONFIG_PATH, detect, load_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi"}
SUPPORTED_EXTS = IMAGE_EXTS | VIDEO_EXTS

PROJECT_DIR = Path(__file__).resolve().parent

# Reuse cat_detector's flat-schema loader so model/conf defaults stay in sync.
CONFIG = load_config(DEFAULT_CONFIG_PATH)
INPUTS_DIR = PROJECT_DIR / str(CONFIG.get("inputs_dir", "inputs")).rstrip("/")
OUTPUTS_DIR = PROJECT_DIR / str(CONFIG.get("outputs_dir", "outputs")).rstrip("/")


def config_conf_default() -> float:
    return float(CONFIG.get("conf", 0.5))


def log(step: str, **fields) -> None:
    """Emit one structured JSON log line per pipeline step."""
    record = {"ts": datetime.now().isoformat(timespec="seconds"), "step": step}
    record.update(fields)
    print(json.dumps(record), flush=True)


def output_path_for(input_file: Path) -> Path:
    """Timestamp-prefixed destination in outputs/, preserving the original extension."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return OUTPUTS_DIR / f"{stamp}_{input_file.stem}{input_file.suffix}"


@dataclass
class RunSummary:
    files_processed: int = 0
    files_failed: int = 0
    total_cats: int = 0
    confidences: list[float] = field(default_factory=list)

    def record(self, result: dict) -> None:
        self.files_processed += 1
        self.total_cats += int(result.get("cats_detected", 0))
        self.confidences.extend(float(c) for c in result.get("confidences", []))

    @property
    def avg_confidence(self) -> float:
        return sum(self.confidences) / len(self.confidences) if self.confidences else 0.0

    def emit(self) -> None:
        log(
            "summary",
            files_processed=self.files_processed,
            files_failed=self.files_failed,
            cats_detected=self.total_cats,
            avg_confidence=round(self.avg_confidence, 4),
        )
        print(
            f"\nProcessed {self.files_processed} file(s) "
            f"({self.files_failed} failed) | "
            f"cats detected: {self.total_cats} | "
            f"avg confidence: {self.avg_confidence:.3f}"
        )


def process_file(input_file: Path, conf: float, summary: RunSummary, model) -> None:
    out_path = output_path_for(input_file)
    log("process_start", file=str(input_file), output=str(out_path))
    try:
        result = detect(str(input_file), str(out_path), conf=conf, model=model)
    except Exception as exc:  # one bad file must not abort the batch
        summary.files_failed += 1
        log("process_error", file=str(input_file), error=str(exc))
        return
    summary.record(result)
    log(
        "process_done",
        file=str(input_file),
        cats_detected=result.get("cats_detected", 0),
        output=result.get("output_path", str(out_path)),
    )


def load_model():
    """Load the YOLO model once so a whole batch reuses the same weights."""
    from ultralytics import YOLO
    model_name = CONFIG.get("model", "yolo26n.pt")
    log("model_load", model=model_name)
    return YOLO(model_name)


def discover(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def run_once(conf: float) -> RunSummary:
    summary = RunSummary()
    files = discover(INPUTS_DIR)
    log("batch_start", input_dir=str(INPUTS_DIR), file_count=len(files))
    if not files:
        log("batch_empty", detail="no supported files in inputs/")
        summary.emit()
        return summary
    model = load_model()
    for f in files:
        process_file(f, conf, summary, model)
    summary.emit()
    return summary


def run_watch(conf: float, interval: float) -> None:
    """Poll inputs/ and process files not yet seen. Ctrl-C to stop."""
    seen: set[Path] = set()
    log("watch_start", input_dir=str(INPUTS_DIR), interval_s=interval)
    model = load_model()
    try:
        while True:
            for f in discover(INPUTS_DIR):
                if f in seen:
                    continue
                seen.add(f)
                summary = RunSummary()
                process_file(f, conf, summary, model)
                summary.emit()
            time.sleep(interval)
    except KeyboardInterrupt:
        log("watch_stop", files_seen=len(seen))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch cat detection over inputs/.")
    parser.add_argument(
        "--watch", action="store_true",
        help="watch inputs/ and process new files as they arrive",
    )
    parser.add_argument(
        "--conf", type=float, default=config_conf_default(),
        help="confidence threshold for detections (default from config.yaml)",
    )
    parser.add_argument(
        "--interval", type=float, default=2.0,
        help="poll interval in seconds when --watch is set (default: 2.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.watch:
        run_watch(args.conf, args.interval)
    else:
        run_once(args.conf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
