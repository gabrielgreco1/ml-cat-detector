"""Test suite for the YOLO26 cat detector.

The detection module (cat_detector.py) currently lives in the sibling
yolo-cat-detector/ directory and has NOT been integrated into cat-detector/.
These tests import it from its real location so they exercise the actual
shipped code rather than a copy. Unit tests mock ultralytics.YOLO and cv2 I/O
so they run fast, with no weights download, GPU, or display.

Run:
    pytest /Users/gabrielgreco/Projects/cat-detector/tests/test_cat_detector.py -v
"""
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

# --- Locate and import the real detection module ----------------------------
# Prefer an integrated copy in this project; fall back to the llm-engineer's
# original location. Whichever is found, we test the actual code on disk.
_THIS_PROJECT = Path("/Users/gabrielgreco/Projects/cat-detector")
_LLM_PROJECT = Path("/Users/gabrielgreco/Projects/yolo-cat-detector")

if (_THIS_PROJECT / "cat_detector.py").exists():
    DETECTOR_DIR = _THIS_PROJECT
elif (_LLM_PROJECT / "cat_detector.py").exists():
    DETECTOR_DIR = _LLM_PROJECT
else:  # pragma: no cover - environment guard
    pytest.skip(
        "cat_detector.py not found in cat-detector/ or yolo-cat-detector/",
        allow_module_level=True,
    )

sys.path.insert(0, str(DETECTOR_DIR))

# ultralytics is heavy and may be uninstalled; stub it for unit tests so the
# module imports without pulling in torch or downloading weights.
_ULTRALYTICS_REAL = True
try:
    import ultralytics  # noqa: F401
except Exception:
    _ULTRALYTICS_REAL = False
    sys.modules["ultralytics"] = mock.MagicMock()

import cat_detector as cd  # noqa: E402


# --- Test doubles ------------------------------------------------------------
class StubBox:
    """Mimics an ultralytics Box: .cls, .conf scalars and .xyxy 2D array."""

    def __init__(self, cls_id, conf, xyxy):
        self.cls = cls_id
        self.conf = conf
        self.xyxy = [list(xyxy)]


class StubResult:
    def __init__(self, boxes, orig_img=None):
        self.boxes = boxes
        self.orig_img = orig_img


def blank_frame(h=64, w=64):
    return np.zeros((h, w, 3), dtype=np.uint8)


# ============================================================================
# classify_source
# ============================================================================
class TestClassifySource:
    @pytest.mark.parametrize("src", ["0", "1", "3", "10"])
    def test_digit_is_webcam(self, src):
        assert cd.classify_source(src) == "webcam"

    @pytest.mark.parametrize(
        "src",
        ["cat.jpg", "cat.JPG", "a.jpeg", "b.png", "c.bmp", "d.webp", "e.tif", "f.tiff"],
    )
    def test_image_extensions_case_insensitive(self, src):
        assert cd.classify_source(src) == "image"

    @pytest.mark.parametrize(
        "src",
        ["clip.mp4", "clip.MOV", "x.avi", "y.mkv", "z.webm", "w.m4v"],
    )
    def test_video_extensions_case_insensitive(self, src):
        assert cd.classify_source(src) == "video"

    @pytest.mark.parametrize("src", ["notes.txt", "data.csv", "archive.zip"])
    def test_unsupported_extension_raises(self, src):
        with pytest.raises(ValueError):
            cd.classify_source(src)

    def test_bare_name_no_extension_raises(self):
        with pytest.raises(ValueError):
            cd.classify_source("just_a_name")


# ============================================================================
# annotate  (class filter + confidence label format)
# ============================================================================
class TestAnnotate:
    def test_only_cat_class_15_is_counted(self):
        boxes = [
            StubBox(15, 0.91, (1, 1, 20, 20)),   # cat -> kept
            StubBox(16, 0.99, (5, 5, 25, 25)),   # dog -> dropped
        ]
        result = StubResult(boxes)
        _, count = cd.annotate(blank_frame(), result)
        assert count == 1

    def test_multiple_cats_counted(self):
        boxes = [StubBox(15, 0.6, (0, 0, 5, 5)), StubBox(15, 0.7, (6, 6, 10, 10))]
        _, count = cd.annotate(blank_frame(), StubResult(boxes))
        assert count == 2

    def test_no_cats_counts_zero(self):
        boxes = [StubBox(16, 0.95, (1, 1, 10, 10)), StubBox(0, 0.8, (2, 2, 9, 9))]
        _, count = cd.annotate(blank_frame(), StubResult(boxes))
        assert count == 0

    def test_empty_boxes_counts_zero(self):
        _, count = cd.annotate(blank_frame(), StubResult([]))
        assert count == 0

    def test_confidence_label_format(self):
        """Label must read 'cat 0.XX' — guards against the inverted/garbled
        label class of bugs by asserting the exact rendered text."""
        captured = {}

        def fake_puttext(img, text, *a, **k):
            captured["text"] = text
            return img

        box = StubBox(15, 0.873, (1, 1, 30, 30))
        with mock.patch.object(cd.cv2, "putText", side_effect=fake_puttext), \
             mock.patch.object(cd.cv2, "rectangle"), \
             mock.patch.object(cd.cv2, "getTextSize", return_value=((10, 10), 1)):
            cd.annotate(blank_frame(), StubResult([box]))
        assert captured["text"] == "cat 0.87"


# ============================================================================
# parse_args
# ============================================================================
class TestParseArgs:
    def test_defaults(self):
        """CLI flags default to None; real defaults are resolved from config.yaml
        in main() via load_config(). Asserting None here pins that contract."""
        args = cd.parse_args(["cat.jpg"])
        assert args.source == "cat.jpg"
        assert args.conf is None
        assert args.model is None
        assert args.out_dir is None
        assert args.show is False

    def test_overrides(self):
        args = cd.parse_args(
            ["clip.mp4", "--conf", "0.3", "--model", "yolo26s.pt",
             "--out-dir", "/tmp/o", "--show"]
        )
        assert args.conf == 0.3
        assert args.model == "yolo26s.pt"
        assert Path(args.out_dir) == Path("/tmp/o")
        assert args.show is True

    def test_config_flag_defaults_to_script_adjacent_path(self):
        args = cd.parse_args(["cat.jpg"])
        assert Path(args.config) == cd.DEFAULT_CONFIG_PATH

    def test_missing_source_errors(self):
        with pytest.raises(SystemExit):
            cd.parse_args([])

    def test_cli_uses_positional_source_and_out_dir_not_input_output(self):
        """Regression guard for a smoke_test.sh bug: the CLI is
        `<source> --out-dir <dir>`, NOT `--input/--output`. Pin it so the
        documented invocation can't silently drift."""
        args = cd.parse_args(["pet.jpg", "--out-dir", "/tmp/o"])
        assert args.source == "pet.jpg"
        assert Path(args.out_dir) == Path("/tmp/o")
        with pytest.raises(SystemExit):
            cd.parse_args(["pet.jpg", "--input", "x", "--output", "y"])


# ============================================================================
# load_config  (flat schema + default fallback)
# ============================================================================
class TestLoadConfig:
    def test_missing_file_uses_builtin_defaults(self, tmp_path):
        cfg = cd.load_config(tmp_path / "absent.yaml")
        assert cfg["model"] == "yolo26n.pt"
        assert cfg["conf"] == 0.5
        assert cfg["out_dir"] == "output"

    def test_builtin_default_model_is_yolo26n(self):
        """Default weights name must be yolo26n.pt (YOLO26 nano, verified real:
        Ultralytics, ultralytics>=8.4.x)."""
        assert cd.CONFIG_DEFAULTS["model"] == "yolo26n.pt"

    def test_flat_config_overrides_defaults(self, tmp_path):
        p = tmp_path / "config.yaml"
        p.write_text("model: yolo26s.pt\nconf: 0.7\nout_dir: results\n")
        cfg = cd.load_config(p)
        assert cfg["model"] == "yolo26s.pt"
        assert cfg["conf"] == 0.7
        assert cfg["out_dir"] == "results"

    def test_partial_config_falls_back_per_key(self, tmp_path):
        """Only `model` set -> conf/out_dir fall back to defaults."""
        p = tmp_path / "config.yaml"
        p.write_text("model: custom.pt\n")
        cfg = cd.load_config(p)
        assert cfg["model"] == "custom.pt"
        assert cfg["conf"] == 0.5
        assert cfg["out_dir"] == "output"

    def test_none_values_ignored_fall_back_to_default(self, tmp_path):
        """A null in YAML must not override the default (model stays yolo26n.pt)."""
        p = tmp_path / "config.yaml"
        p.write_text("model: null\nconf: 0.9\n")
        cfg = cd.load_config(p)
        assert cfg["model"] == "yolo26n.pt"  # null ignored
        assert cfg["conf"] == 0.9

    def test_empty_file_uses_defaults(self, tmp_path):
        p = tmp_path / "config.yaml"
        p.write_text("")
        cfg = cd.load_config(p)
        assert cfg == cd.CONFIG_DEFAULTS

    def test_malformed_yaml_raises_not_silent(self, tmp_path):
        """Malformed YAML must surface a clear error rather than silently
        running with the wrong (default) model."""
        import yaml
        p = tmp_path / "config.yaml"
        p.write_text(": : bad\n  unbalanced: [1, 2")
        with pytest.raises(yaml.YAMLError):
            cd.load_config(p)

    def test_shipped_flat_config_is_loadable(self):
        """The config.yaml beside cat_detector.py must use the flat schema
        (model/conf/out_dir) that load_config expects."""
        cfg = cd.load_config(cd.DEFAULT_CONFIG_PATH)
        assert isinstance(cfg["model"], str)
        assert 0.0 <= float(cfg["conf"]) <= 1.0


# ============================================================================
# main  (conf validation + dispatch) — YOLO mocked, no weights
# ============================================================================
class TestMain:
    _DEFAULTS = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "output"}

    @pytest.mark.parametrize("bad", ["1.5", "-0.1", "2", "-3"])
    def test_conf_out_of_range_exits(self, bad):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)):
            with pytest.raises(SystemExit):
                cd.main(["cat.jpg", "--conf", bad])

    @pytest.mark.parametrize("good", ["0.0", "1.0", "0.5"])
    def test_conf_boundaries_accepted(self, good):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)), \
             mock.patch.object(cd, "run_image") as ri:
            cd.main(["cat.jpg", "--conf", good])
            ri.assert_called_once()

    def test_image_source_dispatches_to_run_image(self):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)), \
             mock.patch.object(cd, "run_image") as ri, \
             mock.patch.object(cd, "run_stream") as rs:
            cd.main(["cat.jpg"])
            ri.assert_called_once()
            rs.assert_not_called()

    def test_video_source_dispatches_to_run_stream(self):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)), \
             mock.patch.object(cd, "run_image") as ri, \
             mock.patch.object(cd, "run_stream") as rs:
            cd.main(["clip.mp4"])
            rs.assert_called_once()
            ri.assert_not_called()
            assert rs.call_args.kwargs.get("is_webcam") is False

    def test_webcam_source_dispatches_with_is_webcam_true(self):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)), \
             mock.patch.object(cd, "run_stream") as rs:
            cd.main(["0"])
            rs.assert_called_once()
            assert rs.call_args.kwargs.get("is_webcam") is True

    def test_conf_flag_overrides_config(self):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)), \
             mock.patch.object(cd, "run_image") as ri:
            cd.main(["cat.jpg", "--conf", "0.9"])
            assert ri.call_args.args[2] == 0.9  # (model, source, conf, ...)

    def test_conf_from_config_when_no_flag(self):
        """Precedence: no --conf -> use config.yaml value (0.5 here)."""
        cfg = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "output"}
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=cfg), \
             mock.patch.object(cd, "run_image") as ri:
            cd.main(["cat.jpg"])
            assert ri.call_args.args[2] == 0.5

    def test_model_flag_overrides_config(self):
        """--model takes precedence over config.yaml's model."""
        cfg = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "output"}
        with mock.patch.object(cd, "YOLO") as yolo, \
             mock.patch.object(cd, "load_config", return_value=cfg), \
             mock.patch.object(cd, "run_image"):
            cd.main(["cat.jpg", "--model", "yolo26x.pt"])
            yolo.assert_called_once_with("yolo26x.pt")

    def test_model_from_config_when_no_flag(self):
        cfg = {"model": "yolo26m.pt", "conf": 0.5, "out_dir": "output"}
        with mock.patch.object(cd, "YOLO") as yolo, \
             mock.patch.object(cd, "load_config", return_value=cfg), \
             mock.patch.object(cd, "run_image"):
            cd.main(["cat.jpg"])
            yolo.assert_called_once_with("yolo26m.pt")

    def test_out_dir_flag_overrides_config(self):
        cfg = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "output"}
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=cfg), \
             mock.patch.object(cd, "run_image") as ri:
            cd.main(["cat.jpg", "--out-dir", "/tmp/custom"])
            assert Path(ri.call_args.args[3]) == Path("/tmp/custom")

    def test_out_dir_from_config_when_no_flag(self):
        cfg = {"model": "yolo26n.pt", "conf": 0.5, "out_dir": "from_config"}
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=cfg), \
             mock.patch.object(cd, "run_image") as ri:
            cd.main(["cat.jpg"])
            assert Path(ri.call_args.args[3]) == Path("from_config")

    def test_unsupported_source_raises(self):
        with mock.patch.object(cd, "YOLO"), \
             mock.patch.object(cd, "load_config", return_value=dict(self._DEFAULTS)):
            with pytest.raises(ValueError):
                cd.main(["notes.txt"])


# ============================================================================
# run_image  (file handling + output naming) — model & cv2 mocked
# ============================================================================
class FakeYOLO:
    """Stand-in for ultralytics.YOLO so detect()'s isinstance(model, YOLO)
    check passes with a real (non-Mock) type."""

    def __init__(self, boxes):
        self._boxes = boxes
        self.predict_kwargs = None

    def predict(self, source, **kwargs):
        self.predict_kwargs = kwargs
        return [StubResult(self._boxes, orig_img=blank_frame())]


class TestDetect:
    """detect() is the integration surface batch_process.py depends on:
    detect(input, output, conf, model) -> {cats_detected, confidences, output_path}.
    A preloaded YOLO instance is passed through; cv2 I/O is mocked."""

    def test_returns_contract_dict(self, tmp_path):
        out = tmp_path / "r.jpg"
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True), \
             mock.patch.object(cd.cv2, "rectangle"), \
             mock.patch.object(cd.cv2, "putText"), \
             mock.patch.object(cd.cv2, "getTextSize", return_value=((10, 10), 1)):
            model = FakeYOLO([StubBox(15, 0.8, (1, 1, 10, 10))])
            result = cd.detect("mypet.jpg", output_path=out, conf=0.5, model=model)
        assert set(result) >= {"cats_detected", "confidences", "output_path"}
        assert result["cats_detected"] == 1
        assert result["confidences"] == [pytest.approx(0.8)]
        assert result["output_path"] == str(out)

    def test_predict_called_with_cat_class_filter(self, tmp_path):
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True):
            model = FakeYOLO([])
            cd.detect("p.jpg", output_path=tmp_path / "o.jpg", conf=0.5, model=model)
        assert model.predict_kwargs.get("classes") == [cd.CAT_CLASS_ID]
        assert cd.CAT_CLASS_ID == 15

    def test_no_cat_image_returns_zero_not_crash(self, tmp_path):
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True):
            model = FakeYOLO([StubBox(16, 0.9, (1, 1, 10, 10))])  # dog only
            result = cd.detect("p.jpg", output_path=tmp_path / "o.jpg",
                               conf=0.5, model=model)
        assert result["cats_detected"] == 0
        assert result["confidences"] == []

    def test_out_dir_auto_created(self, tmp_path):
        target = tmp_path / "newly" / "made" / "o.jpg"
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True):
            model = FakeYOLO([])
            cd.detect("p.jpg", output_path=target, conf=0.5, model=model)
        assert target.parent.exists()


class FakeCapture:
    """Minimal cv2.VideoCapture stand-in yielding a fixed number of frames."""

    def __init__(self, n_frames=2, opened=True, props=None):
        self._frames = n_frames
        self._opened = opened
        self._props = props or {}

    def isOpened(self):
        return self._opened

    def get(self, prop):
        return self._props.get(prop, 0)

    def read(self):
        if self._frames > 0:
            self._frames -= 1
            return True, blank_frame()
        return False, None

    def release(self):
        pass


class TestDetectVideo:
    """Covers the video branch of detect() (mocked VideoCapture/VideoWriter)."""

    def test_video_aggregates_counts_across_frames(self, tmp_path):
        model = FakeYOLO([StubBox(15, 0.7, (1, 1, 9, 9))])  # one cat per frame
        cap = FakeCapture(n_frames=3, props={cd.cv2.CAP_PROP_FPS: 24})
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "VideoCapture", return_value=cap), \
             mock.patch.object(cd.cv2, "VideoWriter"), \
             mock.patch.object(cd.cv2, "VideoWriter_fourcc", return_value=0), \
             mock.patch.object(cd.cv2, "rectangle"), \
             mock.patch.object(cd.cv2, "putText"), \
             mock.patch.object(cd.cv2, "getTextSize", return_value=((10, 10), 1)):
            result = cd.detect("clip.mp4", output_path=tmp_path / "o.mp4",
                               conf=0.5, model=model)
        assert result["cats_detected"] == 3  # one cat * 3 frames
        assert len(result["confidences"]) == 3
        assert result["output_path"] == str(tmp_path / "o.mp4")

    def test_video_unopenable_raises_runtime_error(self, tmp_path):
        model = FakeYOLO([])
        cap = FakeCapture(opened=False)
        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "VideoCapture", return_value=cap):
            with pytest.raises(RuntimeError):
                cd.detect("clip.mp4", output_path=tmp_path / "o.mp4",
                          conf=0.5, model=model)

    def test_detect_webcam_source_rejected(self, tmp_path):
        with mock.patch.object(cd, "YOLO", FakeYOLO):
            with pytest.raises(ValueError):
                cd.detect("0", output_path=tmp_path / "o.mp4", conf=0.5,
                          model=FakeYOLO([]))

    def test_detect_loads_default_model_when_none(self, tmp_path):
        """model=None path: detect() loads config default via YOLO()."""
        loaded = {}

        class RecordingYOLO(FakeYOLO):
            def __init__(self, name):
                super().__init__([])
                loaded["name"] = name

        with mock.patch.object(cd, "YOLO", RecordingYOLO), \
             mock.patch.object(cd, "load_config", return_value={"model": "yolo26n.pt"}), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True):
            cd.detect("p.jpg", output_path=tmp_path / "o.jpg", conf=0.5, model=None)
        assert loaded["name"] == "yolo26n.pt"


class TestRunStreamLoop:
    """Covers run_stream's frame loop and writer handling (mocked cv2)."""

    def test_video_writes_output_and_reports_frames(self, tmp_path):
        model = FakeYOLO([StubBox(15, 0.8, (1, 1, 9, 9))])
        cap = FakeCapture(n_frames=2, props={cd.cv2.CAP_PROP_FPS: 30,
                                             cd.cv2.CAP_PROP_FRAME_WIDTH: 64,
                                             cd.cv2.CAP_PROP_FRAME_HEIGHT: 64})
        writer = mock.MagicMock()
        with mock.patch.object(cd.cv2, "VideoCapture", return_value=cap), \
             mock.patch.object(cd.cv2, "VideoWriter", return_value=writer), \
             mock.patch.object(cd.cv2, "VideoWriter_fourcc", return_value=0), \
             mock.patch.object(cd.cv2, "rectangle"), \
             mock.patch.object(cd.cv2, "putText"), \
             mock.patch.object(cd.cv2, "getTextSize", return_value=((10, 10), 1)), \
             mock.patch.object(cd.cv2, "destroyAllWindows"):
            cd.run_stream(model, "clip.mp4", 0.5, tmp_path, show=False,
                          is_webcam=False)
        assert writer.write.call_count == 2  # one per frame
        writer.release.assert_called_once()

    def test_webcam_does_not_create_writer(self, tmp_path):
        model = FakeYOLO([])
        cap = FakeCapture(n_frames=1, props={cd.cv2.CAP_PROP_FPS: 30})
        with mock.patch.object(cd.cv2, "VideoCapture", return_value=cap), \
             mock.patch.object(cd.cv2, "VideoWriter") as vw, \
             mock.patch.object(cd.cv2, "imshow"), \
             mock.patch.object(cd.cv2, "waitKey", return_value=ord("q")), \
             mock.patch.object(cd.cv2, "destroyAllWindows"):
            cd.run_stream(model, "0", 0.5, tmp_path, show=False, is_webcam=True)
        vw.assert_not_called()  # webcam streams are not written to disk


class TestRunImage:
    def test_run_image_show_branch(self, tmp_path):
        with mock.patch.object(cd, "detect",
                               return_value={"cats_detected": 1, "confidences": [0.9],
                                             "output_path": str(tmp_path / "x.jpg")}), \
             mock.patch.object(cd.cv2, "imread", return_value=blank_frame()), \
             mock.patch.object(cd.cv2, "imshow"), \
             mock.patch.object(cd.cv2, "waitKey", return_value=0), \
             mock.patch.object(cd.cv2, "destroyAllWindows"):
            cd.run_image(mock.MagicMock(), "p.jpg", 0.5, tmp_path, show=True)

    def test_run_image_delegates_to_detect_and_names_output(self, tmp_path):
        captured = {}

        def fake_detect(source, output_path=None, conf=0.5, model=None):
            captured["output_path"] = output_path
            return {"cats_detected": 0, "confidences": [], "output_path": str(output_path)}

        with mock.patch.object(cd, "detect", side_effect=fake_detect):
            cd.run_image(mock.MagicMock(), "mypet.jpg", 0.5, tmp_path, show=False)
        assert Path(captured["output_path"]) == tmp_path / "mypet_cats.jpg"

    def test_run_image_creates_out_dir(self, tmp_path):
        target = tmp_path / "newly" / "made"
        with mock.patch.object(cd, "detect",
                               return_value={"cats_detected": 0, "confidences": [],
                                             "output_path": "x"}):
            cd.run_image(mock.MagicMock(), "p.jpg", 0.5, target, show=False)
        assert target.exists()


# ============================================================================
# run_stream  (corrupt/unopenable source handled cleanly)
# ============================================================================
class TestRunStream:
    def test_unopenable_source_exits_cleanly(self, tmp_path):
        cap = mock.MagicMock()
        cap.isOpened.return_value = False
        with mock.patch.object(cd.cv2, "VideoCapture", return_value=cap):
            with pytest.raises(SystemExit):
                cd.run_stream(mock.MagicMock(), "broken.mp4", 0.5,
                              tmp_path, show=False, is_webcam=False)

    def test_nonexistent_video_path_exits_cleanly(self, tmp_path):
        cap = mock.MagicMock()
        cap.isOpened.return_value = False
        with mock.patch.object(cd.cv2, "VideoCapture", return_value=cap):
            with pytest.raises(SystemExit):
                cd.run_stream(mock.MagicMock(), str(tmp_path / "nope.mp4"),
                              0.5, tmp_path, show=False, is_webcam=False)


# ============================================================================
# Integration test — real ultralytics + weights. Skipped if unavailable.
# ============================================================================
@pytest.mark.skipif(
    not _ULTRALYTICS_REAL,
    reason="ultralytics not installed; integration test requires real YOLO weights",
)
class TestIntegration:
    def test_run_image_on_synthetic_image_returns_valid_bbox_format(self, tmp_path):
        """Run the real model on a dummy numpy image and verify the output
        file is produced and detections (if any) have a valid bbox format."""
        from ultralytics import YOLO

        img_path = tmp_path / "synthetic.jpg"
        cv2 = cd.cv2
        cv2.imwrite(str(img_path), (np.random.rand(640, 640, 3) * 255).astype(np.uint8))

        model = YOLO("yolo26n.pt")
        result = model.predict(
            str(img_path), conf=0.25, classes=[cd.CAT_CLASS_ID], verbose=False
        )[0]
        # Bounding boxes, if present, must be 4-number xyxy with x1<x2, y1<y2.
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            assert x2 >= x1 and y2 >= y1
            assert int(box.cls) == cd.CAT_CLASS_ID

        out_dir = tmp_path / "out"
        cd.run_image(model, str(img_path), 0.25, out_dir, show=False)
        assert (out_dir / "synthetic_cats.jpg").exists()


# ============================================================================
# REGRESSION TESTS — known bugs. These must never be removed.
# ============================================================================
class TestRegressions:
    def test_regression_cat_class_id_is_15_not_inverted(self):
        """COCO 'cat' is class 15. Guards against an inverted/wrong class
        constant silently filtering for the wrong animal."""
        assert cd.CAT_CLASS_ID == 15

    def test_regression_dog_class_16_not_misreported_as_cat(self):
        """A dog (class 16) must never be counted as a cat. Regression guard
        against class-filter inversion in annotate()."""
        boxes = [StubBox(16, 0.99, (0, 0, 10, 10))]
        _, count = cd.annotate(blank_frame(), StubResult(boxes))
        assert count == 0

    def test_regression_confidence_label_not_inverted(self):
        """Confidence label must show the true score (e.g. high conf -> high
        number), not 1-conf. Guards against an inverted-confidence bug."""
        captured = {}
        box = StubBox(15, 0.95, (1, 1, 30, 30))
        with mock.patch.object(cd.cv2, "putText",
                               side_effect=lambda img, text, *a, **k: captured.__setitem__("t", text) or img), \
             mock.patch.object(cd.cv2, "rectangle"), \
             mock.patch.object(cd.cv2, "getTextSize", return_value=((10, 10), 1)):
            cd.annotate(blank_frame(), StubResult([box]))
        assert captured["t"] == "cat 0.95"  # NOT "cat 0.05"

    def test_regression_shipped_config_schema_matches_loader(self):
        """INTEGRATION BUG GUARD: cat-detector/config.yaml (data-engineer's,
        nested: model.name / paths.outputs / model.confidence_threshold) does
        NOT match the flat schema load_config() expects (model / conf / out_dir).
        Loading it would silently fall back to defaults. xfail until the two
        config schemas are reconciled.
        """
        import yaml
        shipped = Path("/Users/gabrielgreco/Projects/cat-detector/config.yaml")
        if not shipped.is_file():
            pytest.skip("cat-detector/config.yaml not present")
        raw = yaml.safe_load(shipped.read_text()) or {}
        # Flat schema requires top-level string `model` and a numeric `conf`.
        is_flat = (
            isinstance(raw.get("model"), str)
            and "conf" in raw
            and "out_dir" in raw
        )
        if not is_flat:
            pytest.xfail(
                "cat-detector/config.yaml uses a nested schema "
                f"({sorted(raw)}) incompatible with load_config()'s flat keys "
                "{model:str, conf, out_dir}. load_config() would silently fall "
                "back to defaults. Assigned to data-engineer/llm-engineer."
            )
        cfg = cd.load_config(shipped)
        assert isinstance(cfg["model"], str)
        assert 0.0 <= float(cfg["conf"]) <= 1.0

    def test_regression_batch_process_detect_contract_exists(self):
        """INTEGRATION BUG GUARD: batch_process.py does
        `from cat_detector import detect` and calls
        detect(input, output, conf=...) expecting a dict with keys
        'cats_detected'/'confidences'/'output_path'. This pins that contract so
        a future refactor of cat_detector.py can't silently break the pipeline.
        """
        assert hasattr(cd, "detect"), (
            "cat_detector.detect() missing — batch_process.py import would fail"
        )
        import inspect
        params = list(inspect.signature(cd.detect).parameters)
        assert params[0] == "input_path"
        assert "output_path" in params and "conf" in params

        with mock.patch.object(cd, "YOLO", FakeYOLO), \
             mock.patch.object(cd.cv2, "imwrite", return_value=True):
            result = cd.detect("p.jpg", output_path="o.jpg", conf=0.5,
                               model=FakeYOLO([StubBox(15, 0.9, (0, 0, 5, 5))]))
        assert {"cats_detected", "confidences", "output_path"} <= set(result)
