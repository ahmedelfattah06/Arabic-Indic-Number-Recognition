from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "app.py"
DEMO = ROOT / "reports" / "figures" / "demo_numbers" / "demo_1_76.png"


def test_app_starts_with_checkpoints(monkeypatch) -> None:
    monkeypatch.setenv("RAQM_MODEL_DIR", str(ROOT / "saved_models"))
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 1
    assert not app.error


def test_app_starts_without_checkpoints_and_keeps_uploader(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("RAQM_MODEL_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 1
    assert any("checkpoint" in item.value.lower() or "تحقق" in item.value for item in app.error)
    assert app.warning


def test_app_does_not_infer_without_weights(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("RAQM_MODEL_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert DEMO.is_file(), "demo fixture is required"
    app.get("file_uploader")[0].upload(DEMO.name, DEMO.read_bytes(), "image/png").run()
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert '<section class="result-card"' not in markdown
    assert app.info


def test_app_recognizes_uploaded_demo(monkeypatch) -> None:
    monkeypatch.setenv("RAQM_MODEL_DIR", str(ROOT / "saved_models"))
    assert DEMO.is_file(), "demo fixture is required"
    app = AppTest.from_file(str(APP), default_timeout=240).run()
    app.get("file_uploader")[0].upload(DEMO.name, DEMO.read_bytes(), "image/png").run()
    assert not app.exception
    assert not app.error
    markdown = "\n".join(item.value for item in app.markdown)
    assert "٧٦" in markdown
    assert "result-card" in markdown
    assert len(app.tabs) == 4
