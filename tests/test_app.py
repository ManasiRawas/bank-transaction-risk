from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_and_tuning_reacts():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
    assert not at.exception and len(at.tabs) == 4
    before = [m.value for m in at.metric if m.label == "Alerts per week"][0]
    next(s for s in at.slider if s.label == "New senders").set_value(20).run()
    assert not at.exception and int([m.value for m in at.metric if m.label == "Alerts per week"][0]) < int(before)
