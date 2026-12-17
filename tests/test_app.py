from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def test_app_renders_metrics_and_reacts_to_fee():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["threshold (from validation)", "test cost at threshold",
                      "test cost at 0.5", "test cost flagging nothing"]
    nothing_before, default_before = at.metric[3].value, at.metric[2].value
    at.sidebar.slider[0].set_value(50.0).run()
    assert not at.exception
    assert at.metric[3].value == nothing_before  # flagging nothing has no review fee so it stays put
    assert at.metric[2].value != default_before  # the 0.5 cut-off has alerts, so a dearer fee costs more
