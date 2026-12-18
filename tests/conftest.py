import pytest

from fraud_triage import data


@pytest.fixture(scope="session")
def extract():
    return data.load_extract()


@pytest.fixture(scope="session")
def full():
    if not data.RAW_PATH.exists():  # ci and fresh clones may not have the 70 mb file
        pytest.skip("full dataset not downloaded")
    return data.load_full(fetch=False)


def _cost(thr, alerts, caught, total):
    return {"threshold": thr, "alerts": alerts, "caught_frauds": caught, "total": total}


def tiny_benchmark() -> dict:
    """hand made benchmark dict, two models and one fee, numbers picked so the rounding is easy to check by eye"""
    nothing = _cost(None, 0, 0, 1234.5)
    costs = [{"fee": 2.0, "val_threshold": 0.12345, "test_at_val_threshold": _cost(0.12345, 10, 3, 400.0),
              "test_at_default_05": _cost(0.5, 4, 2, 600.25), "test_flag_nothing": nothing,
              "test_hindsight_best": _cost(0.9, 3, 3, 6.0)}]
    study = [{"fee": 2.0, "resamples": 1000, "val_threshold_q": [0.01234, 0.5, None], "val_alerts_q": [0, 40, 400],
              "test_cost_q": [10.0, 20.5, 1234.5], "single": {"threshold": 0.5, "val_alerts": 40, "test": _cost(0.5, 4, 2, 600.25)},
              "smoothed": {"threshold": 0.98765, "val_alerts": 7, "test": _cost(0.98765, 2, 2, 8.004)},
              "test_cost_at_default_05": 600.25}]
    row = lambda name, ap: {  # noqa: E731
        "model": name,
        "test_metrics": {"average_precision": ap, "no_skill": 0.00125, "recall_at_p90": 0.75, "precision_at_r80": 0.5},
        "test_intervals_95": {"average_precision": [0.61, 0.8888], "recall_at_p90": [0.5, 1.0]},
        "costs": costs,
        "threshold_study": study,
        "timing_seconds": {"fit": 1.5, "score_test": 0.0123, "bootstrap": 9.96, "threshold_study": 4.04},
    }
    return {
        "seed": 0, "bootstrap_resamples": 1000, "machine": "Linux x86_64, python 3.11.0",
        "split": [{"part": "train", "rows": 12000}, {"part": "val", "rows": 4000},
                  {"part": "test", "rows": 4000, "frauds": 4}],
        "models": [row("logistic", 0.70004), row("xgboost", 0.81236)],
    }


@pytest.fixture
def tiny():
    return tiny_benchmark()  # fresh copy per test so a test can change it
