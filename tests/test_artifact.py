import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest

from fraud_triage import artifact, data, models, pipeline


def _two_rows():
    df = pd.DataFrame({c: [0.0, 0.0] for c in data.FEATURES})
    df["Time"] = [0.0, 1.0]
    df["Amount"] = [2.5, 9.99]
    df["Class"] = np.array([0, 1], dtype=np.int8)  # same dtypes data.tidy gives
    return df


def test_checksum_by_hand_on_two_rows():
    h = hashlib.sha256(b"rows=2\n")
    for col in data.FEATURES:
        a = {"Time": (0.0, 1.0), "Amount": (2.5, 9.99)}.get(col, (0.0, 0.0))
        h.update(f"{col}:<f8\n".encode())  # little endian float64 on every machine this runs on
        h.update(struct.pack("<2d", *a))  # the 16 raw bytes of the two values
    h.update(b"Class:|i1\n" + bytes([0, 1]))  # int8 labels are one byte each
    assert artifact.data_checksum(_two_rows()) == h.hexdigest()


def test_checksum_sees_one_cent_a_swap_and_a_dtype():
    base = _two_rows()
    same = artifact.data_checksum(base)
    assert artifact.data_checksum(base.copy()) == same  # a copy hashes the same
    cent = base.copy()
    cent.loc[1, "Amount"] = 10.00  # 9.99 -> 10.00
    assert artifact.data_checksum(cent) != same
    swapped = base.iloc[::-1].reset_index(drop=True)  # same values, other order changes the time split
    assert artifact.data_checksum(swapped) != same
    wide = base.astype({"Class": np.int64})  # label stored as int64 instead of int8
    assert artifact.data_checksum(wide) != same


def test_checksum_ignores_extra_columns(extract):
    with_score = extract.assign(score=0.5)  # only the columns the models and split read are hashed
    assert artifact.data_checksum(with_score) == artifact.data_checksum(extract)


@pytest.fixture(scope="module")
def built(extract):
    return artifact.build(extract, "extract")


def test_saved_artifact_round_trips_to_identical_scores(built, extract, tmp_path):
    folder = artifact.save(built, tmp_path / "app_extract")
    back = artifact.load(folder)
    assert back.key == built.key
    assert back.key["format"] == artifact.FORMAT and back.key["xgboost_fit"] == "refit"  # extract never uses the committed fit
    pd.testing.assert_frame_equal(back.val, built.val, check_exact=True)
    pd.testing.assert_frame_equal(back.test, built.test, check_exact=True)
    assert list(back.test_scores) == ["logistic", "random_forest", "xgboost"]
    for name, s in built.test_scores.items():
        assert np.array_equal(back.test_scores[name], s)  # bit for bit, not approx
    assert np.array_equal(back.test_scores["xgboost"], back.test["score"].to_numpy())
    assert np.array_equal(models.score(back.xgb, back.test), built.test["score"].to_numpy())  # reloaded trees rescore the same
    assert np.array_equal(models.score(back.xgb, back.val), built.val["score"].to_numpy())


def test_build_matches_a_plain_training_run(built, extract):
    _, _, val, test = pipeline.score_parts(extract)  # what the page did before the artifact
    assert np.array_equal(built.test["score"].to_numpy(), test["score"].to_numpy())
    assert np.array_equal(built.val["score"].to_numpy(), val["score"].to_numpy())


def test_build_reuses_fitted_models(built, extract):
    results, fitted, scored = pipeline.run(extract, fees=(5.0,))
    again = artifact.build(extract, "extract", fitted=fitted)  # the pipeline path, no second fit
    for name in models.BUILDERS:
        assert np.array_equal(again.test_scores[name], scored[f"score_{name}"].to_numpy())
        assert np.array_equal(again.test_scores[name], built.test_scores[name])


class _Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self, real):
        def wrapped(*a, **k):
            self.calls += 1
            return real(*a, **k)
        return wrapped


def test_load_or_build_loads_when_the_checksum_matches(built, extract, tmp_path, monkeypatch):
    folder = artifact.save(built, tmp_path / "app_extract")
    count = _Counter()
    monkeypatch.setattr(artifact, "build", count(artifact.build))
    parts, status = artifact.load_or_build(extract, "extract", folder)
    assert status == "loaded app_extract" and count.calls == 0  # nothing trained
    assert np.array_equal(parts.test["score"].to_numpy(), built.test["score"].to_numpy())


def test_mismatched_checksum_triggers_retraining(built, extract, tmp_path, monkeypatch):
    folder = artifact.save(built, tmp_path / "app_extract")
    count = _Counter()
    monkeypatch.setattr(artifact, "build", count(artifact.build))
    changed = extract.copy()
    changed.loc[0, "Amount"] += 0.01  # one cent on the first transaction
    parts, status = artifact.load_or_build(changed, "extract", folder)
    assert status == "trained (data_sha256 differs)" and count.calls == 1
    assert parts.key["data_sha256"] == artifact.data_checksum(changed)  # the new parts carry the new checksum
    assert json.loads((folder / artifact.META).read_text())["data_sha256"] == built.key["data_sha256"]  # page does not overwrite the saved file


def test_edited_meta_and_missing_folder_retrain(built, extract, tmp_path):
    _, status = artifact.load_or_build(extract, "extract", tmp_path / "nothing_here")
    assert status == "trained (no saved artifact)"
    folder = artifact.save(built, tmp_path / "app_extract")
    meta = json.loads((folder / artifact.META).read_text())
    meta["data_sha256"] = "0" * 64  # saved from some other data file
    (folder / artifact.META).write_text(json.dumps(meta))
    _, status = artifact.load_or_build(extract, "extract", folder)
    assert status == "trained (data_sha256 differs)"
    meta["data_sha256"], meta["format"] = built.key["data_sha256"], artifact.FORMAT - 1  # right data, older layout
    (folder / artifact.META).write_text(json.dumps(meta))
    _, status = artifact.load_or_build(extract, "extract", folder)
    assert status == "trained (format differs)"


def test_save_writes_meta_last(built, tmp_path, monkeypatch):
    folder = artifact.save(built, tmp_path / "app_extract")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        artifact.save(built, folder)  # second save dies half way
    assert not (folder / artifact.META).exists()  # so the half new folder reads as missing, not as a match


def test_stale_reason_names_the_first_difference():
    want = {"format": 1, "data_sha256": "a", "source": "full", "seed": 0, "models": ["x"], "xgboost_fit": "f"}
    assert artifact.stale_reason(dict(want), want) is None
    assert artifact.stale_reason({**want, "seed": 3}, want) == "seed differs"
    assert artifact.stale_reason({**want, "xgboost_fit": "g"}, want) == "xgboost_fit differs"  # a new committed fit
    assert artifact.stale_reason({**want, "models": ["x", "y"]}, want) == "models differs"


@pytest.mark.full_data
def test_full_artifact_is_the_committed_fit_and_round_trips(full, tmp_path):
    key = artifact.expected_key(full, "full")
    assert key["xgboost_fit"] == hashlib.sha256(pipeline.XGB_FULL.read_bytes()).hexdigest()
    built = artifact.build(full, "full")  # still fits logistic and the forest, the slow part the page now skips
    _, _, val, test = pipeline.saved_parts(full)
    assert np.array_equal(built.test["score"].to_numpy(), test["score"].to_numpy())  # xgboost is the committed fit, not a refit
    assert np.array_equal(built.val["score"].to_numpy(), val["score"].to_numpy())
    back = artifact.load(artifact.save(built, tmp_path / "app_full"))
    assert back.test.index.equals(built.test.index)  # row ids of the full file survive parquet
    for name, s in built.test_scores.items():
        assert np.array_equal(back.test_scores[name], s)
    _, status = artifact.load_or_build(full, "full", tmp_path / "app_full")
    assert status == "loaded app_full"
