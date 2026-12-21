"""Check mirrored fitting, original-only evaluation and release scoring."""

import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from catboost import CatBoostClassifier
from test_participant_pipeline import run

from training.dataset import arrays, load, select_features
from training.overcommitting_augmentation import reflect
from training.overcommitting_features import compute
from training.train_selected import CONFIG, train


def test_reflection_preserves_unsigned_and_missing_measurements():
    features = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, np.nan]])
    reflect(
        features,
        np.array([False, True]),
        [
            "candidate_ball_velocity_side",
            "candidate_ball_velocity_up",
            "candidate_subject_heading_side",
        ],
    )
    np.testing.assert_equal(features, [[1.0, 2.0, 3.0], [-4.0, 5.0, np.nan]])


@pytest.fixture(scope="module")
def overcommitting_table(engine, combined_analysis, tmp_path_factory):
    path = tmp_path_factory.mktemp("overcommitting") / "training.parquet"
    sampling = (
        Path(__file__).resolve().parents[1] / "examples/overcommitting_sampling.json"
    )
    compute([combined_analysis], engine, sampling, path)
    table = pq.read_table(path).slice(0, 12)
    assert len(table) == 12
    # Synthetic replay groups and labels exercise the release pipeline, not accuracy.
    table = table.set_column(
        table.schema.get_field_index("replay_sha256"),
        "replay_sha256",
        pa.array([f"{i:064x}" for i in range(len(table))]),
    )
    pq.write_table(
        table.append_column("label", pa.array([0, 1] * 6, type=pa.uint8())), path
    )
    return path


@pytest.mark.parametrize("version", ["0.1.0", "0.2.0", "0.3.0"])
def test_overcommitting_recipe(
    version, overcommitting_table, engine, combined_analysis, tmp_path
):
    kind = "overcommitting"
    config = CONFIG.with_name(f"{kind}_{version}.json")
    settings = json.loads(config.read_text())
    output = tmp_path / "release"
    test = [2, 7]
    held = tmp_path / "held.json"
    held.write_text(json.dumps([f"{i:064x}" for i in test]))
    fitting = [i for i in range(12) if i not in test]
    order = fitting + [i + 12 for i in fitting]

    def fit(path=None):
        return train(
            overcommitting_table,
            held,
            output,
            source_revision="test",
            config=config,
            fit_order=path,
        )

    path = None
    if version == "0.3.0":
        with pytest.raises(ValueError, match="requires the original"):
            fit()
        path = tmp_path / "order.json"
        for bad in [order[:-1] + [order[0]], order[:-1] + [14]]:
            path.write_text(json.dumps(bad))
            with pytest.raises(ValueError, match="exactly once"):
                fit(path)
        order.reverse()
        path.write_text(json.dumps(order))
    report = fit(path)
    assert json.loads((output / "fit_order.json").read_text()) == order
    assert json.loads((output / "splits.json").read_text()) == {
        "train": fitting,
        "test": test,
    }
    assert report["dataset"]["rows"] == 12
    assert report["dataset"]["train_rows"] == 10
    assert report["dataset"]["test_rows"] == 2
    assert report["augmentation"]["fit_rows"] == 20
    assert report["onnx_validation"]["features"] == 90
    for part, size in [("train", 10), ("test", 2)]:
        assert np.sum(report["partition_metrics"][part]["confusion_matrix"]) == size
    table, contract = load(overcommitting_table)
    contract = select_features(
        contract, settings["feature_names"], settings["input_schema"]
    )
    values, labels, groups = arrays(table, contract)
    if version == "0.1.0":
        native = CatBoostClassifier().load_model(output / "catboost.cbm")
    else:
        native = joblib.load(output / "svm_rbf.joblib")
        source = np.array(order) % len(labels)
        original = np.array(order) < len(labels)
        folds = native.cv.split(
            values[source], labels[source], groups[source], original=original
        )
        for (train_idx, cal_idx), details in zip(
            folds, report["class_weighting"]["folds"], strict=True
        ):
            assert original[cal_idx].all()
            assert not set(source[train_idx]) & set(source[cal_idx])
            counts = np.bincount(labels[source[train_idx]])
            assert details["training_class_counts"] == counts.tolist()
            np.testing.assert_allclose(
                counts * details["training_class_weights"], len(train_idx) / 2
            )
    expected = native.predict_proba(values)[:, 1]
    saved = np.load(output / "predictions.npz")
    np.testing.assert_array_equal(saved["labels"], labels)
    np.testing.assert_allclose(saved["probabilities"], expected)
    result = run(
        engine,
        "score",
        output,
        kind,
        version,
        document=json.loads(combined_analysis.read_text()),
    )
    np.testing.assert_allclose(
        [row["score"] for row in result["predictions"][: len(values)]],
        expected,
        atol=1e-6,
    )
