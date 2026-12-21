"""Exercise the selected stacking model from native intervals through CLI scoring."""

import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from test_participant_pipeline import run

from training import paired_teammate_dataset, paired_teammate_features
from training.dataset import arrays, load, select_features
from training.train_selected import CONFIG, train


def test_stacking_recipe(engine, combined_analysis, tmp_path):
    kind = "stacked_too_close"
    config = CONFIG.with_name(f"{kind}_0.1.0.json")
    settings = json.loads(config.read_text())
    sampling = (
        Path(__file__).resolve().parents[1] / "examples/overcommitting_sampling.json"
    )
    document = json.loads(combined_analysis.read_text())
    batch = run(engine, "teammate-features", kind, sampling, document=document)
    rows = batch["rows"][:24]
    assert len(rows) == 24
    request = tmp_path / "intervals.json"
    request.write_text(
        json.dumps(
            {
                "replay_sha256": batch["replay_sha256"],
                "intervals": [row["samples"] for row in rows],
            }
        )
    )
    features = tmp_path / "features.parquet"
    paired_teammate_features.compute(
        [combined_analysis],
        engine,
        sampling,
        features,
        kind=kind,
        intervals={combined_analysis.stem: request},
    )
    # Synthetic recording IDs keep both judgments of each pair together.
    checksums = [f"{i // 2:064x}" for i in range(len(rows))]
    table = pq.read_table(features)
    table = table.set_column(
        table.schema.get_field_index("replay_sha256"),
        "replay_sha256",
        pa.array(checksums),
    )
    pq.write_table(table, features)
    reviews = tmp_path / "reviews.json"
    annotations = []
    for index, row in enumerate(rows):
        interval = row["samples"]
        annotations.append(
            {
                **interval,
                "kind": kind,
                "engine_revision": "test",
                "label": index % 2,
                "replay_sha256": checksums[index],
                "evidence": {
                    **interval,
                    "player": interval["player_id"],
                    "teammate": interval["teammate_id"],
                },
            }
        )
    reviews.write_text(json.dumps({"schema_version": 1, "annotations": annotations}))
    training = tmp_path / "training.parquet"
    paired_teammate_dataset.prepare(
        features,
        reviews,
        training,
        kind=kind,
        split_groups={key: key for key in checksums},
    )
    held = tmp_path / "held.json"
    held.write_text(json.dumps([checksums[-1]]))
    output = tmp_path / "release"
    report = train(training, held, output, source_revision="test", config=config)
    assert report["onnx_validation"]["features"] == 165
    assert len(report["class_weighting"]["folds"]) == 3
    table, contract = load(training)
    contract = select_features(
        contract, settings["feature_names"], settings["input_schema"]
    )
    values, _, _ = arrays(table, contract)
    native = joblib.load(output / "svm_rbf.joblib")
    result = run(engine, "score", output, kind, "0.1.0", document=document)
    assert result["model_feature_names"] == settings["feature_names"]
    np.testing.assert_allclose(
        [item["score"] for item in result["predictions"][: len(rows)]],
        native.predict_proba(values)[:, 1],
        atol=1e-6,
    )
