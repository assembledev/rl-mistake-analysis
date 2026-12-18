import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training import context_features, paired_teammate_dataset
from training.export import model_entry
from training.paired_teammate_features import compute


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    kind = "double_committing"
    sampling = tmp_path / "sampling.json"
    sampling.write_text('{"method":"native_interval_boundaries"}')
    rows = []
    annotations = []
    for index, (checksum, teammate) in enumerate(
        (("a" * 64, "B"), ("a" * 64, "C"), ("b" * 64, "B"))
    ):
        interval = {
            "start_frame": 10,
            "frame": 15,
            "end_frame": 20,
            "start_time": 1.0,
            "raw_time": 1.5,
            "end_time": 2.0,
            "player_id": {"Epic": "A"},
            "teammate_id": {"Epic": teammate},
        }
        source_ids = ["activity:1:0", f"activity:{index + 2}:0"]
        rows.append(
            (
                checksum,
                {
                    **interval,
                    "samples": interval,
                    "source_event_ids": source_ids,
                    "features": {"value": None if index == 0 else index},
                },
            )
        )
        annotations.append(
            {
                "kind": kind,
                "replay_sha256": checksum,
                **{
                    name: interval[name]
                    for name in (
                        "start_frame",
                        "frame",
                        "end_frame",
                        "raw_time",
                        "player_id",
                        "teammate_id",
                    )
                },
                "evidence": {
                    "start_frame": interval["start_frame"],
                    "end_frame": interval["end_frame"],
                    "start_time": interval["start_time"],
                    "end_time": interval["end_time"],
                    "player": interval["player_id"],
                    "teammate": interval["teammate_id"],
                    "reviewer": "reviewer",
                },
                "engine_revision": "review-source",
                "label": index % 2,
                **({"source_event_ids": source_ids} if index else {}),
            }
        )
    analyses, requests, batches = [], {}, {}
    for alias, checksum in (("recording-one", "a" * 64), ("recording-two", "b" * 64)):
        analysis = tmp_path / f"{alias}.json"
        analysis.write_text(alias)
        analyses.append(analysis)
        request = tmp_path / f"{alias}-intervals.json"
        requests[alias] = request
        batch_rows = [row for replay, row in rows if replay == checksum]
        request.write_text(
            json.dumps(
                {
                    "replay_sha256": checksum,
                    "intervals": [row["samples"] for row in batch_rows],
                }
            )
        )
        batches[alias] = {
            "input_schema": "double_committing.context.v1",
            "sampling": {"method": "native_interval_boundaries"},
            "replay_sha256": checksum,
            "engine_revision": "feature-source",
            "feature_definitions": [
                {"name": "value", "data_type": "f32", "nullable": True}
            ],
            "rows": batch_rows,
        }

    def run(arguments, **options):
        alias = options["stdin"].read().decode()
        assert arguments == [
            "engine",
            "teammate-features",
            kind,
            str(sampling),
            "--intervals",
            str(requests[alias]),
        ]
        return SimpleNamespace(returncode=0, stdout=json.dumps(batches[alias]).encode())

    monkeypatch.setattr(context_features.subprocess, "run", run)
    features = tmp_path / "features.parquet"
    result = compute(
        analyses, "engine", sampling, features, kind=kind, intervals=requests
    )
    assert result == {"analyses": 2, "replays": 2, "rows": 3, "features": 1}
    reviews = tmp_path / "annotations.json"
    reviews.write_text(
        json.dumps({"schema_version": 1, "annotations": annotations[::-1]})
    )
    groups = {"a" * 64: "match-one", "b" * 64: "match-one"}
    return kind, features, reviews, groups


def test_exact_teammate_identity_optional_review_sources_and_match_groups(
    inputs, tmp_path
):
    kind, features, reviews, groups = inputs
    output = tmp_path / "training.parquet"
    result = paired_teammate_dataset.prepare(
        features, reviews, output, kind=kind, split_groups=groups
    )
    assert result == {"reviewed_rows": 3, "unreviewed_rows": 0}
    table, contract = paired_teammate_dataset.load(output, labeled=True, kind=kind)
    values, labels, splits = paired_teammate_dataset.arrays(table, contract)
    np.testing.assert_equal(values, [[2.0], [1.0], [np.nan]])
    assert labels.tolist() == [0, 1, 0]
    assert splits.tolist() == ["match-one"] * 3
    assert table["replay_sha256"].to_pylist() == ["b" * 64, "a" * 64, "a" * 64]
    assert table["annotation_source_event_ids"].to_pylist()[-1] is None
    assert json.loads(table["annotation_evidence"].to_pylist()[1])["teammate"] == {
        "Epic": "C"
    }


def test_invalid_review_evidence_and_unmapped_recordings_fail(inputs, tmp_path):
    kind, features, reviews, groups = inputs
    output = tmp_path / "training.parquet"
    with pytest.raises(ValueError, match="Missing split group"):
        paired_teammate_dataset.prepare(
            features, reviews, output, kind=kind, split_groups={"a" * 64: "match-one"}
        )
    document = json.loads(reviews.read_text())
    document["annotations"][0]["evidence"]["start_time"] = 1.1
    reviews.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="interval evidence differ"):
        paired_teammate_dataset.prepare(
            features, reviews, output, kind=kind, split_groups=groups
        )
    assert not output.exists()


def test_paired_model_catalog_retains_sampling(inputs, tmp_path):
    kind, features, reviews, groups = inputs
    output = tmp_path / "training.parquet"
    paired_teammate_dataset.prepare(
        features, reviews, output, kind=kind, split_groups=groups
    )
    shutil.copyfile(
        Path(__file__).resolve().parents[1]
        / "crates/inference/tests/fixtures/square.onnx",
        tmp_path / "model.onnx",
    )
    (tmp_path / "evaluation.json").write_text("{}")
    entry = model_entry(
        tmp_path,
        output,
        version="1.0.0",
        model_file="model.onnx",
        evaluation_file="evaluation.json",
        keep_threshold=0.5,
        source_revision="fixture",
        status="experimental",
        feature_names=["value"],
        input_schema=f"{kind}.context.v1.selected.v1",
    )
    assert entry["sampling"] == {"method": "native_interval_boundaries"}
    assert entry["feature_names"] == ["value"]
