import json
import subprocess
from pathlib import Path

from training import dataset, too_far_from_play_dataset, too_far_from_play_features

SAMPLING = (
    Path(__file__).resolve().parents[1] / "examples/too_far_from_play_sampling.json"
)


def test_recalculate_exact_reviewed_rows_and_prepare_dataset(
    engine, combined_analysis, tmp_path
):
    with combined_analysis.open("rb") as source:
        result = subprocess.run(
            [str(engine), "candidates", "too_far_from_play"],
            stdin=source,
            capture_output=True,
            check=True,
        )
    (batch,) = json.loads(result.stdout)
    assert batch["candidates"]
    selected = batch["candidates"][:: max(1, len(batch["candidates"]) // 5)]
    annotations = tmp_path / "reviews.json"
    annotations.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "replays": [{"sha256": batch["replay_sha256"]}],
                "annotations": [
                    {
                        **{
                            name: candidate[name]
                            for name in (
                                "kind",
                                "frame",
                                "player_id",
                                "raw_time",
                                "evidence",
                                "source_event_ids",
                            )
                        },
                        "end_frame": candidate["evidence"]["end_frame"],
                        "replay_sha256": batch["replay_sha256"],
                        "engine_revision": batch["engine_revision"],
                        "label": index % 2,
                    }
                    for index, candidate in enumerate(selected)
                ],
            }
        )
    )
    features = tmp_path / "features.parquet"
    result = too_far_from_play_features.compute(
        [combined_analysis], engine, SAMPLING, features, annotations=annotations
    )
    assert result["rows"] == len(selected)
    assert result["features"] > 0
    training = tmp_path / "training.parquet"
    assert too_far_from_play_dataset.prepare(features, annotations, training) == {
        "reviewed_rows": len(selected),
        "unreviewed_rows": 0,
    }
    table, contract = dataset.load(training)
    inputs, labels, groups = dataset.arrays(table, contract)
    assert inputs.shape == (len(selected), result["features"])
    assert labels.tolist() == [i % 2 for i in range(len(selected))]
    assert set(groups) == {batch["replay_sha256"]}
    assert table["end_frame"].to_pylist() == [
        candidate["evidence"]["end_frame"] for candidate in selected
    ]
