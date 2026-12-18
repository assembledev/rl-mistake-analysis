"""Join exact player-specific separation intervals to their reviews."""

import json
import math

import pyarrow as pa

from training import context_dataset

CONTEXT_SCHEMA = "too_far_from_play.context.v1"
IDENTITY_FIELDS = ("replay_sha256", "frame", "end_frame", "player_id")
arrays = context_dataset.arrays


def identity(row):
    return context_dataset.interval_identity(row, allow_single_frame=True)


def supports_schema(schema):
    return context_dataset.supports_schema(schema, CONTEXT_SCHEMA)


def load(path, *, labeled=False):
    table, contract = context_dataset.load(
        path,
        kind="too_far_from_play",
        supports_schema=supports_schema,
        identity_fields=IDENTITY_FIELDS,
        json_fields=("player_id",),
        identity=identity,
        duplicate_message="Duplicate player-specific interval",
        labeled=labeled,
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        validation_fields=("samples",),
    )
    if not pa.types.is_integer(table["end_frame"].type):
        raise ValueError("Interval end frames must be integers")
    for row in table.select(["frame", "end_frame", "raw_time", "samples"]).to_pylist():
        samples = json.loads(row["samples"])
        if not isinstance(samples, dict):
            raise ValueError("Interval samples must contain native boundary references")
        frames = (
            "play_start_frame",
            "start_frame",
            "end_frame",
            "outcome_end_frame",
            "play_end_frame",
        )
        if any(
            type(samples.get(name)) is not int or samples[name] < 0 for name in frames
        ):
            raise ValueError("Interval sample frames must be nonnegative integers")
        if [samples[name] for name in frames] != sorted(
            samples[name] for name in frames
        ):
            raise ValueError(
                "Interval and outcome frames must be within the same live play"
            )
        if (
            samples["start_frame"] != row["frame"]
            or samples["end_frame"] != row["end_frame"]
            or samples.get("start_time") != row["raw_time"]
        ):
            raise ValueError("Interval sample boundaries and columns differ")
        end_time = samples.get("end_time")
        if (
            type(end_time) not in (int, float)
            or not math.isfinite(end_time)
            or end_time < row["raw_time"]
        ):
            raise ValueError("Invalid interval end time")
    return table, contract


def validate_review(review, row):
    samples = json.loads(row["samples"])
    evidence = review.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("player") != row["player_id"]:
        raise ValueError("Review and feature player evidence differ")
    if any(
        type(evidence.get(name)) is not int
        for name in ("start_frame", "end_frame", "play_start_frame", "play_end_frame")
    ):
        raise ValueError("Review boundary frames must be integers")
    for name in (
        "start_frame",
        "end_frame",
        "play_start_frame",
        "play_end_frame",
        "start_time",
        "end_time",
    ):
        if evidence.get(name) != samples[name]:
            raise ValueError(f"Review and feature interval evidence differ: {name}")


def prepare(features, annotations, output):
    return context_dataset.prepare(
        features,
        annotations,
        output,
        kind="too_far_from_play",
        load=load,
        identity_fields=IDENTITY_FIELDS,
        json_fields=("player_id",),
        identity=identity,
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        require_source_ids=True,
        validation_fields=("samples",),
        validate_review=validate_review,
    )


if __name__ == "__main__":
    context_dataset.main(prepare, __doc__)
