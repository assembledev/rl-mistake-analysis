"""Join exact native teammate intervals and retain replay-grouped split identities."""

import json
import math
import re

import pyarrow as pa

from training import context_dataset

CONTEXT_SCHEMAS = {
    "double_committing": "double_committing.context.v1",
    "stacked_too_close": "stacked_too_close.context.v1",
}
IDENTITY_FIELDS = (
    "replay_sha256",
    "start_frame",
    "frame",
    "end_frame",
    "player_id",
    "teammate_id",
)
EVIDENCE_FIELDS = (
    "source_event_ids",
    "samples",
    "start_time",
    "end_time",
    "annotation_evidence",
    "annotation_source_event_ids",
    "split_group",
)
JSON_FIELDS = ("player_id", "teammate_id")
VALIDATION_FIELDS = ("start_time", "end_time", "samples")


def supports_schema(schema, kind):
    return kind in CONTEXT_SCHEMAS and context_dataset.supports_schema(
        schema, CONTEXT_SCHEMAS[kind]
    )


def identity(row):
    checksum = row["replay_sha256"]
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid replay fingerprint")
    frames = [row[name] for name in ("start_frame", "frame", "end_frame")]
    if any(type(frame) is not int or frame < 0 for frame in frames):
        raise ValueError("Paired interval frames must be nonnegative integers")
    start, marker, end = frames
    if not start < end or not start <= marker <= end:
        raise ValueError(
            "The paired interval must contain its marker and have positive duration"
        )
    players = [row[name] for name in JSON_FIELDS]
    if any(not isinstance(player, dict) or not player for player in players):
        raise ValueError("Both teammate identities must be nonempty JSON objects")
    if players[0] == players[1]:
        raise ValueError("A paired interval requires two distinct teammates")
    return (
        checksum,
        *frames,
        *(json.dumps(player, sort_keys=True) for player in players),
    )


def validate_samples(row):
    samples = json.loads(row["samples"])
    if not isinstance(samples, dict):
        raise ValueError("Paired interval samples must be an object")
    frames = ("start_frame", "frame", "end_frame")
    times = ("start_time", "raw_time", "end_time")
    required = (*frames, *times, *JSON_FIELDS)
    if any(name not in samples for name in required):
        raise ValueError(
            "Paired interval samples require exact boundary and participant fields"
        )
    if any(type(samples[name]) is not int for name in frames):
        raise ValueError("Paired sample frames must be integers")
    if any(
        type(samples[name]) not in (int, float) or not math.isfinite(samples[name])
        for name in times
    ):
        raise ValueError("Paired sample timestamps must be finite numbers")
    if not samples["start_time"] < samples["end_time"] or not (
        samples["start_time"] <= samples["raw_time"] <= samples["end_time"]
    ):
        raise ValueError(
            "Paired sample times must contain the marker and have positive duration"
        )
    for name in required:
        if samples[name] != row[name]:
            raise ValueError(f"Paired interval samples and columns differ: {name}")
    return samples


def validate_review(review, row):
    evidence = review.get("evidence")
    required = (
        "start_frame",
        "end_frame",
        "start_time",
        "end_time",
        "player",
        "teammate",
    )
    if not isinstance(evidence, dict) or any(name not in evidence for name in required):
        raise ValueError(
            "Paired reviews require exact boundary and participant evidence"
        )
    if any(type(evidence[name]) is not int for name in ("start_frame", "end_frame")):
        raise ValueError("Paired evidence frames must be integers")
    if any(
        type(evidence[name]) not in (int, float) or not math.isfinite(evidence[name])
        for name in ("start_time", "end_time")
    ):
        raise ValueError("Paired evidence timestamps must be finite numbers")
    for name in required[:4]:
        if evidence[name] != row[name]:
            raise ValueError(f"Review and feature interval evidence differ: {name}")
    if (
        evidence["player"] != row["player_id"]
        or evidence["teammate"] != row["teammate_id"]
    ):
        raise ValueError("Review and feature participant identities differ")


def load(path, *, labeled=False, kind):
    if kind not in CONTEXT_SCHEMAS:
        raise ValueError(f"Unsupported paired teammate kind: {kind}")
    table, contract = context_dataset.load(
        path,
        kind=kind,
        supports_schema=lambda schema: supports_schema(schema, kind),
        identity_fields=IDENTITY_FIELDS,
        json_fields=JSON_FIELDS,
        identity=identity,
        duplicate_message="Duplicate player-specific paired interval",
        labeled=labeled,
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        validation_fields=VALIDATION_FIELDS,
    )
    if any(
        not pa.types.is_integer(table[name].type)
        for name in ("start_frame", "end_frame")
    ):
        raise ValueError("Paired interval frames must be integers")
    if any(
        not pa.types.is_floating(table[name].type)
        for name in ("start_time", "end_time")
    ):
        raise ValueError("Paired interval timestamps must be floating-point numbers")
    for row in table.select(
        [*IDENTITY_FIELDS, "raw_time", *VALIDATION_FIELDS]
    ).to_pylist():
        for name in JSON_FIELDS:
            row[name] = json.loads(row[name])
        validate_samples(row)
    if labeled:
        validate_label_provenance(table)
    return table, contract


def validate_label_provenance(table):
    columns = (
        "annotation_engine_revision",
        "reject_reason",
        "annotation_evidence",
        "annotation_source_event_ids",
        "split_group",
    )
    if any(
        name not in table.column_names or table[name].type != pa.string()
        for name in columns
    ):
        raise ValueError(
            "Paired labeled rows require string review provenance and split groups"
        )
    groups = {}
    fields = (
        *IDENTITY_FIELDS,
        "raw_time",
        *VALIDATION_FIELDS,
        "source_event_ids",
        *columns,
    )
    for row in table.select(fields).to_pylist():
        for name in JSON_FIELDS:
            row[name] = json.loads(row[name])
        revision, group = row["annotation_engine_revision"], row["split_group"]
        if not revision or not revision.strip() or not group or not group.strip():
            raise ValueError(
                "Labeled rows require nonempty annotation revisions and split groups"
            )
        if group != groups.setdefault(row["replay_sha256"], group):
            raise ValueError("A recording cannot have multiple split groups")
        if row["annotation_evidence"] is None:
            raise ValueError("Missing paired annotation evidence")
        validate_review({"evidence": json.loads(row["annotation_evidence"])}, row)
        annotated_ids = row["annotation_source_event_ids"]
        if annotated_ids is not None and json.loads(annotated_ids) != json.loads(
            row["source_event_ids"]
        ):
            raise ValueError("Review and feature source events differ")


def prepare(features, annotations, output, *, kind, split_groups):
    if not isinstance(split_groups, dict):
        raise ValueError(
            "Paired dataset preparation requires explicit replay split groups"
        )
    return context_dataset.prepare(
        features,
        annotations,
        output,
        kind=kind,
        load=lambda path: load(path, kind=kind),
        identity_fields=IDENTITY_FIELDS,
        json_fields=JSON_FIELDS,
        identity=identity,
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        validation_fields=VALIDATION_FIELDS,
        validate_review=validate_review,
        preserve_annotation=True,
        split_groups=split_groups,
    )


def arrays(table, contract):
    features, labels, _ = context_dataset.arrays(table, contract)
    return features, labels, table["split_group"].to_numpy()
