"""Compute native context for explicitly identified teammate intervals."""

import json
from pathlib import Path

from training.context_features import compute as compute_context
from training.paired_teammate_dataset import CONTEXT_SCHEMAS


def compute(paths, engine, sampling, output, *, kind, intervals):
    """Use the supplied interval request for each selected native analysis."""
    if kind not in CONTEXT_SCHEMAS:
        raise ValueError(f"Unsupported paired teammate kind: {kind}")
    paths = [Path(path) for path in paths]
    aliases = [path.stem for path in paths]
    if (
        not isinstance(intervals, dict)
        or len(set(aliases)) != len(aliases)
        or set(aliases) != set(intervals)
    ):
        raise ValueError(
            "Interval requests must cover exactly the selected analysis aliases"
        )
    command = ["teammate-features", kind, str(sampling)]

    def command_for_path(path):
        return [*command, "--intervals", str(intervals[path.stem])]

    return compute_context(
        paths,
        engine,
        output,
        kind=kind,
        command=command_for_path,
        expected_sampling=json.loads(Path(sampling).read_text()),
        participant_fields=("teammate_id",),
        integer_fields=("start_frame", "end_frame"),
        float_fields=("start_time", "end_time"),
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        incident_fields=("start_frame", "frame", "end_frame", "teammate_id"),
    )
