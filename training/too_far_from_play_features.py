"""Extract measurements for exact annotated separation intervals."""

import json
from pathlib import Path

from training.context_features import compute as compute_context
from training.context_features import main


def compute(paths, engine, sampling, output, *, annotations):
    return compute_context(
        paths,
        engine,
        output,
        kind="too_far_from_play",
        command=[
            "too-far-from-play-features",
            str(sampling),
            "--annotations",
            str(annotations),
        ],
        expected_sampling=json.loads(Path(sampling).read_text()),
        participant_fields=(),
        integer_fields=("end_frame",),
        source_id_field="source_event_ids",
        multiple_source_ids=True,
        incident_fields=("frame", "end_frame"),
    )


if __name__ == "__main__":
    main(compute, __doc__, annotation_selection=True)
