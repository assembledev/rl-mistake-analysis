"""Reflect selected overcommitting measurements across the arena centerline."""

import numpy as np

SIGNED_FEATURES = {
    "candidate_subject_velocity_side",
    "candidate_subject_heading_side",
    "candidate_subject_position_relative_ball_side",
    "candidate_ball_position_side",
    "candidate_ball_velocity_side",
    "opponent_touch_ball_velocity_delta_side",
    "subject_bump_velocity_delta_side",
}


def views(features, labels, groups, names):
    """Append one reflected view of every original incident in the same row order."""
    reflected = features.copy()
    reflected[
        :, [index for index, name in enumerate(names) if name in SIGNED_FEATURES]
    ] *= -1
    return (
        np.concatenate((features, reflected)),
        np.tile(labels, 2),
        np.tile(groups, 2),
        np.repeat([True, False], len(labels)),
    )
