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


def reflect(features, mirrored, names):
    """Reflect only requested fitting rows in the training copy."""
    signed = [name in SIGNED_FEATURES for name in names]
    features[np.ix_(mirrored, signed)] *= -1
