# Too far from the play

Commands run from the repository root. Shared formats are described in the [format guide](../formats.md).

A player is too far from the play when their positioning makes them unavailable to support teammates during an attacking or defensive situation despite a feasible opportunity to contribute from a better position. Appropriate defensive cover, recovery and timely rotations can justify separation from the ball.

## Candidates

```sh
target/debug/rl-mistake-analysis extract match.replay > analysis.json
target/debug/rl-mistake-analysis candidates too_far_from_play < analysis.json > candidates.json
target/debug/rl-mistake-analysis contract too_far_from_play
```

Selection requires the combined native `events,replay_data` export. Rust consumers call `MistakeKind::TooFarFromPlay.candidates_from_analysis(&analysis)`.

A player with a teammate on the native roster qualifies at a live frame when both conditions hold:

1. More than half of the other active players are closer to the ball than the subject.
2. The subject is closer to the nearer goal center than to the ball.

Each qualifying player receives an independent candidate even when several teammates qualify together. An interval contains consecutive qualifying native frames, from the first through the last qualifying frame in the same live play. A single qualifying frame forms a zero-duration interval.

## Annotations

The incident key is `(replay_sha256, frame, end_frame, player_id)`. `frame` is the first qualifying native frame, `end_frame` is the last, and `raw_time` is the native opening timestamp. Reviews carry a binary `label`, `evidence`, supplier `engine_revision`, and contributing native `source_event_ids`.

```sh
target/debug/rl-mistake-analysis validate-annotations reviews.json
```

The candidate schema is `too_far_from_play.candidates.v1`; `feature_names` and `features` are empty.

## Frame selection

All distances use horizontal native car and ball positions. The goal centers are `(0, ±STANDARD_GOAL_LINE_Y)` using the SubtrActor field constant. Both distance inequalities are strict; an equal player-to-ball distance counts among the other active players without counting as closer.

Live plays use the union of contiguous native player activity spans, ending at the associated goal frame when present. Activity spans exclude their opening timestamp and include their ending timestamp. Tracked cars with observed positions participate in the comparison. Demolished players and roster members whose native activity and car tracks have ended permanently are excluded. An unexplained geometry or activity gap interrupts a candidate interval.

## Evidence

| Field | Meaning | Source |
| --- | --- | --- |
| `start_frame` | First qualifying frame. | Native car and ball frames |
| `end_frame` | Last qualifying frame of the interval. | Native car and ball frames |
| `start_time` | Native opening timestamp. | `metadata_frames` |
| `end_time` | Native closing timestamp. | `metadata_frames` |
| `player` | Judged player identity. | Native roster |
| `is_team_0` | Whether the judged player belongs to blue. | Native roster |
| `play_start_frame` | First native frame of the live play. | `player_activity` |
| `play_end_frame` | Final native frame of the live play. | `player_activity`, `goal_context` |
| `opening.ball_distance` | Horizontal distance from the subject to the ball at the opening frame. | Native car and ball frames |
| `opening.nearest_goal_distance` | Horizontal distance from the subject to the nearer goal center at the opening frame. | Native car frame and arena geometry |
| `opening.active_other_players` | Identities of all other active players at the opening frame. | Native roster and `player_activity` |
| `opening.closer_players` | Identities of active other players with a strictly smaller horizontal distance to the ball at the opening frame. | Native car and ball frames |

Source event IDs identify the native activity spans used throughout the interval, including the final activity spans of permanently absent players.

## Context features

```sh
target/debug/rl-mistake-analysis too-far-from-play-features examples/too_far_from_play_sampling.json < analysis.json
target/debug/rl-mistake-analysis contract too_far_from_play --schema too_far_from_play.context.v1
target/debug/rl-mistake-analysis too-far-from-play-features examples/too_far_from_play_sampling.json --annotations reviews.json < analysis.json
```

The feature contract is `too_far_from_play.context.v1`, with sampling method `native_interval_boundaries`. The annotation option selects exact reviewed native boundaries and player identities for the supplied recording. Rust consumers use `too_far_from_play_features::extract` or `extract_for_annotations`.

The team's coordinate basis uses the horizontal direction toward the opponent's goal, its horizontal perpendicular, and positive vertical height. The four vector measurements use three ordered float32 components each. Distances are in arena units (uu), velocities in uu/s, and time in seconds. Interval means integrate successive native observations with trapezoidal time weights. For a single native frame the mean is the observed value at that frame. A missing required observation yields an unavailable nullable measurement. Permanently absent and demolished cars do not participate in the team geometry.

The outcome window starts at the interval opening and ends at the first native subject touch strictly after the interval closing, or at the end of the same live play when no subsequent subject touch exists. Shot counts exclude the subsequent subject contact itself. The outcome boundary is recorded in `samples.outcome_end_frame`.

| Feature | Origin | Calculation |
| --- | --- | --- |
| `duration_s` | Native frame timestamps | Closing time minus opening time. |
| `play_age_s` | Native live-play boundary and timestamps | Opening time minus the first native frame time of the live play. |
| `opening_ball_position_toward` | Native ball position | Opening ball position along the team's direction of attack. |
| `opening_ball_position_side` | Native ball position | Opening ball position along the horizontal perpendicular. |
| `opening_ball_position_up` | Native ball position | Opening ball height. |
| `opening_subject_relative_ball_toward` | Native subject and ball positions | Opening subject minus ball position along the team's direction of attack. |
| `opening_subject_relative_ball_side` | Native subject and ball positions | Opening subject minus ball position along the horizontal perpendicular. |
| `opening_subject_relative_ball_up` | Native subject and ball positions | Opening subject height minus ball height. |
| `opening_ball_velocity_toward` | Native ball linear velocity | Opening velocity along the team's direction of attack. |
| `opening_ball_velocity_side` | Native ball linear velocity | Opening velocity along the horizontal perpendicular. |
| `opening_ball_velocity_up` | Native ball linear velocity | Opening vertical velocity. |
| `relative_position_change_toward` | Native subject and ball positions | Closing relative position minus opening relative position along the team's direction of attack. |
| `relative_position_change_side` | Native subject and ball positions | Closing relative position minus opening relative position along the horizontal perpendicular. |
| `relative_position_change_up` | Native subject and ball positions | Closing relative height minus opening relative height. |
| `opening_heading_ball_alignment` | Native car rotation and positions | Cosine between the opening car forward direction and the three-dimensional car-to-ball direction. |
| `subject_ball_distance_mean` | Native subject and ball positions | Time-weighted mean three-dimensional separation during the interval. |
| `subject_ballward_speed_mean` | Native subject velocity and ball direction | Mean projection of the subject velocity onto the direction toward the ball at each frame. |
| `subject_goal_side_fraction` | Native subject and ball positions | Mean indicator that the subject is on the own-goal side of the ball along the longitudinal axis. |
| `closest_teammate_ball_distance_mean` | Native activity and positions | Mean of the nearest active teammate's three-dimensional distance to the ball at each frame. |
| `closest_opponent_ball_distance_mean` | Native activity and positions | Mean of the nearest active opponent's three-dimensional distance to the ball at each frame. |
| `active_teammate_count_mean` | Native activity and positions | Mean number of other active teammates. |
| `goal_side_teammate_count_mean` | Native activity and positions | Mean number of other active teammates with depth goal-side of the ball. |
| `opening_boost_pct` | Native `boost_amount` track | Last observed amount at or before opening, converted to percentage points. |
| `boost_collected_pct` | Native `boost_pickups` | Sum of collected amounts strictly after opening through closing, converted to percentage points. |
| `boost_used_pct` | Native cumulative `boost_used` track | Difference between the observations at or before closing and opening, converted to percentage points. |
| `own_possession_fraction` | Native possession spans | Fraction of interval time with own-team possession, or the observed possession state for a zero-duration interval. |
| `opponent_possession_fraction` | Native possession spans | Fraction of interval time with opponent possession, or the observed possession state for a zero-duration interval. |
| `previous_subject_touch_age_s` | Native touch events | Opening time minus the most recent subject touch in the same live play strictly before opening. |
| `next_subject_touch_delay_s` | Native touch events | Time from closing until the first subsequent subject touch in the same live play. |
| `goal_difference` | Native `goal_context` | +1 for an own-team goal, −1 for an opponent goal, or zero when no goal occurs in the outcome window. |
| `goal_delay_s` | Native `goal_context` | Time from opening until the goal in the outcome window, when one occurs. |
| `teammate_touch_count` | Native touch events | Number of distinct other teammate touch IDs from opening through closing. |
| `opponent_touch_count` | Native touch events | Number of distinct opponent touch IDs from opening through closing. |
| `own_shot_count` | Native touch action tags | Number of distinct own-team shot touch IDs in the outcome window before subject reengagement. |
| `opponent_shot_count` | Native touch action tags | Number of distinct opponent shot touch IDs in the outcome window before subject reengagement. |

## Training data

Extract features from the combined replay analyses corresponding to the annotation document, using a JSON list of the selected analysis filenames without the `.json` extension.

```sh
python -m training.too_far_from_play_features artifacts/analyses artifacts/features.parquet \
  --engine target/debug/rl-mistake-analysis \
  --sampling examples/too_far_from_play_sampling.json \
  --annotations reviews.json --replay-ids selected-replays.json
python -m training.too_far_from_play_dataset artifacts/features.parquet reviews.json artifacts/training.parquet
```

The label join matches the recording checksum, opening and closing frames, and judged player. See the [training workflow](../training.md) for shared evaluation and model export.
