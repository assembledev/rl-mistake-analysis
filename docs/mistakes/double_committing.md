# Double committing

Commands run from the repository root. Shared formats and training APIs are described in the [format guide](../formats.md) and [training guide](../training.md).

A double commitment occurs when teammates attempt to play the same ball at the same time and their commitments make their combined play less effective. Either player may have made a reasonable individual challenge. A poor team outcome can arise from competing for the touch, interfering with one another, or leaving no effective cover. Responsibility is judged independently for each teammate. Coordinated plays, timely withdrawals, and situations with no demonstrably responsible player can receive negative labels.

## Candidates

```sh
target/debug/rl-mistake-analysis extract match.replay > analysis.json
target/debug/rl-mistake-analysis candidates double_committing < analysis.json > candidates.json
target/debug/rl-mistake-analysis contract double_committing
```

Selection requires combined native `events,replay_data`. Rust consumers call `MistakeKind::DoubleCommitting.candidates_from_analysis(&analysis)`.

1. Select contiguous positive-duration intervals within live play, after the kickoff's first contact, where both tracked teammates move toward the ball and their relative motion reduces their distance to it.
2. At every interval frame, use the native car hitbox bounding radius and ball radius to project the radial contact windows. Also compute the earliest possible arrival of each car at its current speed given the ball's velocity. The common arrival begins at the latest of these entry times and ends at the earlier radial exit.
3. Choose the frame with the earliest common arrival as the marker, retaining the first frame in a tie. Require the projected contact windows to overlap at that arrival and require every other active teammate's radial arrival to be no earlier.
4. For each car that never rose above its physical floor envelope during the interval, require the ball to be within vertical contact range at the marker or its projected vertical contact window to intersect the common arrival window.

The physical floor envelope is the car hitbox bounding radius plus its native offset length. Tracked cars with unavailable contact geometry cannot establish a shared arrival. The selector uses observed motion, physical dimensions and relative timings, with no fixed minimum duration or arbitrary proximity threshold.

## Annotations

The incident key is `(replay_sha256, start_frame, frame, end_frame, player_id, teammate_id)`. `frame` is the marker; `raw_time` is its native timestamp. `evidence` carries native boundary frames and timestamps (`start_frame`, `start_time`, `end_frame`, `end_time`), `player` and `teammate`, and the selection rule. Each pair produces two candidates, one for each judged participant. A binary label records player responsibility. A separate pair-level review may reject the candidate entirely.

```sh
target/debug/rl-mistake-analysis validate-annotations reviews.json
```

The candidate schema is `double_committing.candidates.v1`; `feature_names` and `features` are empty.

## Context extraction

`double_committing.context.v1` produces one row per reviewed or selected interval and judged player. Native start, marker and end frames supply fixed-frame measurements. Interval statistics use elapsed native time and include the available boundary frames. Unavailable measurements are null.

```sh
target/debug/rl-mistake-analysis teammate-feature-contract double_committing
target/debug/rl-mistake-analysis teammate-features double_committing examples/overcommitting_sampling.json < analysis.json > features.json
```

Pass `--candidates candidates.json` to select exact candidate identities, or `--intervals intervals.json` for saved reviewed boundaries. An interval request includes `replay_sha256` and an `intervals` array with the exact key, native timestamps (`start_time`, `raw_time`, `end_time`), and participant IDs. For multiple recordings, use `training.paired_teammate_features.compute` with the analysis-to-interval-request mapping, and `training.paired_teammate_dataset.prepare` with annotations and explicit replay split groups. The group identifies the physical match when known and the recording otherwise.

### Features

| Feature | Type | Calculation and source |
| --- | --- | --- |
| `interval_duration_s` | f32 | Native interval end minus start time (s). |
| `marker_elapsed_s` | f32 | Native marker minus start time (s). |
| `start_pair_distance` | nullable f32 | Native start frame; 3D distance between car reference positions (uu). |
| `start_pair_closing_speed` | nullable f32 | Native start frame; 3D relative velocity projected onto pair separation, positive when closing (uu/s). |
| `start_pair_relative_forward` | nullable f32 | Native start frame; Signed teammate displacement along the judged car's horizontal forward axis (uu). |
| `start_pair_relative_side` | nullable f32 | Native start frame; Signed teammate displacement along horizontal perpendicular (-forward_y, forward_x) of the judged car (uu). |
| `start_pair_relative_up` | nullable f32 | Native start frame; Teammate height minus judged car height (uu). |
| `start_planar_velocity_alignment` | nullable f32 | Native start frame; Cosine between horizontal car velocities. |
| `start_ball_height` | nullable f32 | Native start frame; Ball reference height (uu). |
| `start_ball_speed` | nullable f32 | Native start frame; Ball velocity magnitude (uu/s). |
| `start_ball_own_goal_distance` | nullable f32 | Native start frame; Distance from the ball surface to the own-goal opening (uu). |
| `start_nearest_opponent_ball_distance` | nullable f32 | Native start frame; 3D ball distance of the closest active opponent (uu). |
| `start_nearest_other_teammate_ball_distance` | nullable f32 | Native start frame; 3D ball distance of the closest active teammate outside the pair (uu). |
| `start_nearest_other_teammate_own_goal_distance` | nullable f32 | Native start frame; Distance from the nearest active teammate outside the pair to the own-goal opening (uu). |
| `start_approach_angle_cosine` | nullable f32 | Native start frame; Cosine between the two 3D car-to-ball directions. |
| `start_subject_ball_distance` | nullable f32 | Native start frame; 3D car-to-ball distance (uu). |
| `start_subject_ball_height_difference` | nullable f32 | Native start frame; Ball height minus car reference height (uu). |
| `start_subject_ballward_speed` | nullable f32 | Native start frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `start_subject_ball_closing_speed` | nullable f32 | Native start frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `start_subject_heading_ball_alignment` | nullable f32 | Native start frame; Cosine between car forward axis and car-to-ball direction. |
| `start_subject_speed` | nullable f32 | Native start frame; Car velocity magnitude (uu/s). |
| `start_subject_vertical_speed` | nullable f32 | Native start frame; Vertical car velocity (uu/s). |
| `start_subject_ball_relative_depth` | nullable f32 | Native start frame; Depth from the ball along the team's direction of attack (uu). |
| `start_subject_own_goal_distance` | nullable f32 | Native start frame; Distance from the car reference position to its own-goal opening (uu). |
| `start_subject_boost_pct` | nullable f32 | Native start frame; Last native boost observation at or before the frame (%). |
| `start_subject_attack_alignment` | nullable f32 | Native start frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `start_subject_height_above_floor_envelope` | nullable f32 | Native start frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `start_subject_radial_contact_entry_s` | nullable f32 | Native start frame; Start of projected radial contact window (s). |
| `start_subject_radial_contact_possible` | nullable boolean | Native start frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `start_subject_shared_vertical_contact_possible` | nullable boolean | Native start frame; Whether projected vertical contact range intersects the common radial window. |
| `start_teammate_ball_distance` | nullable f32 | Native start frame; 3D car-to-ball distance (uu). |
| `start_teammate_ball_height_difference` | nullable f32 | Native start frame; Ball height minus car reference height (uu). |
| `start_teammate_ballward_speed` | nullable f32 | Native start frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `start_teammate_ball_closing_speed` | nullable f32 | Native start frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `start_teammate_heading_ball_alignment` | nullable f32 | Native start frame; Cosine between car forward axis and car-to-ball direction. |
| `start_teammate_speed` | nullable f32 | Native start frame; Car velocity magnitude (uu/s). |
| `start_teammate_vertical_speed` | nullable f32 | Native start frame; Vertical car velocity (uu/s). |
| `start_teammate_ball_relative_depth` | nullable f32 | Native start frame; Depth from the ball along the team's direction of attack (uu). |
| `start_teammate_own_goal_distance` | nullable f32 | Native start frame; Distance from the car reference position to its own-goal opening (uu). |
| `start_teammate_boost_pct` | nullable f32 | Native start frame; Last native boost observation at or before the frame (%). |
| `start_teammate_attack_alignment` | nullable f32 | Native start frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `start_teammate_height_above_floor_envelope` | nullable f32 | Native start frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `start_teammate_radial_contact_entry_s` | nullable f32 | Native start frame; Start of projected radial contact window (s). |
| `start_teammate_radial_contact_possible` | nullable boolean | Native start frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `start_teammate_shared_vertical_contact_possible` | nullable boolean | Native start frame; Whether projected vertical contact range intersects the common radial window. |
| `start_radial_contact_overlap` | nullable boolean | Native start frame; Whether projected radial contact windows intersect. |
| `start_shared_vertical_contact_possible` | nullable boolean | Native start frame; Whether both vertical contact windows intersect the common radial window at the same time. |
| `start_radial_contact_overlap_s` | nullable f32 | Native start frame; Duration of projected common radial window (s); unbounded overlap is null. |
| `start_shared_vertical_contact_overlap_s` | nullable f32 | Native start frame; Duration of the common radial and both vertical contact windows (s). |
| `marker_pair_distance` | nullable f32 | Native marker frame; 3D distance between car reference positions (uu). |
| `marker_pair_closing_speed` | nullable f32 | Native marker frame; 3D relative velocity projected onto pair separation, positive when closing (uu/s). |
| `marker_pair_relative_forward` | nullable f32 | Native marker frame; Signed teammate displacement along the judged car's horizontal forward axis (uu). |
| `marker_pair_relative_side` | nullable f32 | Native marker frame; Signed teammate displacement along horizontal perpendicular (-forward_y, forward_x) of the judged car (uu). |
| `marker_pair_relative_up` | nullable f32 | Native marker frame; Teammate height minus judged car height (uu). |
| `marker_planar_velocity_alignment` | nullable f32 | Native marker frame; Cosine between horizontal car velocities. |
| `marker_ball_height` | nullable f32 | Native marker frame; Ball reference height (uu). |
| `marker_ball_speed` | nullable f32 | Native marker frame; Ball velocity magnitude (uu/s). |
| `marker_ball_own_goal_distance` | nullable f32 | Native marker frame; Distance from the ball surface to the own-goal opening (uu). |
| `marker_nearest_opponent_ball_distance` | nullable f32 | Native marker frame; 3D ball distance of the closest active opponent (uu). |
| `marker_nearest_other_teammate_ball_distance` | nullable f32 | Native marker frame; 3D ball distance of the closest active teammate outside the pair (uu). |
| `marker_nearest_other_teammate_own_goal_distance` | nullable f32 | Native marker frame; Distance from the nearest active teammate outside the pair to the own-goal opening (uu). |
| `marker_approach_angle_cosine` | nullable f32 | Native marker frame; Cosine between the two 3D car-to-ball directions. |
| `marker_subject_ball_distance` | nullable f32 | Native marker frame; 3D car-to-ball distance (uu). |
| `marker_subject_ball_height_difference` | nullable f32 | Native marker frame; Ball height minus car reference height (uu). |
| `marker_subject_ballward_speed` | nullable f32 | Native marker frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `marker_subject_ball_closing_speed` | nullable f32 | Native marker frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `marker_subject_heading_ball_alignment` | nullable f32 | Native marker frame; Cosine between car forward axis and car-to-ball direction. |
| `marker_subject_speed` | nullable f32 | Native marker frame; Car velocity magnitude (uu/s). |
| `marker_subject_vertical_speed` | nullable f32 | Native marker frame; Vertical car velocity (uu/s). |
| `marker_subject_ball_relative_depth` | nullable f32 | Native marker frame; Depth from the ball along the team's direction of attack (uu). |
| `marker_subject_own_goal_distance` | nullable f32 | Native marker frame; Distance from the car reference position to its own-goal opening (uu). |
| `marker_subject_boost_pct` | nullable f32 | Native marker frame; Last native boost observation at or before the frame (%). |
| `marker_subject_attack_alignment` | nullable f32 | Native marker frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `marker_subject_height_above_floor_envelope` | nullable f32 | Native marker frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `marker_subject_radial_contact_entry_s` | nullable f32 | Native marker frame; Start of projected radial contact window (s). |
| `marker_subject_radial_contact_possible` | nullable boolean | Native marker frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `marker_subject_shared_vertical_contact_possible` | nullable boolean | Native marker frame; Whether projected vertical contact range intersects the common radial window. |
| `marker_teammate_ball_distance` | nullable f32 | Native marker frame; 3D car-to-ball distance (uu). |
| `marker_teammate_ball_height_difference` | nullable f32 | Native marker frame; Ball height minus car reference height (uu). |
| `marker_teammate_ballward_speed` | nullable f32 | Native marker frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `marker_teammate_ball_closing_speed` | nullable f32 | Native marker frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `marker_teammate_heading_ball_alignment` | nullable f32 | Native marker frame; Cosine between car forward axis and car-to-ball direction. |
| `marker_teammate_speed` | nullable f32 | Native marker frame; Car velocity magnitude (uu/s). |
| `marker_teammate_vertical_speed` | nullable f32 | Native marker frame; Vertical car velocity (uu/s). |
| `marker_teammate_ball_relative_depth` | nullable f32 | Native marker frame; Depth from the ball along the team's direction of attack (uu). |
| `marker_teammate_own_goal_distance` | nullable f32 | Native marker frame; Distance from the car reference position to its own-goal opening (uu). |
| `marker_teammate_boost_pct` | nullable f32 | Native marker frame; Last native boost observation at or before the frame (%). |
| `marker_teammate_attack_alignment` | nullable f32 | Native marker frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `marker_teammate_height_above_floor_envelope` | nullable f32 | Native marker frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `marker_teammate_radial_contact_entry_s` | nullable f32 | Native marker frame; Start of projected radial contact window (s). |
| `marker_teammate_radial_contact_possible` | nullable boolean | Native marker frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `marker_teammate_shared_vertical_contact_possible` | nullable boolean | Native marker frame; Whether projected vertical contact range intersects the common radial window. |
| `marker_radial_contact_overlap` | nullable boolean | Native marker frame; Whether projected radial contact windows intersect. |
| `marker_shared_vertical_contact_possible` | nullable boolean | Native marker frame; Whether both vertical contact windows intersect the common radial window at the same time. |
| `marker_radial_contact_overlap_s` | nullable f32 | Native marker frame; Duration of projected common radial window (s); unbounded overlap is null. |
| `marker_shared_vertical_contact_overlap_s` | nullable f32 | Native marker frame; Duration of the common radial and both vertical contact windows (s). |
| `end_pair_distance` | nullable f32 | Native end frame; 3D distance between car reference positions (uu). |
| `end_pair_closing_speed` | nullable f32 | Native end frame; 3D relative velocity projected onto pair separation, positive when closing (uu/s). |
| `end_pair_relative_forward` | nullable f32 | Native end frame; Signed teammate displacement along the judged car's horizontal forward axis (uu). |
| `end_pair_relative_side` | nullable f32 | Native end frame; Signed teammate displacement along horizontal perpendicular (-forward_y, forward_x) of the judged car (uu). |
| `end_pair_relative_up` | nullable f32 | Native end frame; Teammate height minus judged car height (uu). |
| `end_planar_velocity_alignment` | nullable f32 | Native end frame; Cosine between horizontal car velocities. |
| `end_ball_height` | nullable f32 | Native end frame; Ball reference height (uu). |
| `end_ball_speed` | nullable f32 | Native end frame; Ball velocity magnitude (uu/s). |
| `end_ball_own_goal_distance` | nullable f32 | Native end frame; Distance from the ball surface to the own-goal opening (uu). |
| `end_nearest_opponent_ball_distance` | nullable f32 | Native end frame; 3D ball distance of the closest active opponent (uu). |
| `end_nearest_other_teammate_ball_distance` | nullable f32 | Native end frame; 3D ball distance of the closest active teammate outside the pair (uu). |
| `end_nearest_other_teammate_own_goal_distance` | nullable f32 | Native end frame; Distance from the nearest active teammate outside the pair to the own-goal opening (uu). |
| `end_approach_angle_cosine` | nullable f32 | Native end frame; Cosine between the two 3D car-to-ball directions. |
| `end_subject_ball_distance` | nullable f32 | Native end frame; 3D car-to-ball distance (uu). |
| `end_subject_ball_height_difference` | nullable f32 | Native end frame; Ball height minus car reference height (uu). |
| `end_subject_ballward_speed` | nullable f32 | Native end frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `end_subject_ball_closing_speed` | nullable f32 | Native end frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `end_subject_heading_ball_alignment` | nullable f32 | Native end frame; Cosine between car forward axis and car-to-ball direction. |
| `end_subject_speed` | nullable f32 | Native end frame; Car velocity magnitude (uu/s). |
| `end_subject_vertical_speed` | nullable f32 | Native end frame; Vertical car velocity (uu/s). |
| `end_subject_ball_relative_depth` | nullable f32 | Native end frame; Depth from the ball along the team's direction of attack (uu). |
| `end_subject_own_goal_distance` | nullable f32 | Native end frame; Distance from the car reference position to its own-goal opening (uu). |
| `end_subject_boost_pct` | nullable f32 | Native end frame; Last native boost observation at or before the frame (%). |
| `end_subject_attack_alignment` | nullable f32 | Native end frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `end_subject_height_above_floor_envelope` | nullable f32 | Native end frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `end_subject_radial_contact_entry_s` | nullable f32 | Native end frame; Start of projected radial contact window (s). |
| `end_subject_radial_contact_possible` | nullable boolean | Native end frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `end_subject_shared_vertical_contact_possible` | nullable boolean | Native end frame; Whether projected vertical contact range intersects the common radial window. |
| `end_teammate_ball_distance` | nullable f32 | Native end frame; 3D car-to-ball distance (uu). |
| `end_teammate_ball_height_difference` | nullable f32 | Native end frame; Ball height minus car reference height (uu). |
| `end_teammate_ballward_speed` | nullable f32 | Native end frame; Car velocity projected onto the car-to-ball direction (uu/s). |
| `end_teammate_ball_closing_speed` | nullable f32 | Native end frame; Car velocity relative to the ball projected onto the car-to-ball direction (uu/s). |
| `end_teammate_heading_ball_alignment` | nullable f32 | Native end frame; Cosine between car forward axis and car-to-ball direction. |
| `end_teammate_speed` | nullable f32 | Native end frame; Car velocity magnitude (uu/s). |
| `end_teammate_vertical_speed` | nullable f32 | Native end frame; Vertical car velocity (uu/s). |
| `end_teammate_ball_relative_depth` | nullable f32 | Native end frame; Depth from the ball along the team's direction of attack (uu). |
| `end_teammate_own_goal_distance` | nullable f32 | Native end frame; Distance from the car reference position to its own-goal opening (uu). |
| `end_teammate_boost_pct` | nullable f32 | Native end frame; Last native boost observation at or before the frame (%). |
| `end_teammate_attack_alignment` | nullable f32 | Native end frame; Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction. |
| `end_teammate_height_above_floor_envelope` | nullable f32 | Native end frame; Car reference height minus supplier hitbox bounding radius and offset length (uu). |
| `end_teammate_radial_contact_entry_s` | nullable f32 | Native end frame; Start of projected radial contact window (s). |
| `end_teammate_radial_contact_possible` | nullable boolean | Native end frame; Whether relative radial motion can enter the supplier's physical contact range. |
| `end_teammate_shared_vertical_contact_possible` | nullable boolean | Native end frame; Whether projected vertical contact range intersects the common radial window. |
| `end_radial_contact_overlap` | nullable boolean | Native end frame; Whether projected radial contact windows intersect. |
| `end_shared_vertical_contact_possible` | nullable boolean | Native end frame; Whether both vertical contact windows intersect the common radial window at the same time. |
| `end_radial_contact_overlap_s` | nullable f32 | Native end frame; Duration of projected common radial window (s); unbounded overlap is null. |
| `end_shared_vertical_contact_overlap_s` | nullable f32 | Native end frame; Duration of the common radial and both vertical contact windows (s). |
| `pair_distance_min` | nullable f32 | Native interval frames; Minimum 3D pair distance (uu). |
| `pair_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean 3D pair distance (uu). |
| `pair_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to minimum 3D pair distance (s). |
| `subject_ball_distance_min` | nullable f32 | Native interval frames; Minimum subject-to-ball distance (uu). |
| `teammate_ball_distance_min` | nullable f32 | Native interval frames; Minimum teammate-to-ball distance (uu). |
| `subject_ball_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean subject-to-ball distance (uu). |
| `teammate_ball_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean teammate-to-ball distance (uu). |
| `subject_ball_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to the minimum subject-to-ball distance (s). |
| `teammate_ball_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to the minimum teammate-to-ball distance (s). |
| `planar_velocity_alignment_mean` | nullable f32 | Native interval frames; Time-weighted mean cosine between planar velocities. |
| `both_ball_closing_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both moving toward and closing on the ball. |
| `subject_approach_start_s` | nullable f32 | Native observations within the same live play; Start of uninterrupted observed ballward closing episode containing the interval start, relative to interval start (s). |
| `teammate_approach_start_s` | nullable f32 | Native observations within the same live play; Start of uninterrupted observed ballward closing episode containing the interval start, relative to interval start (s). |
| `subject_approach_end_s` | nullable f32 | Native observations within the same live play; End of observed ballward closing episode containing the marker, relative to interval start (s). |
| `teammate_approach_end_s` | nullable f32 | Native observations within the same live play; End of observed ballward closing episode containing the marker, relative to interval start (s). |
| `subject_elevated_ascent_start_s` | nullable f32 | Native observations within the same live play; First observed ascent above the physical floor envelope in the last upward motion before subject's closest ball approach, relative to interval start (s). |
| `teammate_elevated_ascent_start_s` | nullable f32 | Native observations within the same live play; First observed ascent above the physical floor envelope in the last upward motion before teammate's closest ball approach, relative to interval start (s). |
| `subject_elevated_fraction` | nullable f32 | Native interval frames; Elapsed fraction with subject above its physical floor envelope. |
| `teammate_elevated_fraction` | nullable f32 | Native interval frames; Elapsed fraction with teammate above its physical floor envelope. |
| `subject_min_vertical_ball_gap` | nullable f32 | Native interval frames; Minimum absolute vertical car-to-ball separation (uu). |
| `teammate_min_vertical_ball_gap` | nullable f32 | Native interval frames; Minimum absolute vertical car-to-ball separation (uu). |
| `withdrawal_ball_distance_change` | nullable f32 | Native observations within the same live play; Withdrawing player's change in ball distance between the earlier and later approach ends (uu). |
| `withdrawal_own_goal_distance_change` | nullable f32 | Native observations within the same live play; Withdrawing player's change in own-goal opening distance between the earlier and later approach ends (uu). |
| `withdrawal_pair_distance_change` | nullable f32 | Native observations within the same live play; Change in 3D pair distance between the earlier and later approach ends (uu). |
| `subject_withdrew_first` | nullable boolean | Native approach end observations within the same live play; true when subject ends the shared approach before teammate, false for the converse, null if neither withdraws earlier or a boundary is unavailable. |
