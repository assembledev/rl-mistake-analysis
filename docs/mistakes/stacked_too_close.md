# Stacking too close to a teammate

Commands run from the repository root. Shared formats and training APIs are described in the [format guide](../formats.md) and [training guide](../training.md).

Stacking occurs when teammates occupy the same coverage area and duplicate each other's role, leaving their team with less useful coverage. Following directly behind a teammate or moving together through the same lane are common examples. Nearby cars performing different roles can still provide appropriate coverage. The model estimates whether each participant's positioning was a mistake.

## Candidates

```sh
target/debug/rl-mistake-analysis extract match.replay > analysis.json
target/debug/rl-mistake-analysis candidates stacked_too_close < analysis.json > candidates.json
target/debug/rl-mistake-analysis contract stacked_too_close
```

Selection requires combined native `events,replay_data`. Rust consumers call `MistakeKind::StackedTooClose.candidates_from_analysis(&analysis)`.

1. Select contiguous positive-duration live intervals in which the distance between tracked teammate cars is smaller than either car's distance to the ball. Choose the frame with the smallest ratio of pair distance to nearer ball distance as the marker, retaining the first frame in a tie.
2. Exclude an interval that begins during a shared challenge as defined by the joint approach and feasible arrival conditions in the [double committing guide](double_committing.md), steps 1–3.
3. Evaluate horizontal motion throughout the proximity interval. The cars must spend more observed time with aligned movement or the same ballward role than with opposing movement, or demonstrably converge while retaining relative order. Their separation growth cannot exceed the distance traveled by their midpoint. Additionally, same ballward roles must predominate or they must converge with aligned marker velocities.
4. Check whether each boundary's relative separation vector remains on the same side of the marker's separation vector. When relative order changes, require aligned marker velocities, no mutual approach at the marker, and exclude possible physical hitbox contact where prior mutual approach predominates.

Two cars have aligned motion when their horizontal velocity dot product is nonnegative. They have the same ballward role when their horizontal velocity projections toward the ball have the same sign or either projection is zero. Predominance compares native elapsed time across observed frame pairs. Contact uses the supplier's oriented hitbox centers and bounding radii at the marker. If this geometry is unavailable, reject a crossing that requires the contact check, but keep evaluating other intervals. The rule has no fixed distance or duration threshold.

## Annotations

The incident key is `(replay_sha256, start_frame, frame, end_frame, player_id, teammate_id)`. `frame` is the marker; `raw_time` is its native timestamp. `evidence` carries native boundary frames and timestamps (`start_frame`, `start_time`, `end_frame`, `end_time`), `player` and `teammate`, and the selection rule. Each pair produces two candidates, one for each judged participant. A binary label records player responsibility. A separate pair-level review may reject the candidate entirely.

```sh
target/debug/rl-mistake-analysis validate-annotations reviews.json
```

The candidate schema is `stacked_too_close.candidates.v1`; `feature_names` and `features` are empty.

## Context extraction

`stacked_too_close.context.v1` produces one row per reviewed or selected interval and judged player. Native start, marker and end frames supply fixed-frame measurements. Interval statistics use elapsed native time and include the available boundary frames. Unavailable measurements are null.

Coverage measurements also use adjacent windows before interval start and after interval end. Each window extends by the measured interval duration and is limited to the same live play. Route measurements use observed car positions. The ball pressure margin compares the nearest active car on each team, so a positive value indicates that a teammate is closer to the ball. Role exchange measurements compare the two players' distances to the ball and own goal-line midpoint. A window with no elapsed time or missing required native observations produces null measurements.

```sh
target/debug/rl-mistake-analysis teammate-feature-contract stacked_too_close
target/debug/rl-mistake-analysis teammate-features stacked_too_close examples/overcommitting_sampling.json < analysis.json > features.json
```

Pass `--candidates candidates.json` to select exact candidate identities, or `--intervals intervals.json` for saved reviewed boundaries. An interval request includes `replay_sha256` and an `intervals` array with the exact key, native timestamps (`start_time`, `raw_time`, `end_time`), and participant IDs. For multiple recordings, use `training.paired_teammate_features.compute` with the analysis-to-interval-request mapping, and `training.paired_teammate_dataset.prepare` with annotations and explicit replay split groups. The group identifies the physical match when known and the recording otherwise.

### Features

| Feature | Type | Calculation and source |
| --- | --- | --- |
| `interval_duration_s` | f32 | Native interval end minus start time (s). |
| `marker_elapsed_s` | f32 | Native marker minus start time (s). |
| `start_pair_distance` | nullable f32 | Native start frame; Horizontal distance between car reference positions (uu). |
| `start_pair_closing_speed` | nullable f32 | Native start frame; Horizontal relative velocity projected onto pair separation, positive when closing (uu/s). |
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
| `start_approach_angle_cosine` | nullable f32 | Native start frame; Cosine between the two Horizontal car-to-ball directions. |
| `start_relative_ball_gap` | nullable f32 | Native start frame; Horizontal pair distance divided by the nearer horizontal car-to-ball distance. |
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
| `start_subject_pair_to_opponent_gap_ratio` | nullable f32 | Native start frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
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
| `start_teammate_pair_to_opponent_gap_ratio` | nullable f32 | Native start frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
| `start_team_width` | nullable f32 | Native start frame; Horizontal crossfield span of the active teammates (uu). |
| `start_team_depth` | nullable f32 | Native start frame; Horizontal goalward span of the active teammates (uu). |
| `start_ball_goalward_velocity` | nullable f32 | Native start frame; Ball velocity projected along the team's direction of attack (uu/s). |
| `start_ball_crossfield_speed` | nullable f32 | Native start frame; Magnitude of ball velocity along the field's width axis (uu/s). |
| `start_subject_partner_ball_ray_alignment` | nullable f32 | Native start frame; Cosine between the car-to-ball and car-to-paired-teammate directions. |
| `start_subject_toward_partner_speed` | nullable f32 | Native start frame; Horizontal car velocity toward the paired teammate (uu/s, signed). |
| `start_subject_partner_travel_line_distance` | nullable f32 | Native start frame; Horizontal perpendicular distance from the paired teammate to the line along the car's velocity (uu). |
| `start_subject_nearest_other_teammate_distance` | nullable f32 | Native start frame; Horizontal distance from the car to the nearest active teammate outside the pair (uu). |
| `start_teammate_partner_ball_ray_alignment` | nullable f32 | Native start frame; Cosine between the car-to-ball and car-to-paired-teammate directions. |
| `start_teammate_toward_partner_speed` | nullable f32 | Native start frame; Horizontal car velocity toward the paired teammate (uu/s, signed). |
| `start_teammate_partner_travel_line_distance` | nullable f32 | Native start frame; Horizontal perpendicular distance from the paired teammate to the line along the car's velocity (uu). |
| `start_teammate_nearest_other_teammate_distance` | nullable f32 | Native start frame; Horizontal distance from the car to the nearest active teammate outside the pair (uu). |
| `marker_pair_distance` | nullable f32 | Native marker frame; Horizontal distance between car reference positions (uu). |
| `marker_pair_closing_speed` | nullable f32 | Native marker frame; Horizontal relative velocity projected onto pair separation, positive when closing (uu/s). |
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
| `marker_approach_angle_cosine` | nullable f32 | Native marker frame; Cosine between the two Horizontal car-to-ball directions. |
| `marker_relative_ball_gap` | nullable f32 | Native marker frame; Horizontal pair distance divided by the nearer horizontal car-to-ball distance. |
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
| `marker_subject_pair_to_opponent_gap_ratio` | nullable f32 | Native marker frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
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
| `marker_teammate_pair_to_opponent_gap_ratio` | nullable f32 | Native marker frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
| `marker_team_width` | nullable f32 | Native marker frame; Horizontal crossfield span of the active teammates (uu). |
| `marker_team_depth` | nullable f32 | Native marker frame; Horizontal goalward span of the active teammates (uu). |
| `marker_ball_goalward_velocity` | nullable f32 | Native marker frame; Ball velocity projected along the team's direction of attack (uu/s). |
| `marker_ball_crossfield_speed` | nullable f32 | Native marker frame; Magnitude of ball velocity along the field's width axis (uu/s). |
| `marker_subject_partner_ball_ray_alignment` | nullable f32 | Native marker frame; Cosine between the car-to-ball and car-to-paired-teammate directions. |
| `marker_subject_toward_partner_speed` | nullable f32 | Native marker frame; Horizontal car velocity toward the paired teammate (uu/s, signed). |
| `marker_subject_partner_travel_line_distance` | nullable f32 | Native marker frame; Horizontal perpendicular distance from the paired teammate to the line along the car's velocity (uu). |
| `marker_subject_nearest_other_teammate_distance` | nullable f32 | Native marker frame; Horizontal distance from the car to the nearest active teammate outside the pair (uu). |
| `marker_teammate_partner_ball_ray_alignment` | nullable f32 | Native marker frame; Cosine between the car-to-ball and car-to-paired-teammate directions. |
| `marker_teammate_toward_partner_speed` | nullable f32 | Native marker frame; Horizontal car velocity toward the paired teammate (uu/s, signed). |
| `marker_teammate_partner_travel_line_distance` | nullable f32 | Native marker frame; Horizontal perpendicular distance from the paired teammate to the line along the car's velocity (uu). |
| `marker_teammate_nearest_other_teammate_distance` | nullable f32 | Native marker frame; Horizontal distance from the car to the nearest active teammate outside the pair (uu). |
| `end_pair_distance` | nullable f32 | Native end frame; Horizontal distance between car reference positions (uu). |
| `end_pair_closing_speed` | nullable f32 | Native end frame; Horizontal relative velocity projected onto pair separation, positive when closing (uu/s). |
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
| `end_approach_angle_cosine` | nullable f32 | Native end frame; Cosine between the two Horizontal car-to-ball directions. |
| `end_relative_ball_gap` | nullable f32 | Native end frame; Horizontal pair distance divided by the nearer horizontal car-to-ball distance. |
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
| `end_subject_pair_to_opponent_gap_ratio` | nullable f32 | Native end frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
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
| `end_teammate_pair_to_opponent_gap_ratio` | nullable f32 | Native end frame; Horizontal pair distance divided by the car's nearest active opponent horizontal distance. |
| `pair_distance_min` | nullable f32 | Native interval frames; Minimum Horizontal pair distance (uu). |
| `pair_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean Horizontal pair distance (uu). |
| `pair_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to minimum Horizontal pair distance (s). |
| `subject_ball_distance_min` | nullable f32 | Native interval frames; Minimum subject-to-ball distance (uu). |
| `teammate_ball_distance_min` | nullable f32 | Native interval frames; Minimum teammate-to-ball distance (uu). |
| `subject_ball_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean subject-to-ball distance (uu). |
| `teammate_ball_distance_mean` | nullable f32 | Native interval frames; Time-weighted mean teammate-to-ball distance (uu). |
| `subject_ball_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to the minimum subject-to-ball distance (s). |
| `teammate_ball_closest_time_s` | nullable f32 | Native interval frames; Elapsed time to the minimum teammate-to-ball distance (s). |
| `planar_velocity_alignment_mean` | nullable f32 | Native interval frames; Time-weighted mean cosine between planar velocities. |
| `both_ball_closing_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both moving toward and closing on the ball. |
| `relative_ball_gap_mean` | nullable f32 | Native interval frames; Time-weighted mean ratio of horizontal pair distance to nearer horizontal ball distance. |
| `same_ballward_role_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both horizontal velocities toward or both away from the ball. |
| `same_goalward_role_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both moving toward or both away from own goal along the field's depth axis. |
| `mutual_approach_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both horizontal velocities directed toward the other car. |
| `relative_order_start_marker_cosine` | nullable f32 | Native interval frames; Cosine between start and marker horizontal pair separation vectors. |
| `relative_order_marker_end_cosine` | nullable f32 | Native interval frames; Cosine between marker and end horizontal pair separation vectors. |
| `subject_convergence_displacement` | nullable f32 | Native interval frames; Subject displacement from start to marker toward the teammate's starting position (uu, signed). |
| `teammate_convergence_displacement` | nullable f32 | Native interval frames; Teammate displacement from start to marker toward the subject's starting position (uu, signed). |
| `pair_nearer_than_opponents_fraction` | nullable f32 | Native interval frames; Elapsed fraction with both horizontally closer to one another than to their respective nearest active opponent. |
| `subject_pair_approach_start_s` | nullable f32 | Native observations within the same live play; Start of uninterrupted observed motion toward the paired teammate containing interval start, relative to interval start (s). |
| `subject_pair_approach_displacement` | nullable f32 | Native observations within the same live play; Displacement from preceding pair approach onset to interval start projected toward the paired teammate at interval start (uu, signed). |
| `subject_earlier_partner_path_distance` | nullable f32 | Native observations within the same live play; Minimum horizontal distance from the car at the marker to the paired teammate's earlier observed route, starting at the preceding uninterrupted convergence (uu). |
| `subject_earlier_partner_path_lag_s` | nullable f32 | Native observations within the same live play; Time from the closest earlier position on the paired teammate's observed route to the marker (s). |
| `teammate_pair_approach_start_s` | nullable f32 | Native observations within the same live play; Start of uninterrupted observed motion toward the paired teammate containing interval start, relative to interval start (s). |
| `teammate_pair_approach_displacement` | nullable f32 | Native observations within the same live play; Displacement from preceding pair approach onset to interval start projected toward the paired teammate at interval start (uu, signed). |
| `teammate_earlier_partner_path_distance` | nullable f32 | Native observations within the same live play; Minimum horizontal distance from the car at the marker to the paired teammate's earlier observed route, starting at the preceding uninterrupted convergence (uu). |
| `teammate_earlier_partner_path_lag_s` | nullable f32 | Native observations within the same live play; Time from the closest earlier position on the paired teammate's observed route to the marker (s). |
| `before_pair_route_alignment` | nullable f32 | Native coverage windows within the same live play; Cosine between the cars' net horizontal displacements in the preceding window. |
| `after_pair_route_alignment` | nullable f32 | Native coverage windows within the same live play; Cosine between the cars' net horizontal displacements in the following window. |
| `interval_pair_route_distance_mean` | nullable f32 | Native coverage windows within the same live play; Mean of both time-weighted horizontal distances to the closest observed position on the other car's interval route (uu). |
| `after_pair_route_distance_mean` | nullable f32 | Native coverage windows within the same live play; Mean of both time-weighted horizontal distances to the closest observed position on the other car's following route (uu). |
| `interval_pair_ball_goal_axis_lateral_gap_mean` | nullable f32 | Native coverage windows within the same live play; Time-weighted mean absolute horizontal separation perpendicular to the line from own goal-line midpoint to the ball (uu). |
| `interval_pair_distance_change_rate` | nullable f32 | Native coverage windows within the same live play; Horizontal pair separation change from interval start to end divided by interval duration (uu/s, signed). |
| `before_ball_pressure_margin_mean` | nullable f32 | Native coverage windows within the same live play; Time-weighted mean closest opponent ball distance minus closest teammate ball distance in the preceding window (uu, signed). |
| `interval_ball_pressure_margin_mean` | nullable f32 | Native coverage windows within the same live play; Time-weighted mean closest opponent ball distance minus closest teammate ball distance during the interval (uu, signed). |
| `ball_pressure_margin_change` | nullable f32 | Native coverage windows within the same live play; Following-window mean ball pressure margin minus preceding-window mean margin (uu, signed). |
| `before_ball_goal_distance_change` | nullable f32 | Native coverage windows within the same live play; Change in ball distance to the own goal-line midpoint at floor height during the preceding window (uu, signed). |
| `after_distinct_ball_goal_roles_fraction` | nullable f32 | Native coverage windows within the same live play; Time-weighted fraction of the following window in which different paired cars are closer to the ball and own goal-line midpoint. |
| `after_ball_role_exchange_fraction` | nullable f32 | Native coverage windows within the same live play; Time-weighted fraction of the following window in which the other paired car is closer to the ball than the car closest at the marker. |
| `subject_prior_route_distance_ratio` | nullable f32 | Native interval frames and preceding coverage window within the same live play; Time-weighted mean horizontal distance from the car to the paired teammate's closest current or earlier route position, divided by mean simultaneous horizontal separation. |
| `subject_prior_route_lag_s` | nullable f32 | Native interval frames and preceding coverage window within the same live play; Time-weighted mean elapsed time to the paired teammate's closest current or earlier route position (s). |
| `teammate_prior_route_distance_ratio` | nullable f32 | Native interval frames and preceding coverage window within the same live play; Time-weighted mean horizontal distance from the car to the paired teammate's closest current or earlier route position, divided by mean simultaneous horizontal separation. |
| `teammate_prior_route_lag_s` | nullable f32 | Native interval frames and preceding coverage window within the same live play; Time-weighted mean elapsed time to the paired teammate's closest current or earlier route position (s). |
