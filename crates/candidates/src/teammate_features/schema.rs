use super::PairedFeatureKind;
use crate::feature_values::{DataType, FeatureDefinition};

pub(super) const STAGES: [&str; 3] = ["start", "marker", "end"];
pub(super) const ROLES: [&str; 2] = ["subject", "teammate"];

const PAIR_FRAME: &[(&str, &str)] = &[
    (
        "pair_relative_forward",
        "Signed teammate displacement along the judged car's horizontal forward axis (uu)",
    ),
    (
        "pair_relative_side",
        "Signed teammate displacement along horizontal perpendicular (-forward_y, forward_x) of the judged car (uu)",
    ),
    (
        "pair_relative_up",
        "Teammate height minus judged car height (uu)",
    ),
    (
        "planar_velocity_alignment",
        "Cosine between horizontal car velocities",
    ),
    ("ball_height", "Ball reference height (uu)"),
    ("ball_speed", "Ball velocity magnitude (uu/s)"),
    (
        "ball_own_goal_distance",
        "Distance from the ball surface to the own-goal opening (uu)",
    ),
    (
        "nearest_opponent_ball_distance",
        "3D ball distance of the closest active opponent (uu)",
    ),
    (
        "nearest_other_teammate_ball_distance",
        "3D ball distance of the closest active teammate outside the pair (uu)",
    ),
    (
        "nearest_other_teammate_own_goal_distance",
        "Distance from the nearest active teammate outside the pair to the own-goal opening (uu)",
    ),
];

const ROLE_FRAME: &[(&str, &str)] = &[
    ("ball_distance", "3D car-to-ball distance (uu)"),
    (
        "ball_height_difference",
        "Ball height minus car reference height (uu)",
    ),
    (
        "ballward_speed",
        "Car velocity projected onto the car-to-ball direction (uu/s)",
    ),
    (
        "ball_closing_speed",
        "Car velocity relative to the ball projected onto the car-to-ball direction (uu/s)",
    ),
    (
        "heading_ball_alignment",
        "Cosine between car forward axis and car-to-ball direction",
    ),
    ("speed", "Car velocity magnitude (uu/s)"),
    ("vertical_speed", "Vertical car velocity (uu/s)"),
    (
        "ball_relative_depth",
        "Depth from the ball along the team's direction of attack (uu)",
    ),
    (
        "own_goal_distance",
        "Distance from the car reference position to its own-goal opening (uu)",
    ),
    (
        "boost_pct",
        "Last native boost observation at or before the frame (%)",
    ),
];

const INTERVAL: &[(&str, &str)] = &[
    (
        "subject_ball_distance_min",
        "Minimum subject-to-ball distance (uu)",
    ),
    (
        "teammate_ball_distance_min",
        "Minimum teammate-to-ball distance (uu)",
    ),
    (
        "subject_ball_distance_mean",
        "Time-weighted mean subject-to-ball distance (uu)",
    ),
    (
        "teammate_ball_distance_mean",
        "Time-weighted mean teammate-to-ball distance (uu)",
    ),
    (
        "subject_ball_closest_time_s",
        "Elapsed time to the minimum subject-to-ball distance (s)",
    ),
    (
        "teammate_ball_closest_time_s",
        "Elapsed time to the minimum teammate-to-ball distance (s)",
    ),
    (
        "planar_velocity_alignment_mean",
        "Time-weighted mean cosine between planar velocities",
    ),
    (
        "both_ball_closing_fraction",
        "Elapsed fraction with both moving toward and closing on the ball",
    ),
];

const STACK_INTERVAL: &[(&str, &str)] = &[
    (
        "relative_ball_gap_mean",
        "Time-weighted mean ratio of horizontal pair distance to nearer horizontal ball distance",
    ),
    (
        "same_ballward_role_fraction",
        "Elapsed fraction with both horizontal velocities toward or both away from the ball",
    ),
    (
        "same_goalward_role_fraction",
        "Elapsed fraction with both moving toward or both away from own goal along the field's depth axis",
    ),
    (
        "mutual_approach_fraction",
        "Elapsed fraction with both horizontal velocities directed toward the other car",
    ),
    (
        "relative_order_start_marker_cosine",
        "Cosine between start and marker horizontal pair separation vectors",
    ),
    (
        "relative_order_marker_end_cosine",
        "Cosine between marker and end horizontal pair separation vectors",
    ),
    (
        "subject_convergence_displacement",
        "Subject displacement from start to marker toward the teammate's starting position (uu, signed)",
    ),
    (
        "teammate_convergence_displacement",
        "Teammate displacement from start to marker toward the subject's starting position (uu, signed)",
    ),
    (
        "pair_nearer_than_opponents_fraction",
        "Elapsed fraction with both horizontally closer to one another than to their respective nearest active opponent",
    ),
];

const DOUBLE_INTERVAL: &[(&str, &str)] = &[
    (
        "subject_approach_start_s",
        "Start of uninterrupted observed ballward closing episode containing the interval start, relative to interval start (s)",
    ),
    (
        "teammate_approach_start_s",
        "Start of uninterrupted observed ballward closing episode containing the interval start, relative to interval start (s)",
    ),
    (
        "subject_approach_end_s",
        "End of observed ballward closing episode containing the marker, relative to interval start (s)",
    ),
    (
        "teammate_approach_end_s",
        "End of observed ballward closing episode containing the marker, relative to interval start (s)",
    ),
    (
        "subject_elevated_ascent_start_s",
        "First observed ascent above the physical floor envelope in the last upward motion before subject's closest ball approach, relative to interval start (s)",
    ),
    (
        "teammate_elevated_ascent_start_s",
        "First observed ascent above the physical floor envelope in the last upward motion before teammate's closest ball approach, relative to interval start (s)",
    ),
    (
        "subject_elevated_fraction",
        "Elapsed fraction with subject above its physical floor envelope",
    ),
    (
        "teammate_elevated_fraction",
        "Elapsed fraction with teammate above its physical floor envelope",
    ),
    (
        "subject_min_vertical_ball_gap",
        "Minimum absolute vertical car-to-ball separation (uu)",
    ),
    (
        "teammate_min_vertical_ball_gap",
        "Minimum absolute vertical car-to-ball separation (uu)",
    ),
    (
        "withdrawal_ball_distance_change",
        "Withdrawing player's change in ball distance between the earlier and later approach ends (uu)",
    ),
    (
        "withdrawal_own_goal_distance_change",
        "Withdrawing player's change in own-goal opening distance between the earlier and later approach ends (uu)",
    ),
    (
        "withdrawal_pair_distance_change",
        "Change in 3D pair distance between the earlier and later approach ends (uu)",
    ),
];

pub fn definitions(kind: PairedFeatureKind) -> Vec<FeatureDefinition> {
    let mut result = Vec::new();
    let mut add = |name: String, data_type, nullable, source: String| {
        result.push(FeatureDefinition {
            name,
            data_type,
            nullable,
            source,
        });
    };
    let stacking = kind == PairedFeatureKind::StackedTooClose;
    let dimension = if stacking { "Horizontal" } else { "3D" };
    for (name, source) in [
        (
            "interval_duration_s",
            "Native interval end minus start time (s)",
        ),
        ("marker_elapsed_s", "Native marker minus start time (s)"),
    ] {
        add(name.into(), DataType::F32, false, source.into());
    }
    for stage in STAGES {
        let source = |description: &str| format!("Native {stage} frame; {description}");
        add(
            format!("{stage}_pair_distance"),
            DataType::F32,
            true,
            source(&format!(
                "{dimension} distance between car reference positions (uu)"
            )),
        );
        add(
            format!("{stage}_pair_closing_speed"),
            DataType::F32,
            true,
            source(&format!(
                "{dimension} relative velocity projected onto pair separation, positive when closing (uu/s)"
            )),
        );
        for (name, description) in PAIR_FRAME {
            add(
                format!("{stage}_{name}"),
                DataType::F32,
                true,
                source(description),
            );
        }
        add(
            format!("{stage}_approach_angle_cosine"),
            DataType::F32,
            true,
            source(&format!(
                "Cosine between the two {dimension} car-to-ball directions"
            )),
        );
        if stacking {
            add(
                format!("{stage}_relative_ball_gap"),
                DataType::F32,
                true,
                source(
                    "Horizontal pair distance divided by the nearer horizontal car-to-ball distance",
                ),
            );
        }
        for role in ROLES {
            for (name, description) in ROLE_FRAME {
                add(
                    format!("{stage}_{role}_{name}"),
                    DataType::F32,
                    true,
                    source(description),
                );
            }
            if stacking {
                add(
                    format!("{stage}_{role}_pair_to_opponent_gap_ratio"),
                    DataType::F32,
                    true,
                    source(
                        "Horizontal pair distance divided by the car's nearest active opponent horizontal distance",
                    ),
                );
            } else {
                for (name, description) in [
                    (
                        "attack_alignment",
                        "Cosine between horizontal car-to-ball direction and ball-to-opponent-goal-center direction",
                    ),
                    (
                        "height_above_floor_envelope",
                        "Car reference height minus supplier hitbox bounding radius and offset length (uu)",
                    ),
                    (
                        "radial_contact_entry_s",
                        "Start of projected radial contact window (s)",
                    ),
                ] {
                    add(
                        format!("{stage}_{role}_{name}"),
                        DataType::F32,
                        true,
                        source(description),
                    );
                }
                for (name, description) in [
                    (
                        "radial_contact_possible",
                        "Whether relative radial motion can enter the supplier's physical contact range",
                    ),
                    (
                        "shared_vertical_contact_possible",
                        "Whether projected vertical contact range intersects the common radial window",
                    ),
                ] {
                    add(
                        format!("{stage}_{role}_{name}"),
                        DataType::Boolean,
                        true,
                        source(description),
                    );
                }
            }
        }
        if stacking && stage != "end" {
            for (name, description) in [
                (
                    "team_width",
                    "Horizontal crossfield span of the active teammates (uu)",
                ),
                (
                    "team_depth",
                    "Horizontal goalward span of the active teammates (uu)",
                ),
                (
                    "ball_goalward_velocity",
                    "Ball velocity projected along the team's direction of attack (uu/s)",
                ),
                (
                    "ball_crossfield_speed",
                    "Magnitude of ball velocity along the field's width axis (uu/s)",
                ),
            ] {
                add(
                    format!("{stage}_{name}"),
                    DataType::F32,
                    true,
                    source(description),
                );
            }
            for role in ROLES {
                for (name, description) in [
                    (
                        "partner_ball_ray_alignment",
                        "Cosine between the car-to-ball and car-to-paired-teammate directions",
                    ),
                    (
                        "toward_partner_speed",
                        "Horizontal car velocity toward the paired teammate (uu/s, signed)",
                    ),
                    (
                        "partner_travel_line_distance",
                        "Horizontal perpendicular distance from the paired teammate to the line along the car's velocity (uu)",
                    ),
                    (
                        "nearest_other_teammate_distance",
                        "Horizontal distance from the car to the nearest active teammate outside the pair (uu)",
                    ),
                ] {
                    add(
                        format!("{stage}_{role}_{name}"),
                        DataType::F32,
                        true,
                        source(description),
                    );
                }
            }
        }
        if !stacking {
            for (name, description) in [
                (
                    "radial_contact_overlap",
                    "Whether projected radial contact windows intersect",
                ),
                (
                    "shared_vertical_contact_possible",
                    "Whether both vertical contact windows intersect the common radial window at the same time",
                ),
            ] {
                add(
                    format!("{stage}_{name}"),
                    DataType::Boolean,
                    true,
                    source(description),
                );
            }
            for (name, description) in [
                (
                    "radial_contact_overlap_s",
                    "Duration of projected common radial window (s); unbounded overlap is null",
                ),
                (
                    "shared_vertical_contact_overlap_s",
                    "Duration of the common radial and both vertical contact windows (s)",
                ),
            ] {
                add(
                    format!("{stage}_{name}"),
                    DataType::F32,
                    true,
                    source(description),
                );
            }
        }
    }
    for (name, description) in [
        (
            "pair_distance_min",
            format!("Minimum {dimension} pair distance (uu)"),
        ),
        (
            "pair_distance_mean",
            format!("Time-weighted mean {dimension} pair distance (uu)"),
        ),
        (
            "pair_closest_time_s",
            format!("Elapsed time to minimum {dimension} pair distance (s)"),
        ),
    ] {
        add(
            name.into(),
            DataType::F32,
            true,
            format!("Native interval frames; {description}"),
        );
    }
    let specific = if stacking {
        STACK_INTERVAL
    } else {
        DOUBLE_INTERVAL
    };
    for (name, source) in INTERVAL.iter().chain(specific) {
        let scope = if name.contains("approach_start")
            || name.contains("approach_end")
            || name.contains("elevated_ascent")
            || name.contains("withdrawal")
        {
            "Native observations within the same live play"
        } else {
            "Native interval frames"
        };
        add(
            (*name).into(),
            DataType::F32,
            true,
            format!("{scope}; {source}"),
        );
    }
    if stacking {
        for role in ROLES {
            for (name, description) in [
                (
                    "pair_approach_start_s",
                    "Start of uninterrupted observed motion toward the paired teammate containing interval start, relative to interval start (s)",
                ),
                (
                    "pair_approach_displacement",
                    "Displacement from preceding pair approach onset to interval start projected toward the paired teammate at interval start (uu, signed)",
                ),
                (
                    "earlier_partner_path_distance",
                    "Minimum horizontal distance from the car at the marker to the paired teammate's earlier observed route, starting at the preceding uninterrupted convergence (uu)",
                ),
                (
                    "earlier_partner_path_lag_s",
                    "Time from the closest earlier position on the paired teammate's observed route to the marker (s)",
                ),
            ] {
                add(
                    format!("{role}_{name}"),
                    DataType::F32,
                    true,
                    format!("Native observations within the same live play; {description}"),
                );
            }
        }
        for (name, description) in [
            (
                "before_pair_route_alignment",
                "Cosine between the cars' net horizontal displacements in the preceding window",
            ),
            (
                "after_pair_route_alignment",
                "Cosine between the cars' net horizontal displacements in the following window",
            ),
            (
                "interval_pair_route_distance_mean",
                "Mean of both time-weighted horizontal distances to the closest observed position on the other car's interval route (uu)",
            ),
            (
                "after_pair_route_distance_mean",
                "Mean of both time-weighted horizontal distances to the closest observed position on the other car's following route (uu)",
            ),
            (
                "interval_pair_ball_goal_axis_lateral_gap_mean",
                "Time-weighted mean absolute horizontal separation perpendicular to the line from own goal-line midpoint to the ball (uu)",
            ),
            (
                "interval_pair_distance_change_rate",
                "Horizontal pair separation change from interval start to end divided by interval duration (uu/s, signed)",
            ),
            (
                "before_ball_pressure_margin_mean",
                "Time-weighted mean closest opponent ball distance minus closest teammate ball distance in the preceding window (uu, signed)",
            ),
            (
                "interval_ball_pressure_margin_mean",
                "Time-weighted mean closest opponent ball distance minus closest teammate ball distance during the interval (uu, signed)",
            ),
            (
                "ball_pressure_margin_change",
                "Following-window mean ball pressure margin minus preceding-window mean margin (uu, signed)",
            ),
            (
                "before_ball_goal_distance_change",
                "Change in ball distance to the own goal-line midpoint at floor height during the preceding window (uu, signed)",
            ),
            (
                "after_distinct_ball_goal_roles_fraction",
                "Time-weighted fraction of the following window in which different paired cars are closer to the ball and own goal-line midpoint",
            ),
            (
                "after_ball_role_exchange_fraction",
                "Time-weighted fraction of the following window in which the other paired car is closer to the ball than the car closest at the marker",
            ),
        ] {
            add(
                name.into(),
                DataType::F32,
                true,
                format!("Native coverage windows within the same live play; {description}"),
            );
        }
        for role in ROLES {
            for (name, description) in [
                (
                    "prior_route_distance_ratio",
                    "Time-weighted mean horizontal distance from the car to the paired teammate's closest current or earlier route position, divided by mean simultaneous horizontal separation",
                ),
                (
                    "prior_route_lag_s",
                    "Time-weighted mean elapsed time to the paired teammate's closest current or earlier route position (s)",
                ),
            ] {
                add(
                    format!("{role}_{name}"),
                    DataType::F32,
                    true,
                    format!(
                        "Native interval frames and preceding coverage window within the same live play; {description}"
                    ),
                );
            }
        }
    }
    if !stacking {
        add("subject_withdrew_first".into(), DataType::Boolean, true, "Native approach end observations within the same live play; true when subject ends the shared approach before teammate, false for the converse, null if neither withdraws earlier or a boundary is unavailable".into());
    }
    result
}
