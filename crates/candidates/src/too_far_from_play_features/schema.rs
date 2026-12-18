use crate::feature_values::{DataType, FeatureDefinition};

pub fn definitions() -> Vec<FeatureDefinition> {
    let mut features = Vec::new();
    let mut add = |name: &str, data_type, nullable, source: &str| {
        features.push(FeatureDefinition {
            name: name.into(),
            data_type,
            nullable,
            source: source.into(),
        });
    };
    for name in ["duration_s", "play_age_s"] {
        add(
            name,
            DataType::F32,
            false,
            "Native metadata frames and live-play start",
        );
    }
    for (prefix, nullable, source) in [
        (
            "opening_ball_position",
            false,
            "Native opening ball position",
        ),
        (
            "opening_subject_relative_ball",
            false,
            "Native opening player position minus ball position",
        ),
        (
            "opening_ball_velocity",
            true,
            "Native opening ball linear velocity",
        ),
        (
            "relative_position_change",
            false,
            "Native closing minus opening player-to-ball displacement",
        ),
    ] {
        for axis in ["toward", "side", "up"] {
            add(&format!("{prefix}_{axis}"), DataType::F32, nullable, source);
        }
    }
    for (name, nullable, source) in [
        (
            "opening_heading_ball_alignment",
            true,
            "Native opening car rotation and ball position",
        ),
        (
            "subject_ball_distance_mean",
            true,
            "Native player and ball frames",
        ),
        (
            "subject_ballward_speed_mean",
            true,
            "Native player linear velocity and ball direction",
        ),
        (
            "subject_goal_side_fraction",
            true,
            "Native player and ball frames",
        ),
        (
            "closest_teammate_ball_distance_mean",
            true,
            "Native active teammate and ball frames",
        ),
        (
            "closest_opponent_ball_distance_mean",
            true,
            "Native active opponent and ball frames",
        ),
        (
            "active_teammate_count_mean",
            true,
            "Native player activity and car frames",
        ),
        (
            "goal_side_teammate_count_mean",
            true,
            "Native active teammate and ball frames",
        ),
        (
            "opening_boost_pct",
            true,
            "Native boost_amount accumulation track",
        ),
        (
            "boost_collected_pct",
            false,
            "Native boost_pickups collected_amount",
        ),
        (
            "boost_used_pct",
            true,
            "Native boost_used accumulation track",
        ),
        ("own_possession_fraction", true, "Native possession spans"),
        (
            "opponent_possession_fraction",
            true,
            "Native possession spans",
        ),
        (
            "previous_subject_touch_age_s",
            true,
            "Native touches within the same live play",
        ),
        (
            "next_subject_touch_delay_s",
            true,
            "Native touches within the same live play",
        ),
        (
            "goal_difference",
            false,
            "Native goal_context before subject reengagement",
        ),
        (
            "goal_delay_s",
            true,
            "Native goal_context before subject reengagement",
        ),
    ] {
        add(name, DataType::F32, nullable, source);
    }
    for (name, source) in [
        (
            "teammate_touch_count",
            "Native touches during the reviewed interval",
        ),
        (
            "opponent_touch_count",
            "Native touches during the reviewed interval",
        ),
        (
            "own_shot_count",
            "Native shot-tagged touches before subject reengagement",
        ),
        (
            "opponent_shot_count",
            "Native shot-tagged touches before subject reengagement",
        ),
    ] {
        add(name, DataType::U32, false, source);
    }
    features
}
