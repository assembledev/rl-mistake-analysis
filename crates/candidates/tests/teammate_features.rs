use rl_mistake_analysis_candidates::MistakeKind;
use rl_mistake_analysis_candidates::teammate_features::{
    self, FeatureSampling, IntervalRequest, PairInterval, PairedFeatureKind, ReplayAnalysis,
    SamplingMethod,
};
use serde_json::{Value, json};

fn player(name: &str) -> Value {
    json!({"Epic": name})
}

fn body(x: f64, velocity: f64) -> Value {
    json!({"Data":{"dodge_active":false,"rigid_body":{
        "location":{"x":x,"y":0.0,"z":17.0},
        "linear_velocity":{"x":velocity,"y":0.0,"z":0.0},
        "rotation":{"x":0.0,"y":0.0,"z":0.0,"w":1.0}
    }}})
}

fn activity(name: &str) -> Value {
    json!({"meta":{"id":format!("activity:{name}"),"stream":"player_activity"},"payload":{
        "kind":"player_activity","payload":{"player":player(name),"time":-1.0,"end_time":5.0,"state":"tracked"}
    }})
}

fn fixture() -> Value {
    let roster = |name| json!({"remote_id":player(name),"car_hitbox_family":"Octane"});
    let boost_tracks = ["A", "B"].map(|name| json!({"player_id":player(name),"quantity":"boost_amount","points":[{"frame":0,"value":127.0}]}));
    json!({
        "name":"subtr-actor","schema_version":1,"status":"ok","revision":"supplier","replay_sha256":"a".repeat(64),
        "outputs":{
            "events":{
                "replay_meta":{"team_zero":[roster("A"),roster("B")],"team_one":[roster("O")]},
                "accumulation_tracks":boost_tracks,
                "events":{"events":[activity("A"),activity("B"),activity("O")]}
            },
            "replay_data":{"boost_pad_events":[],"boost_pads":[],"frame_data":{
                "metadata_frames":(0..=5).map(|t| json!({"time":t as f64})).collect::<Vec<_>>(),
                "ball_data":{"frames":vec![body(1000.0,0.0);6]},
                "players":[
                    [player("A"),json!({"frames":[body(100.0,100.0),body(200.0,100.0),body(300.0,100.0),body(200.0,-100.0),body(100.0,-100.0),body(0.0,-100.0)]})],
                    [player("B"),json!({"frames":[body(-300.0,150.0),body(-150.0,150.0),body(0.0,150.0),body(150.0,150.0),body(300.0,150.0),body(300.0,-150.0)]})],
                    [player("O"),json!({"frames":vec![body(2000.0,0.0);6]})]
                ]
            }}
        }
    })
}

fn request() -> IntervalRequest {
    let interval = PairInterval {
        start_frame: 1,
        frame: 2,
        end_frame: 3,
        start_time: 1.0,
        raw_time: 2.0,
        end_time: 3.0,
        player_id: player("A"),
        teammate_id: player("B"),
    };
    let reversed = PairInterval {
        player_id: player("B"),
        teammate_id: player("A"),
        ..interval.clone()
    };
    IntervalRequest {
        replay_sha256: "a".repeat(64),
        intervals: vec![interval, reversed],
    }
}

fn extract(
    kind: PairedFeatureKind,
    document: Value,
    request: &IntervalRequest,
) -> Result<Value, String> {
    let analysis: ReplayAnalysis = serde_json::from_value(document).unwrap();
    let result = teammate_features::extract(
        kind,
        &analysis,
        FeatureSampling {
            method: SamplingMethod::NativeIntervalBoundaries,
        },
        request,
    )?;
    Ok(serde_json::to_value(result).unwrap())
}

#[test]
fn shared_position_features_preserve_the_judged_player_and_elapsed_roles() {
    let result = extract(PairedFeatureKind::StackedTooClose, fixture(), &request()).unwrap();
    let a = &result["rows"][0]["features"];
    let b = &result["rows"][1]["features"];
    assert_eq!(a["marker_pair_relative_forward"], -300.0);
    assert_eq!(b["marker_pair_relative_forward"], 300.0);
    assert_eq!(a["subject_convergence_displacement"], -100.0);
    assert_eq!(b["subject_convergence_displacement"], 150.0);
    assert_eq!(a["pair_distance_min"], 50.0);
    assert_eq!(a["same_ballward_role_fraction"], 0.5);
    assert_eq!(a["both_ball_closing_fraction"], 0.5);
    assert_eq!(
        a["same_ballward_role_fraction"],
        b["same_ballward_role_fraction"]
    );
    assert_eq!(
        a["marker_nearest_other_teammate_ball_distance"],
        Value::Null
    );
}

#[test]
fn stacking_features_measure_view_direction_travel_and_earlier_route() {
    let result = extract(PairedFeatureKind::StackedTooClose, fixture(), &request()).unwrap();
    let a = &result["rows"][0]["features"];
    let b = &result["rows"][1]["features"];
    assert_eq!(a["marker_subject_partner_ball_ray_alignment"], -1.0);
    assert_eq!(b["marker_subject_partner_ball_ray_alignment"], 1.0);
    assert_eq!(a["marker_subject_toward_partner_speed"], -100.0);
    assert_eq!(b["marker_subject_toward_partner_speed"], 150.0);
    assert_eq!(a["marker_team_width"], 300.0);
    assert_eq!(b["marker_team_width"], 300.0);
    assert_eq!(a["marker_team_depth"], 0.0);
    assert_eq!(a["subject_pair_approach_start_s"], Value::Null);
    assert_eq!(b["subject_pair_approach_start_s"], -1.0);
    assert_eq!(b["subject_pair_approach_displacement"], 150.0);
    assert_eq!(a["subject_earlier_partner_path_distance"], 450.0);
    assert_eq!(b["subject_earlier_partner_path_distance"], 100.0);
    assert_eq!(a["subject_earlier_partner_path_lag_s"], 1.0);
    assert_eq!(b["subject_earlier_partner_path_lag_s"], 2.0);
    let double = extract(PairedFeatureKind::DoubleCommitting, fixture(), &request()).unwrap();
    assert!(
        double["rows"][0]["features"]
            .get("marker_team_width")
            .is_none()
    );
}

#[test]
fn stacking_coverage_measures_routes_pressure_and_role_changes() {
    let result = extract(PairedFeatureKind::StackedTooClose, fixture(), &request()).unwrap();
    let a = &result["rows"][0]["features"];
    let b = &result["rows"][1]["features"];
    for (name, expected) in [
        ("before_pair_route_alignment", 1.0),
        ("after_pair_route_alignment", -1.0),
        ("interval_pair_route_distance_mean", 150.0),
        ("after_pair_route_distance_mean", 81.25),
        ("interval_pair_distance_change_rate", -150.0),
        ("before_ball_pressure_margin_mean", 150.0),
        ("interval_ball_pressure_margin_mean", 250.0),
        ("ball_pressure_margin_change", 125.0),
        ("before_ball_goal_distance_change", 0.0),
        ("after_distinct_ball_goal_roles_fraction", 1.0),
        ("after_ball_role_exchange_fraction", 0.75),
    ] {
        assert_eq!(a[name], expected, "{name}");
        assert_eq!(a[name], b[name], "{name}");
    }
    let expected_lateral_gap = 250.0 * 5120.0 / 1000.0_f64.hypot(5120.0);
    assert!(
        (a["interval_pair_ball_goal_axis_lateral_gap_mean"]
            .as_f64()
            .unwrap()
            - expected_lateral_gap)
            .abs()
            < 0.001
    );
    assert_eq!(
        a["interval_pair_ball_goal_axis_lateral_gap_mean"],
        b["interval_pair_ball_goal_axis_lateral_gap_mean"]
    );
    assert_eq!(a["subject_prior_route_distance_ratio"], 1.0);
    assert_eq!(a["subject_prior_route_lag_s"], 0.0);
    assert_eq!(a["teammate_prior_route_distance_ratio"], 0.5);
    assert_eq!(a["teammate_prior_route_lag_s"], 2.0);
    assert_eq!(
        a["teammate_prior_route_distance_ratio"],
        b["subject_prior_route_distance_ratio"]
    );
    assert_eq!(
        a["teammate_prior_route_lag_s"],
        b["subject_prior_route_lag_s"]
    );
    let double = extract(PairedFeatureKind::DoubleCommitting, fixture(), &request()).unwrap();
    assert!(
        double["rows"][0]["features"]
            .get("before_pair_route_alignment")
            .is_none()
    );
}

#[test]
fn stacking_coverage_stops_at_play_boundaries_and_requires_observed_tracks() {
    let mut at_end = request();
    for interval in &mut at_end.intervals {
        interval.end_frame = 5;
        interval.end_time = 5.0;
    }
    let result = extract(PairedFeatureKind::StackedTooClose, fixture(), &at_end).unwrap();
    let a = &result["rows"][0]["features"];
    for name in [
        "after_pair_route_alignment",
        "after_pair_route_distance_mean",
        "ball_pressure_margin_change",
        "after_distinct_ball_goal_roles_fraction",
        "after_ball_role_exchange_fraction",
    ] {
        assert_eq!(a[name], Value::Null, "{name}");
    }
    assert_eq!(a["before_pair_route_alignment"], 1.0);

    let mut missing = fixture();
    missing["outputs"]["replay_data"]["frame_data"]["players"][1][1]["frames"][4] = json!("Empty");
    let result = extract(PairedFeatureKind::StackedTooClose, missing, &request()).unwrap();
    let a = &result["rows"][0]["features"];
    assert_eq!(a["after_pair_route_alignment"], Value::Null);
    assert_eq!(a["after_pair_route_distance_mean"], Value::Null);
    assert_eq!(a["ball_pressure_margin_change"], Value::Null);
    assert_eq!(a["interval_pair_route_distance_mean"], 150.0);
}

#[test]
fn shared_challenge_features_measure_approach_order_and_withdrawal() {
    let result = extract(PairedFeatureKind::DoubleCommitting, fixture(), &request()).unwrap();
    let a = &result["rows"][0]["features"];
    let b = &result["rows"][1]["features"];
    assert_eq!(a["subject_approach_start_s"], -1.0);
    assert_eq!(a["subject_approach_end_s"], 2.0);
    assert_eq!(a["teammate_approach_end_s"], 4.0);
    assert_eq!(a["subject_withdrew_first"], true);
    assert_eq!(b["subject_withdrew_first"], false);
    assert_eq!(a["withdrawal_ball_distance_change"], 200.0);
    assert_eq!(b["withdrawal_ball_distance_change"], 200.0);
    assert_eq!(a["marker_radial_contact_overlap"], true);
    assert_eq!(a["subject_elevated_ascent_start_s"], Value::Null);
    assert_eq!(a["subject_elevated_fraction"], 0.0);
    assert_eq!(
        a["marker_subject_radial_contact_entry_s"],
        b["marker_teammate_radial_contact_entry_s"]
    );
}

#[test]
fn pair_vector_uses_subject_heading_and_kind_specific_distance() {
    let mut document = fixture();
    let partner = &mut document["outputs"]["replay_data"]["frame_data"]["players"][1][1]["frames"]
        [2]["Data"]["rigid_body"];
    partner["location"]["y"] = json!(400.0);
    partner["location"]["z"] = json!(137.0);
    partner["rotation"] = json!({"x":0.0,"y":0.0,"z":std::f64::consts::FRAC_1_SQRT_2,"w":std::f64::consts::FRAC_1_SQRT_2});
    for (kind, distance) in [
        (PairedFeatureKind::StackedTooClose, 500.0),
        (PairedFeatureKind::DoubleCommitting, 500.0_f64.hypot(120.0)),
    ] {
        let result = extract(kind, document.clone(), &request()).unwrap();
        let a = &result["rows"][0]["features"];
        let b = &result["rows"][1]["features"];
        assert_eq!(a["marker_pair_relative_forward"], -300.0);
        assert_eq!(a["marker_pair_relative_side"], 400.0);
        assert_eq!(a["marker_pair_relative_up"], 120.0);
        assert_eq!(b["marker_pair_relative_forward"], -400.0);
        assert_eq!(b["marker_pair_relative_side"], -300.0);
        assert_eq!(b["marker_pair_relative_up"], -120.0);
        assert!((a["marker_pair_distance"].as_f64().unwrap() - distance).abs() < 0.001);
        assert_eq!(a["marker_pair_distance"], b["marker_pair_distance"]);
        let ball_gap = if kind == PairedFeatureKind::StackedTooClose {
            1000.0_f64.hypot(400.0)
        } else {
            1000.0_f64.hypot(400.0).hypot(120.0)
        };
        assert!(
            (a["marker_approach_angle_cosine"].as_f64().unwrap() - 1000.0 / ball_gap).abs()
                < 0.000001
        );
        let expected_mean = (350.0 + 2.0 * distance + 50.0) / 4.0;
        assert!((a["pair_distance_mean"].as_f64().unwrap() - expected_mean).abs() < 0.001);
        assert!(
            (a["marker_pair_closing_speed"].as_f64().unwrap() - 15000.0 / distance).abs() < 0.001
        );
        if kind == PairedFeatureKind::StackedTooClose {
            assert!(
                (a["marker_relative_ball_gap"].as_f64().unwrap() - 500.0 / 700.0).abs() < 0.001
            );
            assert!(
                (a["marker_subject_pair_to_opponent_gap_ratio"]
                    .as_f64()
                    .unwrap()
                    - 500.0 / 1700.0)
                    .abs()
                    < 0.001
            );
        }
    }
}

#[test]
fn exact_identity_and_unavailable_motion_are_validated() {
    let mut invalid = request();
    invalid.intervals[0].raw_time = 2.5;
    assert!(extract(PairedFeatureKind::StackedTooClose, fixture(), &invalid).is_err());
    let mut invalid = request();
    invalid.intervals[0].teammate_id = player("O");
    assert!(extract(PairedFeatureKind::DoubleCommitting, fixture(), &invalid).is_err());
    let mut missing = fixture();
    missing["outputs"]["replay_data"]["frame_data"]["players"][1][1]["frames"][2]["Data"]["rigid_body"]
        ["linear_velocity"] = Value::Null;
    let result = extract(PairedFeatureKind::DoubleCommitting, missing, &request()).unwrap();
    let features = &result["rows"][0]["features"];
    assert_eq!(
        features["marker_teammate_radial_contact_possible"],
        Value::Null
    );
    assert_eq!(features["marker_radial_contact_overlap"], Value::Null);
    assert_eq!(features["both_ball_closing_fraction"], Value::Null);
    assert_eq!(features["marker_pair_distance"], 300.0);
}

#[test]
fn shared_challenge_selects_both_participants_with_exact_native_context() {
    let analysis: ReplayAnalysis = serde_json::from_value(fixture()).unwrap();
    let candidates = MistakeKind::DoubleCommitting
        .candidates_from_analysis(&analysis)
        .unwrap();
    assert_eq!(candidates.candidates.len(), 2);
    for candidate in &candidates.candidates {
        assert_eq!(candidate.frame, 2);
        assert_eq!(candidate.evidence["start_frame"], 0);
        assert_eq!(candidate.evidence["end_frame"], 2);
        assert_eq!(candidate.source_event_ids, ["activity:A", "activity:B"]);
        assert_ne!(candidate.player_id, candidate.evidence["teammate"]);
    }
    let features = teammate_features::extract_for_candidates(
        PairedFeatureKind::DoubleCommitting,
        &analysis,
        FeatureSampling {
            method: SamplingMethod::NativeIntervalBoundaries,
        },
        &candidates,
    )
    .unwrap();
    assert_eq!(features.rows.len(), 2);
    assert_eq!(
        features.rows[0].source_event_ids,
        candidates.candidates[0].source_event_ids
    );
    let mut aerial = fixture();
    for frame in aerial["outputs"]["replay_data"]["frame_data"]["ball_data"]["frames"]
        .as_array_mut()
        .unwrap()
    {
        frame["Data"]["rigid_body"]["location"]["z"] = json!(800.0);
    }
    let analysis: ReplayAnalysis = serde_json::from_value(aerial).unwrap();
    assert!(
        MistakeKind::DoubleCommitting
            .candidates_from_analysis(&analysis)
            .unwrap()
            .candidates
            .is_empty()
    );
}
