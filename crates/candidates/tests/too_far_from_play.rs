use rl_mistake_analysis_candidates::{
    CandidateBatch, MistakeKind, feature_contract::ReplayAnalysis,
};
use serde_json::{Value, json};

fn player(name: &str) -> Value {
    json!({"Epic": name})
}

fn body(x: f64, y: f64) -> Value {
    json!({"Data": {"dodge_active": false, "rigid_body": {
        "location": {"x": x, "y": y, "z": 0.},
        "linear_velocity": null,
        "rotation": {"x": 0., "y": 0., "z": 0., "w": 1.}
    }}})
}

fn activity(name: &str, start: f64, end: f64, state: &str) -> Value {
    json!({"meta": {"id": format!("{name}:{start}"), "stream": "player_activity"}, "payload": {
        "kind": "player_activity", "payload": {"player": player(name), "time": start, "end_time": end, "state": state}
    }})
}

fn fixture() -> Value {
    let team_zero = ["blue_one", "blue_two", "blue_three"];
    let team_one = ["orange_one", "orange_two", "orange_three"];
    let roster = |team: &[&str]| {
        team.iter()
            .map(|name| json!({"remote_id": player(name)}))
            .collect::<Vec<_>>()
    };
    let geometry = [
        (-1000., -4000.),
        (1000., -4500.),
        (-500., 3800.),
        (500., 3500.),
        (1000., 4000.),
        (-1000., 4200.),
    ];
    let names = team_zero.iter().chain(team_one.iter());
    json!({
        "name": "subtr-actor", "schema_version": 1, "status": "ok", "revision": "supplier", "replay_sha256": "a".repeat(64),
        "outputs": {
            "events": {
                "replay_meta": {"team_zero": roster(&team_zero), "team_one": roster(&team_one)},
                "accumulation_tracks": [],
                "events": {"events": names.clone().map(|name| activity(name, -1., 5., "tracked")).collect::<Vec<_>>()}
            },
            "replay_data": {"boost_pad_events": [], "boost_pads": [], "frame_data": {
                "metadata_frames": (0..=5).map(|frame| json!({"time": frame as f64})).collect::<Vec<_>>(),
                "ball_data": {"frames": vec![body(0., 4000.); 6]},
                "players": names.zip(geometry).map(|(name, (x, y))| json!([player(name), {"frames": vec![body(x, y); 6]}])).collect::<Vec<_>>()
            }}
        }
    })
}

fn select(document: Value) -> CandidateBatch {
    let analysis: ReplayAnalysis = serde_json::from_value(document).unwrap();
    MistakeKind::TooFarFromPlay
        .candidates_from_analysis(&analysis)
        .unwrap()
}

fn event_rows(document: &mut Value) -> &mut Vec<Value> {
    document["outputs"]["events"]["events"]["events"]
        .as_array_mut()
        .unwrap()
}

fn frames(document: &mut Value, index: usize) -> &mut Vec<Value> {
    document["outputs"]["replay_data"]["frame_data"]["players"][index][1]["frames"]
        .as_array_mut()
        .unwrap()
}

#[test]
fn multiple_teammates_are_independently_eligible_in_attack_and_defense() {
    let mut document = fixture();
    let attack = select(document.clone());
    assert_eq!(attack.candidates.len(), 2);
    for (candidate, (name, closer_count)) in attack
        .candidates
        .iter()
        .zip([("blue_one", 4), ("blue_two", 5)])
    {
        assert_eq!(candidate.player_id, player(name));
        assert_eq!(candidate.frame, 0);
        assert_eq!(candidate.evidence["end_frame"], 5);
        assert_eq!(
            candidate.evidence["opening"]["closer_players"]
                .as_array()
                .unwrap()
                .len(),
            closer_count
        );
        assert!(candidate.features.is_empty());
    }
    // The opposing end can be the nearer goal while the ball is in the team's own half.
    for index in 0..6 {
        for frame in frames(&mut document, index) {
            let y = frame["Data"]["rigid_body"]["location"]["y"]
                .as_f64()
                .unwrap();
            frame["Data"]["rigid_body"]["location"]["y"] = json!(-y);
        }
    }
    document["outputs"]["replay_data"]["frame_data"]["ball_data"]["frames"] =
        json!(vec![body(0., -4000.); 6]);
    let defense = select(document);
    assert_eq!(defense.candidates.len(), 2);
    assert_eq!(defense.candidates[0].player_id, player("blue_one"));
    assert_eq!(defense.candidates[1].player_id, player("blue_two"));
}

#[test]
fn missing_geometry_interrupts_intervals_and_permanent_absence_does_not() {
    let mut document = fixture();
    frames(&mut document, 5)[2] = json!("Empty");
    let batch = select(document);
    let subject: Vec<_> = batch
        .candidates
        .iter()
        .filter(|candidate| candidate.player_id == player("blue_one"))
        .map(|candidate| {
            (
                candidate.frame,
                candidate.evidence["end_frame"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(subject, [(0, 1), (3, 5)]);

    let mut document = fixture();
    event_rows(&mut document)[5]["payload"]["payload"]["end_time"] = json!(1.);
    for frame in &mut frames(&mut document, 5)[2..] {
        *frame = json!("Empty");
    }
    let batch = select(document);
    let subject: Vec<_> = batch
        .candidates
        .iter()
        .filter(|candidate| candidate.player_id == player("blue_one"))
        .map(|candidate| {
            (
                candidate.frame,
                candidate.evidence["end_frame"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(subject, [(0, 5)]);

    // A later native body means that the intervening absent state is unresolved.
    let mut document = fixture();
    event_rows(&mut document)[5]["payload"]["payload"]["end_time"] = json!(1.);
    event_rows(&mut document).push(activity("orange_three", 3., 5., "tracked"));
    for frame in &mut frames(&mut document, 5)[2..4] {
        *frame = json!("Empty");
    }
    let batch = select(document);
    let subject: Vec<_> = batch
        .candidates
        .iter()
        .filter(|candidate| candidate.player_id == player("blue_one"))
        .map(|candidate| {
            (
                candidate.frame,
                candidate.evidence["end_frame"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(subject, [(0, 1), (4, 5)]);
}

#[test]
fn a_strict_majority_and_strict_goal_comparison_are_required() {
    let mut document = fixture();
    for index in 2..6 {
        *frames(&mut document, index) = vec![body(-1000., -4000.); 6];
    }
    let batch = select(document);
    assert!(
        !batch
            .candidates
            .iter()
            .any(|candidate| candidate.player_id == player("blue_one"))
    );
    assert!(
        batch
            .candidates
            .iter()
            .any(|candidate| candidate.player_id == player("blue_two"))
    );

    let mut document = fixture();
    *frames(&mut document, 0) = vec![body(0., 0.); 6];
    document["outputs"]["replay_data"]["frame_data"]["ball_data"]["frames"] =
        json!(vec![body(0., 5120.); 6]);
    let batch = select(document);
    assert!(
        !batch
            .candidates
            .iter()
            .any(|candidate| candidate.player_id == player("blue_one"))
    );
    assert!(
        batch
            .candidates
            .iter()
            .any(|candidate| candidate.player_id == player("blue_two"))
    );
}

#[test]
fn separate_play_segments_and_single_frame_intervals_have_distinct_anchors() {
    let mut document = fixture();
    for index in 0..6 {
        event_rows(&mut document)[index]["payload"]["payload"]["end_time"] = json!(0.);
        let name = [
            "blue_one",
            "blue_two",
            "blue_three",
            "orange_one",
            "orange_two",
            "orange_three",
        ][index];
        event_rows(&mut document).push(activity(name, 2., 5., "tracked"));
    }
    let batch = select(document);
    let subject: Vec<_> = batch
        .candidates
        .iter()
        .filter(|candidate| candidate.player_id == player("blue_one"))
        .collect();
    assert_eq!(subject.len(), 2);
    assert_eq!(
        (
            subject[0].frame,
            subject[0].evidence["end_frame"].as_u64().unwrap()
        ),
        (0, 0)
    );
    assert_eq!(
        (
            subject[1].frame,
            subject[1].evidence["end_frame"].as_u64().unwrap()
        ),
        (3, 5)
    );
    assert_ne!(subject[0].anchor().unwrap(), subject[1].anchor().unwrap());
}

#[test]
fn annotations_validate_the_exact_reviewed_interval() {
    use rl_mistake_analysis_candidates::annotations::AnnotationDataset;
    let batch = select(fixture());
    let candidate = &batch.candidates[0];
    let document = json!({
        "schema_version": 1,
        "replays": [{"sha256": batch.replay_sha256}],
        "annotations": [{
            "kind": candidate.kind,
            "replay_sha256": batch.replay_sha256,
            "frame": candidate.frame,
            "end_frame": candidate.evidence["end_frame"],
            "player_id": candidate.player_id,
            "raw_time": candidate.raw_time,
            "evidence": candidate.evidence,
            "source_event_ids": candidate.source_event_ids,
            "engine_revision": batch.engine_revision,
            "label": 1,
        }]
    });
    let dataset: AnnotationDataset = serde_json::from_value(document.clone()).unwrap();
    dataset.validate().unwrap();
    let mut invalid = document;
    invalid["annotations"][0]["end_frame"] = json!(4);
    let dataset: AnnotationDataset = serde_json::from_value(invalid).unwrap();
    assert!(dataset.validate().is_err());
}

#[test]
fn context_uses_exact_interval_geometry_boost_and_outcome() {
    use rl_mistake_analysis_candidates::{
        annotations::AnnotationDataset,
        too_far_from_play_features::{self, FeatureSampling, Measurement, SamplingMethod},
    };

    let mut document = fixture();
    let subject = player("blue_one");
    document["outputs"]["events"]["accumulation_tracks"] = json!([
        {"player_id": subject, "quantity": "boost_amount", "points": [{"frame": 0, "value": 51.0}]},
        {"player_id": subject, "quantity": "boost_used", "points": [{"frame": 0, "value": 0.0}, {"frame": 5, "value": 25.5}]}
    ]);
    for frame in frames(&mut document, 0) {
        frame["Data"]["rigid_body"]["linear_velocity"] = json!({"x": 0., "y": 100., "z": 0.});
    }
    frames(&mut document, 0)[5]["Data"]["rigid_body"]["location"]["y"] = json!(-3500.);
    event_rows(&mut document).extend([
        json!({"meta":{"id":"possession:0","stream":"possession"},"payload":{"kind":"possession","payload":{"time":-1.,"end_time":5.,"possession_state":"team_zero"}}}),
        json!({"meta":{"id":"boost:2","stream":"boost_pickups"},"payload":{"kind":"boost_pickup","payload":{"frame":2,"time":2.,"player_id":subject,"collected_amount":102.}}}),
        json!({"meta":{"id":"touch:3","stream":"touch"},"payload":{"kind":"touch","payload":{"frame":3,"time":3.,"touch_id":10,"player":player("blue_three"),"is_team_0":true,"tags":[{"group":"action","value":"shot"}]}}}),
        json!({"meta":{"id":"goal:5","stream":"goal_context"},"payload":{"kind":"goal_context","payload":{"frame":5,"time":5.,"scoring_team_is_team_0":true}}}),
    ]);
    let analysis: ReplayAnalysis = serde_json::from_value(document).unwrap();
    let sampling = FeatureSampling {
        method: SamplingMethod::NativeIntervalBoundaries,
    };
    let (candidates, batch) =
        too_far_from_play_features::extract(&analysis, sampling, Some(&subject)).unwrap();
    assert_eq!(batch.rows.len(), 1);
    let row = &batch.rows[0];
    let number = |name| match &row.features[name] {
        Some(Measurement::Float(value)) => *value,
        value => panic!("missing float measurement {name}: {value:?}"),
    };
    assert_eq!(number("duration_s"), 5.0);
    assert_eq!(number("opening_subject_relative_ball_toward"), -8000.0);
    assert_eq!(number("relative_position_change_toward"), 500.0);
    assert_eq!(number("opening_boost_pct"), 20.0);
    assert_eq!(number("boost_collected_pct"), 40.0);
    assert_eq!(number("boost_used_pct"), 10.0);
    assert_eq!(number("subject_goal_side_fraction"), 1.0);
    assert_eq!(number("own_possession_fraction"), 1.0);
    assert_eq!(number("goal_difference"), 1.0);
    assert_eq!(
        row.features["teammate_touch_count"],
        Some(Measurement::Count(1))
    );
    assert_eq!(row.features["own_shot_count"], Some(Measurement::Count(1)));
    assert_eq!(row.features["next_subject_touch_delay_s"], None);
    assert_eq!(row.samples.outcome_end_frame, 5);

    let candidate = &candidates.candidates[0];
    let annotations: AnnotationDataset = serde_json::from_value(json!({
        "schema_version": 1,
        "replays": [{"sha256": candidates.replay_sha256}],
        "annotations": [{
            "kind": candidate.kind, "replay_sha256": candidates.replay_sha256,
            "frame": candidate.frame, "end_frame": candidate.evidence["end_frame"],
            "player_id": candidate.player_id, "raw_time": candidate.raw_time,
            "evidence": candidate.evidence, "source_event_ids": candidate.source_event_ids,
            "engine_revision": "review-supplier", "label": 1
        }]
    }))
    .unwrap();
    let reviewed =
        too_far_from_play_features::extract_for_annotations(&analysis, sampling, &annotations)
            .unwrap();
    assert_eq!(reviewed.rows[0].features, row.features);
}

#[test]
fn single_frame_context_uses_the_observed_geometry() {
    use rl_mistake_analysis_candidates::too_far_from_play_features::{
        self, FeatureSampling, Measurement, SamplingMethod,
    };

    let mut document = fixture();
    let subject = player("blue_one");
    document["outputs"]["events"]["accumulation_tracks"] = json!([
        {"player_id": subject, "quantity": "boost_amount", "points": [{"frame": 0, "value": 0.0}]}
    ]);
    for frame in &mut frames(&mut document, 0)[1..] {
        *frame = body(0., 3900.);
    }
    let analysis: ReplayAnalysis = serde_json::from_value(document).unwrap();
    let (_, features) = too_far_from_play_features::extract(
        &analysis,
        FeatureSampling {
            method: SamplingMethod::NativeIntervalBoundaries,
        },
        Some(&subject),
    )
    .unwrap();
    assert_eq!(features.rows.len(), 1);
    let row = &features.rows[0];
    assert_eq!(row.frame, row.end_frame);
    assert_eq!(row.features["duration_s"], Some(Measurement::Float(0.0)));
    assert_eq!(
        row.features["subject_goal_side_fraction"],
        Some(Measurement::Float(1.0))
    );
    assert!(
        matches!(row.features["subject_ball_distance_mean"], Some(Measurement::Float(distance)) if distance > 8000.0)
    );
    assert_eq!(row.features["subject_ballward_speed_mean"], None);
}

#[test]
fn outcomes_stop_at_the_next_subject_touch_in_the_live_play() {
    use rl_mistake_analysis_candidates::too_far_from_play_features::{
        self, FeatureSampling, Measurement, SamplingMethod,
    };

    let mut document = fixture();
    let subject = player("blue_one");
    document["outputs"]["events"]["accumulation_tracks"] = json!([
        {"player_id": subject, "quantity": "boost_amount", "points": [{"frame": 0, "value": 0.0}]}
    ]);
    for frame in &mut frames(&mut document, 0)[3..] {
        *frame = body(0., 3900.);
    }
    event_rows(&mut document).extend([
        json!({"meta":{"id":"touch:3","stream":"touch"},"payload":{"kind":"touch","payload":{"frame":3,"time":3.,"touch_id":10,"player":subject,"is_team_0":true,"tags":[{"group":"action","value":"shot"}]}}}),
        json!({"meta":{"id":"touch:4","stream":"touch"},"payload":{"kind":"touch","payload":{"frame":4,"time":4.,"touch_id":11,"player":player("orange_one"),"is_team_0":false,"tags":[{"group":"action","value":"shot"}]}}}),
        json!({"meta":{"id":"goal:5","stream":"goal_context"},"payload":{"kind":"goal_context","payload":{"frame":5,"time":5.,"scoring_team_is_team_0":false}}}),
    ]);
    let analysis: ReplayAnalysis = serde_json::from_value(document).unwrap();
    let (_, features) = too_far_from_play_features::extract(
        &analysis,
        FeatureSampling {
            method: SamplingMethod::NativeIntervalBoundaries,
        },
        Some(&subject),
    )
    .unwrap();
    assert_eq!(features.rows.len(), 1);
    let row = &features.rows[0];
    assert_eq!(row.end_frame, 2);
    assert_eq!(row.samples.outcome_end_frame, 3);
    assert_eq!(
        row.features["next_subject_touch_delay_s"],
        Some(Measurement::Float(1.0))
    );
    assert_eq!(row.features["own_shot_count"], Some(Measurement::Count(0)));
    assert_eq!(
        row.features["opponent_shot_count"],
        Some(Measurement::Count(0))
    );
    assert_eq!(
        row.features["goal_difference"],
        Some(Measurement::Float(0.0))
    );
    assert_eq!(row.features["goal_delay_s"], None);
}
