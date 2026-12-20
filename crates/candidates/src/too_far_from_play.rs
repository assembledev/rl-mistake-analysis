//! Relative separation from the play during live team play.

use crate::annotations::IncidentAnchor;
use crate::feature_context::Context;
use crate::feature_input::Vector;
use crate::live_play::{LivePlayContext, Play, Player};
use crate::{Candidate, feature_contract::ReplayAnalysis};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeSet, HashSet};
use subtr_actor::STANDARD_GOAL_LINE_Y;

pub const SCHEMA: &str = "too_far_from_play.candidates.v1";

struct ActiveCar {
    player: usize,
    ball_distance: f64,
    nearest_goal_distance: f64,
}

struct FrameObservation<'a> {
    cars: Vec<ActiveCar>,
    activity_ids: Vec<&'a str>,
}

#[derive(Serialize, Deserialize)]
struct Opening {
    ball_distance: f64,
    nearest_goal_distance: f64,
    active_other_players: Vec<Value>,
    closer_players: Vec<Value>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Evidence {
    pub(crate) start_frame: usize,
    pub(crate) end_frame: usize,
    pub(crate) start_time: f64,
    pub(crate) end_time: f64,
    pub(crate) player: Value,
    pub(crate) is_team_0: bool,
    pub(crate) play_start_frame: usize,
    pub(crate) play_end_frame: usize,
    opening: Opening,
}

struct Interval<'a> {
    start: usize,
    end: usize,
    opening: Opening,
    source_event_ids: BTreeSet<&'a str>,
}

fn observe<'a>(
    players: &[Player<'a>],
    frame: usize,
    time: f64,
    ball: Vector,
) -> Result<Option<FrameObservation<'a>>, String> {
    let mut observation = FrameObservation {
        cars: Vec::new(),
        activity_ids: Vec::new(),
    };
    for (index, player) in players.iter().enumerate() {
        let Some(car) = player.observation(frame, time) else {
            return Ok(None);
        };
        observation.activity_ids.push(car.activity_id);
        let Some(body) = car.body else {
            continue;
        };
        let ball_distance = body.location.horizontal_distance(ball);
        let nearest_goal_distance = body
            .location
            .x
            .hypot(body.location.y.abs() - f64::from(STANDARD_GOAL_LINE_Y));
        if !ball_distance.is_finite() || !nearest_goal_distance.is_finite() {
            return Err("nonfinite positioning geometry".into());
        }
        observation.cars.push(ActiveCar {
            player: index,
            ball_distance,
            nearest_goal_distance,
        });
    }
    Ok(Some(observation))
}

fn emit(
    result: &mut Vec<Candidate>,
    analysis: &ReplayAnalysis,
    player: &Player<'_>,
    play: &Play,
    interval: Interval<'_>,
) -> Result<(), String> {
    let metadata = &analysis.outputs.replay_data.frame_data.metadata_frames;
    let evidence = Evidence {
        start_frame: interval.start,
        end_frame: interval.end,
        start_time: metadata[interval.start].time,
        end_time: metadata[interval.end].time,
        player: player.id.clone(),
        is_team_0: player.team,
        play_start_frame: play.first,
        play_end_frame: play.end,
        opening: interval.opening,
    };
    result.push(Candidate {
        kind: "too_far_from_play".into(),
        source_event_ids: interval
            .source_event_ids
            .into_iter()
            .map(str::to_owned)
            .collect(),
        frame: interval.start as u64,
        raw_time: evidence.start_time,
        player_id: player.id.clone(),
        features: Vec::new(),
        evidence: serde_json::to_value(evidence).map_err(|error| error.to_string())?,
    });
    Ok(())
}

pub(crate) fn candidates(analysis: &ReplayAnalysis) -> Result<Vec<Candidate>, String> {
    let context = Context::new(analysis, &["player_activity", "goal_context"])?;
    let LivePlayContext { players, plays } = LivePlayContext::new(&context)?;
    let frames = &analysis.outputs.replay_data.frame_data;
    let has_teammate: Vec<_> = players
        .iter()
        .map(|player| {
            players
                .iter()
                .any(|other| other.team == player.team && other.id != player.id)
        })
        .collect();
    let mut result = Vec::new();
    for play in &plays {
        let mut open: Vec<Option<Interval<'_>>> = (0..players.len()).map(|_| None).collect();
        for frame in play.first..=play.end {
            let time = frames.metadata_frames[frame].time;
            let observation = match frames.ball_data.frames[frame].body() {
                Some(ball) => observe(&players, frame, time, ball.location)?,
                None => None,
            };
            let mut qualifying = vec![false; players.len()];
            if let Some(observation) = observation {
                for car in &observation.cars {
                    if !has_teammate[car.player] || car.nearest_goal_distance >= car.ball_distance {
                        continue;
                    }
                    let others: Vec<_> = observation
                        .cars
                        .iter()
                        .filter(|other| other.player != car.player)
                        .collect();
                    let closer: Vec<_> = others
                        .iter()
                        .filter(|other| other.ball_distance < car.ball_distance)
                        .collect();
                    if closer.len() <= others.len() - closer.len() {
                        continue;
                    }
                    qualifying[car.player] = true;
                    let interval = open[car.player].get_or_insert_with(|| Interval {
                        start: frame,
                        end: frame,
                        opening: Opening {
                            ball_distance: car.ball_distance,
                            nearest_goal_distance: car.nearest_goal_distance,
                            active_other_players: others
                                .iter()
                                .map(|other| players[other.player].id.clone())
                                .collect(),
                            closer_players: closer
                                .iter()
                                .map(|other| players[other.player].id.clone())
                                .collect(),
                        },
                        source_event_ids: BTreeSet::new(),
                    });
                    interval.end = frame;
                    interval
                        .source_event_ids
                        .extend(observation.activity_ids.iter().copied());
                }
            }
            for (index, interval) in open.iter_mut().enumerate() {
                if !qualifying[index]
                    && let Some(interval) = interval.take()
                {
                    emit(&mut result, analysis, &players[index], play, interval)?;
                }
            }
        }
        for (index, interval) in open.into_iter().enumerate() {
            if let Some(interval) = interval {
                emit(&mut result, analysis, &players[index], play, interval)?;
            }
        }
    }
    result.sort_by(|left, right| {
        left.frame
            .cmp(&right.frame)
            .then_with(|| left.player_id.to_string().cmp(&right.player_id.to_string()))
    });
    Ok(result)
}

pub(crate) fn anchor(candidate: &Candidate) -> Result<IncidentAnchor, String> {
    let evidence: Evidence = serde_json::from_value(candidate.evidence.clone())
        .map_err(|error| format!("invalid too_far_from_play evidence: {error}"))?;
    let opening = &evidence.opening;
    let active: HashSet<_> = opening
        .active_other_players
        .iter()
        .map(Value::to_string)
        .collect();
    let closer: HashSet<_> = opening
        .closer_players
        .iter()
        .map(Value::to_string)
        .collect();
    if evidence.start_frame as u64 != candidate.frame
        || evidence.start_time != candidate.raw_time
        || evidence.player != candidate.player_id
        || evidence.player.is_null()
        || evidence.play_start_frame > evidence.start_frame
        || evidence.end_frame < evidence.start_frame
        || evidence.end_frame > evidence.play_end_frame
        || !evidence.start_time.is_finite()
        || !evidence.end_time.is_finite()
        || evidence.end_time < evidence.start_time
        || !opening.ball_distance.is_finite()
        || !opening.nearest_goal_distance.is_finite()
        || opening.nearest_goal_distance < 0.0
        || opening.ball_distance <= opening.nearest_goal_distance
        || active.len() != opening.active_other_players.len()
        || closer.len() != opening.closer_players.len()
        || active.contains(&evidence.player.to_string())
        || opening.active_other_players.iter().any(Value::is_null)
        || !closer.is_subset(&active)
        || closer.len() <= active.len() - closer.len()
    {
        return Err("too_far_from_play interval does not agree with its candidate anchor".into());
    }
    Ok(IncidentAnchor::TooFarFromPlay {
        frame: evidence.start_frame as u64,
        end_frame: evidence.end_frame as u64,
    })
}
