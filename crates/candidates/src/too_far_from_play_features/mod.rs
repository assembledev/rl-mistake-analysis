//! Native interval measurements for separation from the play.

mod schema;

pub use crate::feature_contract::{FeatureSampling, Measurement, ReplayAnalysis, SamplingMethod};
pub use schema::definitions;

use crate::annotations::{AnnotationDataset, IncidentAnchor};
use crate::feature_context::{Context, boost_percent, possession_state, tag};
use crate::feature_contract::{self, ContextFeatures};
use crate::feature_input::{Body, Event};
use crate::feature_measurements::{
    possession_durations, team_basis, time_weighted_mean, velocity_toward,
};
use crate::feature_values::{FeatureDefinition, Values};
use crate::live_play::{LivePlayContext, Player};
use crate::too_far_from_play::Evidence;
use crate::{Candidate, CandidateBatch, MistakeKind};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashSet};

pub const SCHEMA: &str = "too_far_from_play.context.v1";
pub type FeatureBatch = feature_contract::FeatureBatch<FeatureRow>;

#[derive(Debug, Serialize)]
pub struct FeatureRow {
    #[serde(skip)]
    identity: String,
    pub frame: usize,
    pub end_frame: usize,
    pub raw_time: f64,
    pub player_id: Value,
    pub source_event_ids: Vec<String>,
    pub samples: Samples,
    pub features: BTreeMap<String, Option<Measurement>>,
}

#[derive(Debug, Serialize)]
pub struct Samples {
    pub start_frame: usize,
    pub start_time: f64,
    pub end_frame: usize,
    pub end_time: f64,
    pub play_start_frame: usize,
    pub play_end_frame: usize,
    pub outcome_end_frame: usize,
}

impl ContextFeatures for FeatureRow {
    fn key(&self) -> (&str, &Value) {
        (&self.identity, &self.player_id)
    }

    fn features(&self) -> &BTreeMap<String, Option<Measurement>> {
        &self.features
    }

    fn validate_candidate(&self, candidate: &Candidate) -> Result<(), String> {
        let e: Evidence = serde_json::from_value(candidate.evidence.clone())
            .map_err(|error| error.to_string())?;
        if self.identity != feature_contract::context_key(candidate)?
            || self.frame != e.start_frame
            || self.end_frame != e.end_frame
            || self.raw_time != candidate.raw_time
            || self.player_id != candidate.player_id
            || self.source_event_ids != candidate.source_event_ids
            || self.samples.start_frame != e.start_frame
            || self.samples.end_frame != e.end_frame
            || self.samples.start_time != e.start_time
            || self.samples.end_time != e.end_time
            || self.samples.play_start_frame != e.play_start_frame
            || self.samples.play_end_frame != e.play_end_frame
        {
            return Err("too_far_from_play context does not match its candidate interval".into());
        }
        Ok(())
    }
}

pub fn extract(
    analysis: &ReplayAnalysis,
    sampling: FeatureSampling,
    subject: Option<&Value>,
) -> Result<(CandidateBatch, FeatureBatch), String> {
    let mut batch = MistakeKind::TooFarFromPlay.candidates_from_analysis(analysis)?;
    if let Some(subject) = subject {
        batch
            .candidates
            .retain(|candidate| &candidate.player_id == subject);
    }
    let features = extract_for_candidates(analysis, sampling, &batch)?;
    Ok((batch, features))
}

pub fn extract_for_annotations(
    analysis: &ReplayAnalysis,
    sampling: FeatureSampling,
    annotations: &AnnotationDataset,
) -> Result<FeatureBatch, String> {
    annotations.validate()?;
    let kind = MistakeKind::TooFarFromPlay;
    let candidates: Vec<_> = annotations
        .annotations
        .iter()
        .filter_map(|annotation| {
            if annotation.replay_sha256 != analysis.replay_sha256 {
                return None;
            }
            let IncidentAnchor::TooFarFromPlay { frame, .. } = annotation.incident else {
                return None;
            };
            Some(Candidate {
                kind: kind.name().into(),
                frame,
                raw_time: annotation.raw_time,
                player_id: annotation.player_id.clone(),
                source_event_ids: annotation.source_event_ids.clone(),
                evidence: annotation.evidence.clone(),
                features: Vec::new(),
            })
        })
        .collect();
    if candidates.is_empty() {
        return Err("no too_far_from_play annotations for the recording".into());
    }
    let batch = CandidateBatch {
        kind: kind.name().into(),
        input_schema: kind.schema().into(),
        feature_names: Vec::new(),
        engine_revision: analysis.revision.clone(),
        replay_sha256: analysis.replay_sha256.clone(),
        sampling: None,
        feature_definitions: Vec::new(),
        candidates,
    };
    extract_for_candidates(analysis, sampling, &batch)
}

pub fn extract_for_candidates(
    analysis: &ReplayAnalysis,
    sampling: FeatureSampling,
    candidates: &CandidateBatch,
) -> Result<FeatureBatch, String> {
    sampling.validate(SamplingMethod::NativeIntervalBoundaries)?;
    candidates.validate()?;
    if candidates.kind != MistakeKind::TooFarFromPlay.name()
        || candidates.replay_sha256 != analysis.replay_sha256
    {
        return Err("too_far_from_play requires matching native interval candidates".into());
    }
    let context = Context::new(
        analysis,
        &[
            "player_activity",
            "goal_context",
            "touch",
            "possession",
            "boost_pickups",
        ],
    )?;
    let live = LivePlayContext::new(&context)?;
    let feature_definitions = definitions();
    let rows = candidates
        .candidates
        .iter()
        .map(|candidate| row(&context, &live, candidate, &feature_definitions))
        .collect::<Result<Vec<_>, String>>()?;
    Ok(FeatureBatch {
        input_schema: SCHEMA,
        engine_revision: analysis.revision.clone(),
        replay_sha256: analysis.replay_sha256.clone(),
        sampling,
        feature_definitions,
        rows,
    })
}

struct FrameMeasures {
    separation: f64,
    ballward_speed: Option<f64>,
    goal_side: f64,
    nearest_teammate: Option<f64>,
    nearest_opponent: Option<f64>,
    active_teammates: f64,
    goal_side_teammates: f64,
}

fn observe<'a>(
    live: &LivePlayContext<'a>,
    subject: &Player<'a>,
    car: &Body,
    ball: &Body,
    frame: usize,
    time: f64,
    sources: &mut BTreeSet<&'a str>,
) -> Result<FrameMeasures, String> {
    let basis = team_basis(subject.team);
    let goal_side = |body: &Body| body.location.subtract(ball.location).dot(basis) < 0.0;
    let mut measures = FrameMeasures {
        separation: car.location.subtract(ball.location).length(),
        ballward_speed: velocity_toward(car, ball),
        goal_side: f64::from(u8::from(goal_side(car))),
        nearest_teammate: None,
        nearest_opponent: None,
        active_teammates: 0.0,
        goal_side_teammates: 0.0,
    };
    for player in &live.players {
        let observation = player
            .observation(frame, time)
            .ok_or("unobserved native activity or geometry inside reviewed interval")?;
        sources.insert(observation.activity_id);
        if player.id == subject.id {
            if observation.body.is_none() {
                return Err("subject is unavailable inside reviewed interval".into());
            }
            continue;
        }
        let Some(body) = observation.body else {
            continue;
        };
        let distance = body.location.subtract(ball.location).length();
        if !distance.is_finite() {
            return Err("nonfinite native car-ball distance".into());
        }
        let nearest = if player.team == subject.team {
            measures.active_teammates += 1.0;
            measures.goal_side_teammates += f64::from(u8::from(goal_side(body)));
            &mut measures.nearest_teammate
        } else {
            &mut measures.nearest_opponent
        };
        *nearest = Some(nearest.map_or(distance, |old| old.min(distance)));
    }
    Ok(measures)
}

fn row(
    context: &Context<'_>,
    live: &LivePlayContext<'_>,
    candidate: &Candidate,
    definitions: &[FeatureDefinition],
) -> Result<FeatureRow, String> {
    let e: Evidence =
        serde_json::from_value(candidate.evidence.clone()).map_err(|error| error.to_string())?;
    let native = &context.analysis.outputs.replay_data.frame_data;
    let times = &native.metadata_frames;
    let subject = live
        .players
        .iter()
        .find(|player| player.id == &e.player)
        .ok_or("reviewed player is absent from native roster")?;
    if subject.team != e.is_team_0
        || !live
            .plays
            .iter()
            .any(|play| play.first == e.play_start_frame && play.end == e.play_end_frame)
        || times
            .get(e.start_frame)
            .is_none_or(|frame| frame.time != e.start_time)
        || times
            .get(e.end_frame)
            .is_none_or(|frame| frame.time != e.end_time)
    {
        return Err("reviewed interval disagrees with native play, roster or times".into());
    }

    let mut sources = BTreeSet::new();
    let mut measures = Vec::new();
    for (frame, metadata) in times
        .iter()
        .enumerate()
        .take(e.end_frame + 1)
        .skip(e.start_frame)
    {
        let car = subject.frames.frames[frame]
            .body()
            .ok_or("missing reviewed subject body")?;
        let ball = context
            .ball(Some(frame))
            .ok_or("missing ball inside reviewed interval")?;
        measures.push(observe(
            live,
            subject,
            car,
            ball,
            frame,
            metadata.time,
            &mut sources,
        )?);
    }
    if sources
        != candidate
            .source_event_ids
            .iter()
            .map(String::as_str)
            .collect()
    {
        return Err("reviewed interval disagrees with native activity sources".into());
    }
    let opening_car = subject.frames.frames[e.start_frame].body().unwrap();
    let closing_car = subject.frames.frames[e.end_frame].body().unwrap();
    let opening_ball = context.ball(Some(e.start_frame)).unwrap();
    let closing_ball = context.ball(Some(e.end_frame)).unwrap();
    let relative = opening_car.location.subtract(opening_ball.location);
    let basis = Some(team_basis(subject.team));
    let duration = e.end_time - e.start_time;
    let mut values = Values::default();
    values.float("duration_s", Some(duration))?;
    values.float(
        "play_age_s",
        Some(e.start_time - times[e.play_start_frame].time),
    )?;
    values.vector("opening_ball_position", Some(opening_ball.location), basis)?;
    values.vector("opening_subject_relative_ball", Some(relative), basis)?;
    values.vector("opening_ball_velocity", opening_ball.linear_velocity, basis)?;
    values.vector(
        "relative_position_change",
        Some(
            closing_car
                .location
                .subtract(closing_ball.location)
                .subtract(relative),
        ),
        basis,
    )?;
    let heading = opening_car.rotation.forward()?;
    values.float(
        "opening_heading_ball_alignment",
        opening_ball
            .location
            .subtract(opening_car.location)
            .unit()
            .map(|direction| heading.dot(direction).clamp(-1.0, 1.0)),
    )?;

    for (name, measurement) in [
        (
            "subject_ball_distance_mean",
            (|m: &FrameMeasures| Some(m.separation)) as fn(&FrameMeasures) -> Option<f64>,
        ),
        ("subject_ballward_speed_mean", |m| m.ballward_speed),
        ("subject_goal_side_fraction", |m| Some(m.goal_side)),
        ("closest_teammate_ball_distance_mean", |m| {
            m.nearest_teammate
        }),
        ("closest_opponent_ball_distance_mean", |m| {
            m.nearest_opponent
        }),
        ("active_teammate_count_mean", |m| Some(m.active_teammates)),
        ("goal_side_teammate_count_mean", |m| {
            Some(m.goal_side_teammates)
        }),
    ] {
        let mean = if e.start_frame == e.end_frame {
            measurement(&measures[0])
        } else {
            time_weighted_mean(times, Some((e.start_frame, e.end_frame)), |frame| {
                measurement(&measures[frame - e.start_frame])
            })
        };
        values.float(name, mean)?;
    }
    boost_features(context, &e, &mut values)?;
    let possession = if duration == 0.0 {
        context
            .state("possession", None, e.start_time)?
            .map(|state| possession_state(state, subject.team))
            .transpose()?
            .map(|state| {
                [
                    f64::from(u8::from(state == "own_team")),
                    f64::from(u8::from(state == "opponent")),
                ]
            })
    } else {
        possession_durations(context, e.start_time, e.end_time, subject.team)?
            .map(|durations| [durations[0] / duration, durations[1] / duration])
    };
    values.float("own_possession_fraction", possession.map(|p| p[0]))?;
    values.float("opponent_possession_fraction", possession.map(|p| p[1]))?;
    let outcome_end_frame = outcome_features(context, &e, &mut values)?;
    values.validate(definitions)?;
    let row = FeatureRow {
        identity: feature_contract::context_key(candidate)?,
        frame: e.start_frame,
        end_frame: e.end_frame,
        raw_time: e.start_time,
        player_id: e.player,
        source_event_ids: candidate.source_event_ids.clone(),
        samples: Samples {
            start_frame: e.start_frame,
            start_time: e.start_time,
            end_frame: e.end_frame,
            end_time: e.end_time,
            play_start_frame: e.play_start_frame,
            play_end_frame: e.play_end_frame,
            outcome_end_frame,
        },
        features: values.0,
    };
    row.validate_candidate(candidate)?;
    Ok(row)
}

fn boost_features(context: &Context<'_>, e: &Evidence, values: &mut Values) -> Result<(), String> {
    values.float(
        "opening_boost_pct",
        context.boost_before(&e.player, Some(e.start_frame))?,
    )?;
    let mut collected = 0.0;
    for event in context.events("boost_pickups") {
        if event.participant("player_id")? != &e.player {
            continue;
        }
        let frame = event.frame("frame")?;
        if frame > e.start_frame && frame <= e.end_frame {
            if event.number("time")?
                != context
                    .analysis
                    .outputs
                    .replay_data
                    .frame_data
                    .metadata_frames[frame]
                    .time
            {
                return Err("native boost pickup time disagrees with its frame".into());
            }
            let gain = event.number("collected_amount")?;
            if !(0.0..=f64::from(subtr_actor::BOOST_MAX_AMOUNT)).contains(&gain) {
                return Err("invalid native boost pickup amount".into());
            }
            collected += boost_percent(gain);
        }
    }
    values.float("boost_collected_pct", Some(collected))?;
    values.float(
        "boost_used_pct",
        context
            .boost_used_between(&e.player, e.start_frame, e.end_frame)?
            .map(boost_percent),
    )?;
    Ok(())
}

fn count(values: &mut Values, name: &str, ids: &HashSet<u64>) -> Result<(), String> {
    values.0.insert(
        name.into(),
        Some(Measurement::Count(
            u32::try_from(ids.len()).map_err(|error| error.to_string())?,
        )),
    );
    Ok(())
}

fn outcome_features(
    context: &Context<'_>,
    e: &Evidence,
    values: &mut Values,
) -> Result<usize, String> {
    let times = &context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames;
    let mut previous = None::<usize>;
    let mut next = None::<usize>;
    let mut touches = Vec::<(&Event, usize)>::new();
    for event in context.events("touch") {
        let frame = event.frame("frame")?;
        if !(e.play_start_frame..=e.play_end_frame).contains(&frame) {
            continue;
        }
        if event.number("time")? != times[frame].time {
            return Err("native touch time disagrees with its frame".into());
        }
        if event.participant("player")? == &e.player {
            if frame < e.start_frame {
                previous = Some(previous.map_or(frame, |old| old.max(frame)));
            } else if frame > e.end_frame {
                next = Some(next.map_or(frame, |old| old.min(frame)));
            }
        }
        touches.push((event, frame));
    }
    let outcome_end = next.unwrap_or(e.play_end_frame);
    values.float(
        "previous_subject_touch_age_s",
        previous.map(|frame| e.start_time - times[frame].time),
    )?;
    values.float(
        "next_subject_touch_delay_s",
        next.map(|frame| times[frame].time - e.end_time),
    )?;
    let mut counts = [HashSet::new(), HashSet::new()];
    let mut shots = [HashSet::new(), HashSet::new()];
    for (event, frame) in touches {
        if frame < e.start_frame || frame > outcome_end {
            continue;
        }
        let id = event
            .field("touch_id")?
            .as_u64()
            .ok_or("missing native touch ID")?;
        let own = event.boolean("is_team_0")? == e.is_team_0;
        if frame <= e.end_frame && event.participant("player")? != &e.player {
            counts[usize::from(!own)].insert(id);
        }
        if tag(event, "action")? == Some("shot") && next.is_none_or(|next| frame < next) {
            shots[usize::from(!own)].insert(id);
        }
    }
    for (name, ids) in ["teammate_touch_count", "opponent_touch_count"]
        .into_iter()
        .zip(&counts)
    {
        count(values, name, ids)?;
    }
    for (name, ids) in ["own_shot_count", "opponent_shot_count"]
        .into_iter()
        .zip(&shots)
    {
        count(values, name, ids)?;
    }
    let goal = context.next(
        "goal_context",
        "time",
        e.start_time,
        times[outcome_end].time,
        None,
    )?;
    if let Some(goal) = goal {
        let frame = goal.frame("frame")?;
        if !(e.start_frame..=outcome_end).contains(&frame)
            || times[frame].time != goal.number("time")?
        {
            return Err("native goal disagrees with its outcome frame".into());
        }
    }
    let difference = match goal {
        Some(goal) if goal.boolean("scoring_team_is_team_0")? == e.is_team_0 => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };
    values.float("goal_difference", Some(difference))?;
    values.float(
        "goal_delay_s",
        goal.map(|goal| goal.number("time").map(|time| time - e.start_time))
            .transpose()?,
    )?;
    Ok(outcome_end)
}
