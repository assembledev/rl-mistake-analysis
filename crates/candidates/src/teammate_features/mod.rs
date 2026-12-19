//! Player-specific native measurements for paired teammate intervals.

use crate::paired_geometry as geometry;
mod schema;
mod stacking;
mod stacking_coverage;
mod temporal;

pub use crate::feature_contract::{FeatureSampling, ReplayAnalysis, SamplingMethod};
pub use schema::definitions;

use crate::feature_context::Context;
use crate::feature_contract::{self, ContextFeatures};
use crate::feature_geometry::{goal_opening_distance, point_goal_opening_distance};
use crate::feature_input::{Body, Vector};
use crate::feature_measurements::{team_basis, velocity_toward};
use crate::feature_values::{FeatureDefinition, Measurement, Values};
use crate::live_play::{LivePlayContext, Player};
use crate::{Candidate, CandidateBatch};
use geometry::{ContactBounds, ContactWindow, closing, contact_bounds, cosine, planar, ratio};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use subtr_actor::STANDARD_GOAL_LINE_Y;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairedFeatureKind {
    StackedTooClose,
    DoubleCommitting,
}

impl PairedFeatureKind {
    pub fn parse(kind: &str) -> Result<Self, String> {
        match kind {
            "stacked_too_close" => Ok(Self::StackedTooClose),
            "double_committing" => Ok(Self::DoubleCommitting),
            _ => Err(format!("unknown teammate interval feature kind: {kind}")),
        }
    }

    pub fn schema(self) -> &'static str {
        match self {
            Self::StackedTooClose => "stacked_too_close.context.v1",
            Self::DoubleCommitting => "double_committing.context.v1",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::StackedTooClose => "stacked_too_close",
            Self::DoubleCommitting => "double_committing",
        }
    }

    fn pair_geometry(self, vector: Vector) -> Vector {
        match self {
            Self::StackedTooClose => planar(vector),
            Self::DoubleCommitting => vector,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairInterval {
    pub start_frame: usize,
    pub frame: usize,
    pub end_frame: usize,
    pub start_time: f64,
    pub raw_time: f64,
    pub end_time: f64,
    pub player_id: Value,
    pub teammate_id: Value,
}

#[derive(Deserialize)]
struct PairEvidence {
    start_frame: usize,
    end_frame: usize,
    start_time: f64,
    end_time: f64,
    player: Value,
    teammate: Value,
}

impl PairInterval {
    pub(crate) fn from_candidate(candidate: &Candidate) -> Result<Self, String> {
        let evidence: PairEvidence = serde_json::from_value(candidate.evidence.clone())
            .map_err(|error| error.to_string())?;
        let frame = usize::try_from(candidate.frame).map_err(|error| error.to_string())?;
        if evidence.player != candidate.player_id
            || evidence.player.is_null()
            || evidence.teammate.is_null()
            || evidence.player == evidence.teammate
            || evidence.start_frame >= evidence.end_frame
            || !(evidence.start_frame..=evidence.end_frame).contains(&frame)
            || !evidence.start_time.is_finite()
            || !evidence.end_time.is_finite()
            || evidence.start_time >= evidence.end_time
            || !candidate.raw_time.is_finite()
            || !(evidence.start_time..=evidence.end_time).contains(&candidate.raw_time)
        {
            return Err("invalid paired candidate identity or interval".into());
        }
        Ok(Self {
            start_frame: evidence.start_frame,
            frame,
            end_frame: evidence.end_frame,
            start_time: evidence.start_time,
            raw_time: candidate.raw_time,
            end_time: evidence.end_time,
            player_id: evidence.player,
            teammate_id: evidence.teammate,
        })
    }

    pub(crate) fn key(&self, kind: &str) -> Result<String, String> {
        serde_json::to_string(&(
            kind,
            self.start_frame,
            self.frame,
            self.end_frame,
            &self.teammate_id,
        ))
        .map_err(|error| error.to_string())
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalRequest {
    pub replay_sha256: String,
    pub intervals: Vec<PairInterval>,
}

#[derive(Debug, Serialize)]
pub struct FeatureRow {
    #[serde(skip)]
    identity: String,
    #[serde(flatten)]
    pub interval: PairInterval,
    pub source_event_ids: Vec<String>,
    pub samples: PairInterval,
    pub features: BTreeMap<String, Option<Measurement>>,
}

impl ContextFeatures for FeatureRow {
    fn key(&self) -> (&str, &Value) {
        (&self.identity, &self.interval.player_id)
    }
    fn features(&self) -> &BTreeMap<String, Option<Measurement>> {
        &self.features
    }
    fn validate_candidate(&self, candidate: &Candidate) -> Result<(), String> {
        if self.interval != PairInterval::from_candidate(candidate)?
            || self.identity != self.interval.key(&candidate.kind)?
            || self.source_event_ids != candidate.source_event_ids
        {
            return Err("paired features disagree with candidate identity or source events".into());
        }
        Ok(())
    }
}

pub type FeatureBatch = feature_contract::FeatureBatch<FeatureRow>;

pub fn extract_for_candidates(
    kind: PairedFeatureKind,
    analysis: &ReplayAnalysis,
    sampling: FeatureSampling,
    candidates: &CandidateBatch,
) -> Result<FeatureBatch, String> {
    candidates.validate()?;
    if candidates.kind != kind.name() || candidates.replay_sha256 != analysis.replay_sha256 {
        return Err("paired candidate batch does not identify this kind and replay".into());
    }
    let intervals = candidates
        .candidates
        .iter()
        .map(PairInterval::from_candidate)
        .collect::<Result<Vec<_>, _>>()?;
    let features = extract(
        kind,
        analysis,
        sampling,
        &IntervalRequest {
            replay_sha256: candidates.replay_sha256.clone(),
            intervals,
        },
    )?;
    for (row, candidate) in features.rows.iter().zip(&candidates.candidates) {
        row.validate_candidate(candidate)?;
    }
    Ok(features)
}

pub fn extract(
    kind: PairedFeatureKind,
    analysis: &ReplayAnalysis,
    sampling: FeatureSampling,
    request: &IntervalRequest,
) -> Result<FeatureBatch, String> {
    sampling.validate(SamplingMethod::NativeIntervalBoundaries)?;
    if request.replay_sha256 != analysis.replay_sha256 {
        return Err("paired intervals refer to a different replay recording".into());
    }
    let context = Context::new(analysis, &["player_activity", "goal_context"])?;
    let live = LivePlayContext::new(&context)?;
    let definitions = definitions(kind);
    let mut keys = HashSet::new();
    let mut rows = Vec::new();
    for interval in &request.intervals {
        let key = (
            interval.start_frame,
            interval.frame,
            interval.end_frame,
            interval.player_id.to_string(),
            interval.teammate_id.to_string(),
        );
        if !keys.insert(key) {
            return Err("duplicate paired participant interval".into());
        }
        rows.push(extract_row(kind, &context, &live, interval, &definitions)?);
    }
    Ok(FeatureBatch {
        input_schema: kind.schema(),
        engine_revision: analysis.revision.clone(),
        replay_sha256: analysis.replay_sha256.clone(),
        sampling,
        feature_definitions: definitions,
        rows,
    })
}

#[derive(Clone, Copy)]
struct Frame<'a> {
    cars: [Option<&'a Body>; 2],
    ball: Option<&'a Body>,
}

impl<'a> Frame<'a> {
    fn new(context: &Context<'a>, pair: [&Player<'a>; 2], frame: usize) -> Self {
        let time = context
            .analysis
            .outputs
            .replay_data
            .frame_data
            .metadata_frames[frame]
            .time;
        Self {
            cars: pair.map(|player| tracked_body(player, frame, time)),
            ball: context.ball(Some(frame)),
        }
    }

    fn pair_vector(self) -> Option<Vector> {
        Some(self.cars[1]?.location.subtract(self.cars[0]?.location))
    }

    fn pair_distance(self, kind: PairedFeatureKind) -> Option<f64> {
        Some(kind.pair_geometry(self.pair_vector()?).length())
    }

    fn pair_closing_speed(self, kind: PairedFeatureKind) -> Option<f64> {
        let relative_velocity = self.cars[0]?
            .linear_velocity?
            .subtract(self.cars[1]?.linear_velocity?);
        Some(
            kind.pair_geometry(relative_velocity)
                .dot(kind.pair_geometry(self.pair_vector()?).unit()?),
        )
    }

    fn ball_distance(self, role: usize) -> Option<f64> {
        Some(
            self.ball?
                .location
                .subtract(self.cars[role]?.location)
                .length(),
        )
    }

    fn relative_ball_gap(self) -> Option<f64> {
        let ball = self.ball?;
        let nearer = self
            .cars
            .map(|car| car.map(|car| ball.location.horizontal_distance(car.location)));
        ratio(
            self.pair_distance(PairedFeatureKind::StackedTooClose)?,
            nearer[0]?.min(nearer[1]?),
        )
    }

    fn velocity_alignment(self) -> Option<f64> {
        cosine(
            planar(self.cars[0]?.linear_velocity?),
            planar(self.cars[1]?.linear_velocity?),
        )
    }

    fn ballward(self, role: usize) -> Option<f64> {
        velocity_toward(self.cars[role]?, self.ball?)
    }

    fn planar_ballward(self, role: usize) -> Option<f64> {
        let car = self.cars[role]?;
        Some(
            planar(car.linear_velocity?).dot(
                self.ball?
                    .location
                    .subtract(car.location)
                    .horizontal_unit()?,
            ),
        )
    }

    fn approach(self, role: usize) -> Option<bool> {
        geometry::approach(self.cars[role]?, self.ball?)
    }
}

fn tracked_body<'a>(player: &Player<'a>, frame: usize, time: f64) -> Option<&'a Body> {
    (player.state(time) == Some("tracked"))
        .then(|| player.frames.frames[frame].body())
        .flatten()
}

fn nearest<'a>(
    live: &LivePlayContext<'a>,
    pair: [&Player<'a>; 2],
    frame: usize,
    time: f64,
    own_team: bool,
    mut measure: impl FnMut(&Body) -> Result<f64, String>,
) -> Result<Option<f64>, String> {
    let mut nearest: Option<f64> = None;
    for player in &live.players {
        if (player.team == pair[0].team) != own_team
            || pair.iter().any(|subject| subject.id == player.id)
        {
            continue;
        }
        if player.state(time) == Some("demolished") {
            continue;
        }
        let Some(body) = tracked_body(player, frame, time) else {
            return Ok(None);
        };
        let distance = measure(body)?;
        nearest = Some(nearest.map_or(distance, |value| value.min(distance)));
    }
    Ok(nearest)
}

fn horizontal_opponent_distance(
    live: &LivePlayContext<'_>,
    pair: [&Player<'_>; 2],
    frame: usize,
    time: f64,
    car: &Body,
) -> Result<Option<f64>, String> {
    nearest(live, pair, frame, time, false, |opponent| {
        Ok(opponent.location.horizontal_distance(car.location))
    })
}

#[derive(Clone, Copy)]
struct PairMeasurements<'a, 'replay> {
    context: &'a Context<'replay>,
    live: &'a LivePlayContext<'replay>,
    players: [&'a Player<'replay>; 2],
    bounds: [Option<ContactBounds>; 2],
}

fn stage_features(
    kind: PairedFeatureKind,
    values: &mut Values,
    measurements: PairMeasurements<'_, '_>,
    stage: &str,
    frame_index: usize,
) -> Result<(), String> {
    let PairMeasurements {
        context,
        live,
        players: pair,
        bounds,
    } = measurements;
    let frame = Frame::new(context, pair, frame_index);
    let time = context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames[frame_index]
        .time;
    let team = pair[0].team;
    let direction = team_basis(team);
    let own_goal = |body: &Body| point_goal_opening_distance(body.location, !team);
    let ball_gap = |body: &Body| {
        frame
            .ball
            .map(|ball| ball.location.subtract(body.location).length())
    };
    let mut put = |name: &str, value| values.float(&format!("{stage}_{name}"), value);
    put("pair_distance", frame.pair_distance(kind))?;
    put("pair_closing_speed", frame.pair_closing_speed(kind))?;
    let subject_heading = frame.cars[0]
        .map(|car| car.rotation.forward())
        .transpose()?;
    let relative = frame.pair_vector();
    let projection = subject_heading
        .and_then(Vector::horizontal_unit)
        .zip(relative)
        .map(|(heading, gap)| gap.project(heading));
    put("pair_relative_forward", projection.map(|p| p[0]))?;
    put("pair_relative_side", projection.map(|p| p[1]))?;
    put("pair_relative_up", relative.map(|gap| gap.z))?;
    put("planar_velocity_alignment", frame.velocity_alignment())?;
    put(
        "approach_angle_cosine",
        frame.cars[0]
            .zip(frame.cars[1])
            .zip(frame.ball)
            .and_then(|((a, b), ball)| {
                cosine(
                    kind.pair_geometry(ball.location.subtract(a.location)),
                    kind.pair_geometry(ball.location.subtract(b.location)),
                )
            }),
    )?;
    if kind == PairedFeatureKind::StackedTooClose {
        put("relative_ball_gap", frame.relative_ball_gap())?;
    }
    put("ball_height", frame.ball.map(|ball| ball.location.z))?;
    put(
        "ball_speed",
        frame
            .ball
            .and_then(|ball| ball.linear_velocity)
            .map(Vector::length),
    )?;
    put(
        "ball_own_goal_distance",
        frame
            .ball
            .map(|ball| goal_opening_distance(ball.location, !team))
            .transpose()?,
    )?;
    for (name, own_team) in [
        ("nearest_opponent_ball_distance", false),
        ("nearest_other_teammate_ball_distance", true),
    ] {
        let distance = if let Some(ball) = frame.ball {
            nearest(live, pair, frame_index, time, own_team, |body| {
                Ok(ball.location.subtract(body.location).length())
            })?
        } else {
            None
        };
        put(name, distance)?;
    }
    put(
        "nearest_other_teammate_own_goal_distance",
        nearest(live, pair, frame_index, time, true, own_goal)?,
    )?;
    let windows = std::array::from_fn::<_, 2, _>(|role| {
        ContactWindow::radial(
            frame.cars[role],
            frame.ball,
            bounds[role].map(|bounds| bounds.radius),
        )
    });
    let vertical = std::array::from_fn::<_, 2, _>(|role| {
        ContactWindow::vertical(
            frame.cars[role],
            frame.ball,
            bounds[role].map(|bounds| bounds.radius),
        )
    });
    let radial_common = windows[0].overlap(windows[1]);
    for (role, role_name) in schema::ROLES.iter().enumerate() {
        let car = frame.cars[role];
        let observations = car.zip(frame.ball);
        let mut put =
            |name: &str, value| values.float(&format!("{stage}_{role_name}_{name}"), value);
        put("ball_distance", car.and_then(ball_gap))?;
        put(
            "ball_height_difference",
            observations.map(|(car, ball)| ball.location.z - car.location.z),
        )?;
        put("ballward_speed", frame.ballward(role))?;
        put(
            "ball_closing_speed",
            observations.and_then(|(car, ball)| closing(car, ball)),
        )?;
        let heading = car.map(|car| car.rotation.forward()).transpose()?;
        put(
            "heading_ball_alignment",
            observations.zip(heading).and_then(|((car, ball), facing)| {
                cosine(facing, ball.location.subtract(car.location))
            }),
        )?;
        put(
            "speed",
            car.and_then(|car| car.linear_velocity).map(Vector::length),
        )?;
        put(
            "vertical_speed",
            car.and_then(|car| car.linear_velocity)
                .map(|velocity| velocity.z),
        )?;
        put(
            "ball_relative_depth",
            observations.map(|(car, ball)| car.location.subtract(ball.location).dot(direction)),
        )?;
        put("own_goal_distance", car.map(own_goal).transpose()?)?;
        put(
            "boost_pct",
            if car.is_some() {
                context.boost_before(pair[role].id, Some(frame_index))?
            } else {
                None
            },
        )?;
        if kind == PairedFeatureKind::StackedTooClose {
            let opponent = car
                .map(|car| horizontal_opponent_distance(live, pair, frame_index, time, car))
                .transpose()?
                .flatten();
            put(
                "pair_to_opponent_gap_ratio",
                frame
                    .pair_distance(kind)
                    .zip(opponent)
                    .and_then(|(gap, opponent)| ratio(gap, opponent)),
            )?;
        } else {
            let goal = Vector {
                x: 0.0,
                y: f64::from(STANDARD_GOAL_LINE_Y) * direction.y,
                z: 0.0,
            };
            put(
                "attack_alignment",
                observations.and_then(|(car, ball)| {
                    cosine(
                        planar(ball.location.subtract(car.location)),
                        planar(goal.subtract(ball.location)),
                    )
                }),
            )?;
            put("radial_contact_entry_s", windows[role].entry())?;
            put(
                "height_above_floor_envelope",
                car.zip(bounds[role])
                    .map(|(car, bound)| car.location.z - bound.floor_envelope),
            )?;
            values.boolean(
                &format!("{stage}_{role_name}_radial_contact_possible"),
                windows[role].possible(),
            );
            values.boolean(
                &format!("{stage}_{role_name}_shared_vertical_contact_possible"),
                radial_common.overlap(vertical[role]).possible(),
            );
        }
    }
    if kind == PairedFeatureKind::DoubleCommitting {
        let common = radial_common;
        values.boolean(
            &format!("{stage}_radial_contact_overlap"),
            common.possible(),
        );
        values.float(
            &format!("{stage}_radial_contact_overlap_s"),
            common.duration(),
        )?;
        let common_vertical = common.overlap(vertical[0]).overlap(vertical[1]);
        values.boolean(
            &format!("{stage}_shared_vertical_contact_possible"),
            common_vertical.possible(),
        );
        values.float(
            &format!("{stage}_shared_vertical_contact_overlap_s"),
            common_vertical.duration(),
        )?;
    }
    Ok(())
}

fn extract_row(
    kind: PairedFeatureKind,
    context: &Context<'_>,
    live: &LivePlayContext<'_>,
    interval: &PairInterval,
    definitions: &[FeatureDefinition],
) -> Result<FeatureRow, String> {
    let native = &context.analysis.outputs.replay_data.frame_data;
    let metadata = &native.metadata_frames;
    let indices = [interval.start_frame, interval.frame, interval.end_frame];
    let times = [interval.start_time, interval.raw_time, interval.end_time];
    if interval.start_frame >= interval.end_frame
        || interval.start_frame > interval.frame
        || interval.frame > interval.end_frame
        || interval.start_time >= interval.end_time
        || indices.iter().zip(times).any(|(&frame, time)| {
            metadata
                .get(frame)
                .is_none_or(|metadata| metadata.time != time)
        })
    {
        return Err("paired interval boundaries disagree with native frame times".into());
    }
    let play = live
        .plays
        .iter()
        .find(|play| play.first <= interval.start_frame && interval.end_frame <= play.end)
        .ok_or("paired interval crosses a live-play boundary")?;
    let find_player = |id: &Value| {
        live.players
            .iter()
            .find(|player| player.id == id)
            .ok_or_else(|| format!("paired interval player is absent from roster: {id}"))
    };
    let pair = [
        find_player(&interval.player_id)?,
        find_player(&interval.teammate_id)?,
    ];
    if pair[0].id == pair[1].id || pair[0].team != pair[1].team {
        return Err("paired interval must identify two different teammates".into());
    }
    let roster = context
        .analysis
        .outputs
        .events
        .replay_meta
        .as_ref()
        .ok_or("missing native roster")?;
    let members = if pair[0].team {
        &roster.team_zero
    } else {
        &roster.team_one
    };
    let bound = |player: &Player<'_>| {
        contact_bounds(
            members
                .iter()
                .find(|member| &member.remote_id == player.id)
                .ok_or("missing paired player metadata")?
                .car_hitbox_family
                .as_deref(),
        )
    };
    let bounds = if kind == PairedFeatureKind::DoubleCommitting {
        [bound(pair[0])?, bound(pair[1])?]
    } else {
        [None, None]
    };
    let mut values = Values::default();
    values.float(
        "interval_duration_s",
        Some(interval.end_time - interval.start_time),
    )?;
    values.float(
        "marker_elapsed_s",
        Some(interval.raw_time - interval.start_time),
    )?;
    let measurements = PairMeasurements {
        context,
        live,
        players: pair,
        bounds,
    };
    for (stage, frame) in schema::STAGES.iter().zip(indices) {
        stage_features(kind, &mut values, measurements, stage, frame)?;
        if kind == PairedFeatureKind::StackedTooClose && *stage != "end" {
            stacking::stage(&mut values, measurements, stage, frame)?;
        }
    }
    temporal::measure(kind, &mut values, measurements, interval, play)?;
    if kind == PairedFeatureKind::StackedTooClose {
        stacking::interval(&mut values, measurements, interval, play)?;
        stacking_coverage::measure(&mut values, measurements, interval, play)?;
    }
    values.validate(definitions)?;
    let source_event_ids: Vec<_> = pair
        .into_iter()
        .flat_map(|player| {
            metadata[interval.start_frame..=interval.end_frame]
                .iter()
                .filter_map(|frame| {
                    player
                        .activity_at(frame.time)
                        .map(|activity| activity.event_id)
                })
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();
    if source_event_ids.is_empty() {
        return Err("paired interval has no native activity source events".into());
    }
    Ok(FeatureRow {
        identity: interval.key(kind.name())?,
        interval: interval.clone(),
        source_event_ids,
        samples: interval.clone(),
        features: values.0,
    })
}
