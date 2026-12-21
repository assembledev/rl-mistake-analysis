//! Native teammate-pair interval selection.

use crate::Candidate;
use crate::feature_context::Context;
use crate::feature_input::{Body, Metadata, ReplayAnalysis};
use crate::live_play::{LivePlayContext, Play};
use crate::paired_geometry::{ContactBounds, car_hitbox, contact_bounds_for};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use subtr_actor::CarHitbox;

pub(crate) mod challenge;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Episode {
    pub start: usize,
    pub end: usize,
    pub marker: usize,
}

pub(crate) struct SelectionPlayer<'a> {
    pub id: &'a Value,
    pub team: bool,
    pub bodies: Vec<Option<&'a Body>>,
    pub tracked: Vec<bool>,
    pub activity_ids: Vec<Option<&'a str>>,
    pub hitbox: Option<CarHitbox>,
    pub bounds: Option<ContactBounds>,
}

pub(crate) struct SelectionContext<'a> {
    pub frames: &'a [Metadata],
    pub plays: Vec<Play>,
    pub ball: Vec<Option<&'a Body>>,
    pub players: Vec<SelectionPlayer<'a>>,
    pub kickoff: Vec<bool>,
}

impl<'a> SelectionContext<'a> {
    pub fn new(analysis: &'a ReplayAnalysis) -> Result<Self, String> {
        let context = Context::new(analysis, &["player_activity", "goal_context", "kickoff"])?;
        let native = &analysis.outputs.replay_data.frame_data;
        let LivePlayContext { players, plays } = LivePlayContext::new(&context)?;
        let roster = analysis
            .outputs
            .events
            .replay_meta
            .as_ref()
            .ok_or("missing native roster")?;
        let mut tracks = Vec::new();
        for player in players {
            let members = if player.team {
                &roster.team_zero
            } else {
                &roster.team_one
            };
            let family = members
                .iter()
                .find(|member| &member.remote_id == player.id)
                .ok_or("missing native player metadata")?
                .car_hitbox_family
                .as_deref();
            let hitbox = car_hitbox(family)?;
            let mut bodies = Vec::with_capacity(native.metadata_frames.len());
            let mut tracked = Vec::with_capacity(native.metadata_frames.len());
            let mut activity_ids = Vec::with_capacity(native.metadata_frames.len());
            for (frame, metadata) in native.metadata_frames.iter().enumerate() {
                let activity = player.activity_at(metadata.time);
                let active = activity.is_some_and(|activity| activity.state == "tracked");
                bodies.push(if active {
                    player.frames.frames[frame].body()
                } else {
                    None
                });
                tracked.push(active);
                activity_ids.push(activity.map(|activity| activity.event_id));
            }
            tracks.push(SelectionPlayer {
                id: player.id,
                team: player.team,
                bodies,
                tracked,
                activity_ids,
                hitbox,
                bounds: hitbox.map(contact_bounds_for),
            });
        }
        let mut kickoff = vec![false; native.metadata_frames.len()];
        for event in context.events("kickoff") {
            if event.field("first_touch_frame")?.is_null() {
                continue;
            }
            let first = event.frame("live_action_start_frame")?;
            let last = event.frame("first_touch_frame")?;
            if first > last || last >= kickoff.len() {
                return Err("invalid native kickoff frame range".into());
            }
            kickoff[first..=last].fill(true);
        }
        Ok(Self {
            frames: &native.metadata_frames,
            plays,
            ball: native
                .ball_data
                .frames
                .iter()
                .map(|frame| frame.body())
                .collect(),
            players: tracks,
            kickoff,
        })
    }
}

pub(crate) fn contiguous_spans(
    mask: &[bool],
    first: usize,
    last: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut next = first;
    std::iter::from_fn(move || {
        while next <= last && !mask[next] {
            next += 1;
        }
        if next > last {
            return None;
        }
        let start = next;
        while next <= last && mask[next] {
            next += 1;
        }
        Some((start, next - 1))
    })
}

pub(crate) fn candidates(
    analysis: &ReplayAnalysis,
    kind: &str,
    rule: &str,
    episodes: impl Fn(&SelectionContext<'_>, usize, usize) -> Result<Vec<Episode>, String>,
) -> Result<Vec<Candidate>, String> {
    let context = SelectionContext::new(analysis)?;
    let mut candidates = Vec::new();
    for (first, player) in context.players.iter().enumerate() {
        for (second, teammate) in context.players.iter().enumerate().skip(first + 1) {
            if player.team != teammate.team {
                continue;
            }
            for episode in episodes(&context, first, second)? {
                let source_event_ids: Vec<_> = [player, teammate]
                    .into_iter()
                    .flat_map(|player| {
                        player.activity_ids[episode.start..=episode.end]
                            .iter()
                            .flatten()
                            .copied()
                    })
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                for (subject, partner) in [(player, teammate), (teammate, player)] {
                    candidates.push(Candidate {
                        kind: kind.to_owned(), source_event_ids: source_event_ids.clone(),
                        frame: episode.marker as u64, raw_time: context.frames[episode.marker].time,
                        player_id: subject.id.clone(), features: Vec::new(),
                        evidence: json!({
                            "review_scope": "participant", "player": subject.id, "teammate": partner.id,
                            "start_frame": episode.start, "end_frame": episode.end,
                            "start_time": context.frames[episode.start].time, "end_time": context.frames[episode.end].time,
                            "rule": rule,
                        }),
                    });
                }
            }
        }
    }
    candidates.sort_by(|a, b| {
        a.frame
            .cmp(&b.frame)
            .then_with(|| a.player_id.to_string().cmp(&b.player_id.to_string()))
            .then_with(|| {
                a.evidence["teammate"]
                    .to_string()
                    .cmp(&b.evidence["teammate"].to_string())
            })
    });
    Ok(candidates)
}
