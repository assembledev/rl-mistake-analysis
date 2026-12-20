use crate::feature_context::Context;
use crate::feature_input::{Body, PlayerData};
use serde_json::Value;

pub(crate) struct Activity<'a> {
    start: f64,
    pub(crate) end: f64,
    pub(crate) state: &'a str,
    pub(crate) event_id: &'a str,
}

pub(crate) struct Player<'a> {
    pub(crate) id: &'a Value,
    pub(crate) team: bool,
    pub(crate) frames: &'a PlayerData,
    activity: Vec<Activity<'a>>,
    last_body_frame: Option<usize>,
}

pub(crate) struct Observation<'a> {
    pub(crate) body: Option<&'a Body>,
    pub(crate) activity_id: &'a str,
}

impl<'a> Player<'a> {
    pub(crate) fn activity_at(&self, time: f64) -> Option<&Activity<'a>> {
        let before = self.activity.partition_point(|span| span.start < time);
        before.checked_sub(1).and_then(|index| {
            let span = &self.activity[index];
            (time <= span.end).then_some(span)
        })
    }

    pub(crate) fn state(&self, time: f64) -> Option<&str> {
        self.activity_at(time).map(|span| span.state)
    }

    pub(crate) fn last_activity(&self) -> Option<&Activity<'a>> {
        self.activity.last()
    }

    pub(crate) fn observation(&self, frame: usize, time: f64) -> Option<Observation<'a>> {
        let activity = self.activity_at(time);
        let (body, activity) = match activity {
            Some(activity) if activity.state == "tracked" => {
                (Some(self.frames.frames[frame].body()?), activity)
            }
            Some(activity) if activity.state == "demolished" => (None, activity),
            None => {
                let last = self.last_activity()?;
                if last.end >= time || self.last_body_frame.is_none_or(|last| last >= frame) {
                    return None;
                }
                (None, last)
            }
            _ => return None,
        };
        Some(Observation {
            body,
            activity_id: activity.event_id,
        })
    }
}

pub(crate) struct Play {
    pub(crate) first: usize,
    pub(crate) end: usize,
}

pub(crate) struct LivePlayContext<'a> {
    pub(crate) players: Vec<Player<'a>>,
    pub(crate) plays: Vec<Play>,
}

impl<'a> LivePlayContext<'a> {
    pub(crate) fn new(context: &Context<'a>) -> Result<Self, String> {
        let analysis = context.analysis;
        let frames = &analysis.outputs.replay_data.frame_data;
        let roster = analysis
            .outputs
            .events
            .replay_meta
            .as_ref()
            .ok_or("missing native roster")?;
        let mut players = Vec::new();
        let mut spans = Vec::new();
        for (team, members) in [(true, &roster.team_zero), (false, &roster.team_one)] {
            for member in members {
                let id = &member.remote_id;
                if players.iter().any(|player: &Player<'_>| player.id == id) {
                    return Err("duplicate native roster player".into());
                }
                let mut activity = Vec::new();
                for event in context.events("player_activity") {
                    if event.participant("player")? == id {
                        let start = event.number("time")?;
                        let end = event.number("end_time")?;
                        if end < start {
                            return Err("reversed player activity span".into());
                        }
                        spans.push((start, end));
                        activity.push(Activity {
                            start,
                            end,
                            state: event.text("state")?,
                            event_id: &event.meta.id,
                        });
                    }
                }
                activity.sort_by(|left, right| left.start.total_cmp(&right.start));
                if activity.windows(2).any(|pair| pair[0].end > pair[1].start) {
                    return Err("overlapping native player activity spans".into());
                }
                let data = context.player(id)?;
                players.push(Player {
                    id,
                    team,
                    frames: data,
                    activity,
                    last_body_frame: data.frames.iter().rposition(|frame| frame.body().is_some()),
                });
            }
        }
        spans.sort_by(|left, right| left.0.total_cmp(&right.0));
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (start, end) in spans {
            if let Some(previous) = merged.last_mut().filter(|previous| start <= previous.1) {
                previous.1 = previous.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        let mut plays = Vec::new();
        for (index, &(start, end)) in merged.iter().enumerate() {
            let first = frames
                .metadata_frames
                .partition_point(|frame| frame.time <= start);
            let stop = frames
                .metadata_frames
                .partition_point(|frame| frame.time <= end);
            if first >= stop {
                continue;
            }
            let next_start = merged.get(index + 1).map(|span| span.0);
            let mut goal = None;
            for event in context.events("goal_context") {
                let time = event.number("time")?;
                if time > start && next_start.is_none_or(|next| time < next) {
                    if goal.is_some() {
                        return Err("multiple native goals in one live play".into());
                    }
                    goal = Some(event.frame("frame")?);
                }
            }
            let end = match goal {
                Some(frame) => frame,
                None => stop - 1,
            };
            if end < first || end >= frames.metadata_frames.len() {
                return Err("invalid native play boundary".into());
            }
            plays.push(Play { first, end });
        }
        Ok(Self { players, plays })
    }
}
