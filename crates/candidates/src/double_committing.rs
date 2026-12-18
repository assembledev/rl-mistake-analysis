//! Shared challenges with an observed vertical opportunity for grounded players.

use crate::paired_candidates::{Episode, SelectionContext, challenge};
use crate::paired_geometry::ContactWindow;
use crate::{
    Candidate, annotations::IncidentAnchor, feature_contract::ReplayAnalysis,
    teammate_features::PairInterval,
};

pub(crate) const SCHEMA: &str = "double_committing.candidates.v1";

pub(crate) fn candidates(analysis: &ReplayAnalysis) -> Result<Vec<Candidate>, String> {
    crate::paired_candidates::candidates(
        analysis,
        "double_committing",
        "grounded_vertical_window",
        episodes,
    )
}

pub(crate) fn anchor(candidate: &Candidate) -> Result<IncidentAnchor, String> {
    let interval = PairInterval::from_candidate(candidate)?;
    Ok(IncidentAnchor::DoubleCommitting {
        start_frame: interval.start_frame as u64,
        frame: candidate.frame,
        end_frame: interval.end_frame as u64,
        teammate_id: interval.teammate_id,
    })
}

pub(crate) fn episodes(
    context: &SelectionContext<'_>,
    first: usize,
    second: usize,
) -> Result<Vec<Episode>, String> {
    let base = challenge::base_episodes(context, first, second)?;
    let mut result = Vec::new();
    for episode in base {
        let arrival = challenge::common_arrival(context, first, second, episode.marker)
            .ok_or("base challenge is missing its common arrival")?;
        let compatible = [first, second].iter().all(|&player| {
            let player = &context.players[player];
            let Some(bounds) = player.bounds else {
                return false;
            };
            let elevated = player.bodies[episode.start..=episode.end]
                .iter()
                .flatten()
                .any(|body| body.location.z > bounds.floor_envelope);
            if elevated {
                return true;
            }
            let Some(body) = player.bodies[episode.marker] else {
                return false;
            };
            let Some(ball) = context.ball[episode.marker] else {
                return false;
            };
            if ball.location.z - body.location.z <= bounds.radius {
                return true;
            }
            match ContactWindow::vertical(Some(body), Some(ball), Some(bounds.radius)) {
                ContactWindow::Observed { entry, exit } => {
                    arrival.start.max(entry) <= arrival.end.min(exit)
                }
                ContactWindow::Empty | ContactWindow::Unknown => false,
            }
        });
        if compatible {
            result.push(episode);
        }
    }
    Ok(result)
}
