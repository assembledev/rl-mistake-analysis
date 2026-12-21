//! Shared coverage during relative teammate-proximity episodes.

use crate::feature_input::{Body, Metadata, Vector};
use crate::paired_candidates::challenge::base_episodes;
use crate::paired_candidates::{Episode, SelectionContext, SelectionPlayer, contiguous_spans};
use crate::paired_geometry::planar;

pub(crate) const SCHEMA: &str = "stacked_too_close.candidates.v1";

pub(crate) fn candidates(
    analysis: &crate::feature_contract::ReplayAnalysis,
) -> Result<Vec<crate::Candidate>, String> {
    crate::paired_candidates::candidates(
        analysis,
        "stacked_too_close",
        "shared_coverage_without_contact_crossing",
        episodes,
    )
}

pub(crate) fn anchor(
    candidate: &crate::Candidate,
) -> Result<crate::annotations::IncidentAnchor, String> {
    let interval = crate::teammate_features::PairInterval::from_candidate(candidate)?;
    Ok(crate::annotations::IncidentAnchor::StackedTooClose {
        start_frame: interval.start_frame as u64,
        frame: candidate.frame,
        end_frame: interval.end_frame as u64,
        teammate_id: interval.teammate_id,
    })
}

struct Motion {
    gap: Vector,
    aligned: bool,
    same_role: bool,
    shared_speed: f64,
    toward_each_other: bool,
}

fn relative_gap(first: &Body, second: &Body, ball: &Body) -> Option<f64> {
    let pair_distance = first.location.subtract(second.location).length();
    let first_ball_distance = first.location.subtract(ball.location).length();
    let second_ball_distance = second.location.subtract(ball.location).length();
    let nearer_ball = first_ball_distance.min(second_ball_distance);
    if first_ball_distance.is_finite()
        && second_ball_distance.is_finite()
        && pair_distance < nearer_ball
    {
        Some(pair_distance / nearer_ball)
    } else {
        None
    }
}

fn hitbox_center(player: &SelectionPlayer<'_>, body: &Body) -> Option<Vector> {
    let hitbox = player.hitbox?;
    let forward = body.rotation.forward().ok()?;
    let up = body.rotation.up().ok()?;
    let offset = f64::from(hitbox.offset);
    let elevation = f64::from(hitbox.elevation);
    Some(Vector {
        x: body.location.x + forward.x * offset + up.x * elevation,
        y: body.location.y + forward.y * offset + up.y * elevation,
        z: body.location.z + forward.z * offset + up.z * elevation,
    })
}

fn motion(
    first: &SelectionPlayer<'_>,
    second: &SelectionPlayer<'_>,
    ball: &Body,
    frame: usize,
) -> Option<Motion> {
    let a = first.bodies[frame]?;
    let b = second.bodies[frame]?;
    let a_velocity = planar(a.linear_velocity?);
    let b_velocity = planar(b.linear_velocity?);
    let gap = planar(b.location.subtract(a.location));
    let midpoint_velocity = Vector {
        x: (a_velocity.x + b_velocity.x) / 2.0,
        y: (a_velocity.y + b_velocity.y) / 2.0,
        z: 0.0,
    };
    if !a_velocity.x.is_finite()
        || !a_velocity.y.is_finite()
        || !b_velocity.x.is_finite()
        || !b_velocity.y.is_finite()
    {
        return None;
    }
    let a_ballward = a_velocity.dot(planar(ball.location.subtract(a.location)));
    let b_ballward = b_velocity.dot(planar(ball.location.subtract(b.location)));
    Some(Motion {
        gap,
        aligned: a_velocity.dot(b_velocity) >= 0.0,
        same_role: a_ballward * b_ballward >= 0.0,
        shared_speed: midpoint_velocity.length(),
        toward_each_other: a_velocity.dot(gap) > 0.0 && b_velocity.dot(gap) < 0.0,
    })
}

fn predominates(
    samples: &[Motion],
    frames: &[Metadata],
    condition: impl Fn(&Motion) -> bool,
) -> bool {
    let mut matching = 0.0;
    let mut opposing = 0.0;
    for (sample, times) in samples.windows(2).zip(frames.windows(2)) {
        let elapsed = times[1].time - times[0].time;
        match (condition(&sample[0]), condition(&sample[1])) {
            (true, true) => matching += elapsed,
            (false, false) => opposing += elapsed,
            _ => (),
        }
    }
    matching > opposing
}

fn accepts(
    samples: &[Motion],
    frames: &[Metadata],
    marker: usize,
    possible_contact: impl FnOnce() -> Option<bool>,
) -> bool {
    let initial_gap = samples[0].gap;
    let final_gap = samples[samples.len() - 1].gap;
    let anchor = &samples[marker];
    let gap_growth = final_gap.length() - initial_gap.length();
    let convergence = gap_growth < 0.0 && initial_gap.dot(final_gap) >= 0.0;
    let shared_travel: f64 = samples
        .windows(2)
        .zip(frames.windows(2))
        .map(|(sample, times)| {
            (sample[0].shared_speed + sample[1].shared_speed) / 2.0
                * (times[1].time - times[0].time)
        })
        .sum();
    if !(predominates(samples, frames, |sample| sample.aligned || sample.same_role) || convergence)
        || !matches!(
            gap_growth.partial_cmp(&shared_travel),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
        || !(predominates(samples, frames, |sample| sample.same_role)
            || (convergence && anchor.aligned))
    {
        return false;
    }

    if initial_gap.dot(anchor.gap) >= 0.0 && final_gap.dot(anchor.gap) >= 0.0 {
        return true;
    }
    anchor.aligned
        && !anchor.toward_each_other
        && (!predominates(&samples[..=marker], &frames[..=marker], |sample| {
            sample.toward_each_other
        }) || possible_contact() == Some(false))
}

pub(crate) fn episodes(
    context: &SelectionContext<'_>,
    first: usize,
    second: usize,
) -> Result<Vec<Episode>, String> {
    let a = &context.players[first];
    let b = &context.players[second];
    let relative: Vec<_> = (0..context.frames.len())
        .map(|frame| relative_gap(a.bodies[frame]?, b.bodies[frame]?, context.ball[frame]?))
        .collect();
    let nearby: Vec<_> = relative.iter().map(Option::is_some).collect();
    let challenge = base_episodes(context, first, second)?;
    let mut result = Vec::new();
    for play in &context.plays {
        for (start, end) in contiguous_spans(&nearby, play.first, play.end) {
            if context.frames[start].time >= context.frames[end].time
                || challenge
                    .iter()
                    .any(|episode| episode.start <= start && start <= episode.end)
            {
                continue;
            }
            let Some(samples): Option<Vec<_>> = (start..=end)
                .map(|frame| motion(a, b, context.ball[frame]?, frame))
                .collect()
            else {
                continue;
            };
            let mut marker = start;
            let mut closest =
                relative[start].ok_or("missing relative proximity at interval start")?;
            for (frame, gap) in relative.iter().enumerate().take(end + 1).skip(start + 1) {
                let gap = gap.ok_or("missing relative proximity inside interval")?;
                if gap < closest {
                    marker = frame;
                    closest = gap;
                }
            }
            // Only a crossing after mutual approach needs contact geometry.
            let possible_contact = || {
                let distance = hitbox_center(a, a.bodies[marker]?)?
                    .subtract(hitbox_center(b, b.bodies[marker]?)?)
                    .length();
                let radius = a.bounds?.car_radius + b.bounds?.car_radius;
                (distance.is_finite() && radius.is_finite()).then_some(distance <= radius)
            };
            if accepts(
                &samples,
                &context.frames[start..=end],
                marker - start,
                possible_contact,
            ) {
                result.push(Episode { start, end, marker });
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_play::Play;
    use crate::paired_geometry::contact_bounds_for;
    use serde_json::{Value, json};
    use subtr_actor::{CarHitbox, CarHitboxFamily};

    fn v(x: f64, y: f64, z: f64) -> Vector {
        Vector { x, y, z }
    }

    fn sample(gap: f64, same_role: bool, toward_each_other: bool) -> Motion {
        Motion {
            gap: v(gap, 0.0, 0.0),
            aligned: true,
            same_role,
            shared_speed: 200.0,
            toward_each_other,
        }
    }

    fn body(x: f64, z: f64, vx: f64) -> Body {
        serde_json::from_value(json!({
            "location": { "x": x, "y": 0.0, "z": z },
            "rotation": { "x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0 },
            "linear_velocity": { "x": vx, "y": 0.0, "z": 0.0 }
        }))
        .expect("valid body fixture")
    }

    fn context<'a>(
        frames: &'a [Metadata],
        ids: &'a [Value; 2],
        cars: &'a [[Body; 3]; 2],
        ball: &'a [Body; 3],
    ) -> SelectionContext<'a> {
        let hitbox = CarHitbox::for_family(CarHitboxFamily::Octane);
        let players = ids
            .iter()
            .zip(cars.iter())
            .map(|(id, bodies)| SelectionPlayer {
                id,
                team: true,
                bodies: bodies.iter().map(Some).collect(),
                tracked: vec![true; frames.len()],
                activity_ids: vec![Some("tracked"); frames.len()],
                hitbox: Some(hitbox),
                bounds: Some(contact_bounds_for(hitbox)),
            })
            .collect();
        SelectionContext {
            frames,
            players,
            plays: vec![Play {
                first: 0,
                end: frames.len() - 1,
            }],
            ball: ball.iter().map(Some).collect(),
            kickoff: vec![false; frames.len()],
        }
    }

    #[test]
    fn shared_retreat_selects_the_closest_relative_frame_using_3d_distance() {
        let frames = [
            Metadata { time: 0.0 },
            Metadata { time: 0.5 },
            Metadata { time: 1.0 },
        ];
        let ids = [json!("first"), json!("second")];
        let ball = [
            body(0.0, 17.0, 0.0),
            body(0.0, 17.0, 0.0),
            body(0.0, 17.0, 0.0),
        ];
        let mut cars = [
            [
                body(1000.0, 17.0, 400.0),
                body(1200.0, 17.0, 400.0),
                body(1400.0, 17.0, 400.0),
            ],
            [
                body(1450.0, 17.0, 400.0),
                body(1650.0, 17.0, 400.0),
                body(1850.0, 17.0, 400.0),
            ],
        ];
        assert_eq!(
            episodes(&context(&frames, &ids, &cars, &ball), 0, 1).unwrap(),
            vec![Episode {
                start: 0,
                end: 2,
                marker: 2
            }]
        );
        let mut missing = context(&frames, &ids, &cars, &ball);
        missing.players[0].hitbox = None;
        missing.players[0].bounds = None;
        assert_eq!(
            episodes(&missing, 0, 1).unwrap(),
            vec![Episode {
                start: 0,
                end: 2,
                marker: 2
            }]
        );
        let velocity = cars[0][1].linear_velocity.take();
        assert!(
            episodes(&context(&frames, &ids, &cars, &ball), 0, 1)
                .unwrap()
                .is_empty()
        );
        cars[0][1].linear_velocity = velocity;
        for car in &mut cars[1] {
            car.location.z = 3000.0;
        }
        assert!(
            episodes(&context(&frames, &ids, &cars, &ball), 0, 1)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn shared_challenge_at_proximity_onset_does_not_select_stacking() {
        let frames = [
            Metadata { time: 0.0 },
            Metadata { time: 0.5 },
            Metadata { time: 1.0 },
        ];
        let ids = [json!("first"), json!("second")];
        let ball = [
            body(0.0, 17.0, 0.0),
            body(0.0, 17.0, 0.0),
            body(0.0, 17.0, 0.0),
        ];
        let cars = [
            [
                body(1000.0, 17.0, -400.0),
                body(800.0, 17.0, -400.0),
                body(600.0, 17.0, -400.0),
            ],
            [
                body(1250.0, 17.0, -500.0),
                body(1000.0, 17.0, -500.0),
                body(750.0, 17.0, -500.0),
            ],
        ];
        let context = context(&frames, &ids, &cars, &ball);
        assert!(
            base_episodes(&context, 0, 1)
                .unwrap()
                .iter()
                .any(|episode| episode.start == 0 && episode.end == 2)
        );
        assert!(episodes(&context, 0, 1).unwrap().is_empty());
    }

    #[test]
    fn converging_coverage_preserves_the_teammate_order() {
        let samples = [
            sample(500.0, true, false),
            sample(400.0, true, false),
            sample(350.0, true, false),
        ];
        let frames = [
            Metadata { time: 0.0 },
            Metadata { time: 0.5 },
            Metadata { time: 1.0 },
        ];
        assert!(accepts(&samples, &frames, 2, || None));
    }

    #[test]
    fn crossing_routes_with_contact_and_a_previous_mutual_approach_are_excluded() {
        let samples = [
            sample(300.0, true, true),
            sample(200.0, true, true),
            sample(50.0, true, false),
            sample(-100.0, true, false),
        ];
        let frames = [
            Metadata { time: 0.0 },
            Metadata { time: 0.5 },
            Metadata { time: 1.0 },
            Metadata { time: 1.5 },
        ];
        assert!(!accepts(&samples, &frames, 2, || Some(true)));
        assert!(!accepts(&samples, &frames, 2, || None));
        assert!(accepts(&samples, &frames, 2, || Some(false)));
    }

    #[test]
    fn role_predominance_uses_elapsed_time_and_ignores_transitions() {
        let samples = [
            sample(300.0, true, false),
            sample(300.0, true, false),
            sample(300.0, false, false),
            sample(300.0, false, false),
        ];
        let frames = [
            Metadata { time: 0.0 },
            Metadata { time: 0.1 },
            Metadata { time: 0.2 },
            Metadata { time: 1.0 },
        ];
        assert!(!predominates(&samples, &frames, |sample| sample.same_role));
        assert!(!accepts(&samples, &frames, 1, || None));
    }
}
