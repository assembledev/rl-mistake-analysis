//! Shared ball-approach episodes anchored at the earliest feasible relative arrival.

use super::{Episode, SelectionContext, contiguous_spans};
use crate::feature_input::Vector;
use crate::paired_geometry::{ContactWindow, approach};

#[derive(Clone, Copy)]
pub(crate) struct Arrival {
    pub(crate) start: f64,
    pub(crate) end: f64,
}

/// Earliest time the moving ball enters the expanding reachable sphere of a
/// player moving at its observed speed, assuming constant speed magnitudes.
fn reachable_time(
    relative: Vector,
    ball_velocity: Vector,
    car_speed: f64,
    radius: f64,
) -> Option<f64> {
    let c = relative.dot(relative) - radius * radius;
    if c <= 0.0 {
        return Some(0.0);
    }
    let a = ball_velocity.dot(ball_velocity) - car_speed * car_speed;
    let b = relative.dot(ball_velocity) - radius * car_speed;
    let discriminant = b * b - a * c;
    if discriminant < 0.0 {
        return None;
    }
    let denominator = -b + discriminant.sqrt();
    if denominator <= 0.0 {
        return None;
    }
    let time = c / denominator;
    time.is_finite().then_some(time)
}

fn radial_window(context: &SelectionContext<'_>, player: usize, frame: usize) -> ContactWindow {
    let player = &context.players[player];
    if !player.tracked[frame] {
        return ContactWindow::Empty;
    }
    ContactWindow::radial(
        player.bodies[frame],
        context.ball[frame],
        player.bounds.map(|bounds| bounds.radius),
    )
}

fn player_reachable_time(
    context: &SelectionContext<'_>,
    player: usize,
    frame: usize,
) -> Option<f64> {
    let player = &context.players[player];
    let car = player.bodies[frame]?;
    let ball = context.ball[frame]?;
    reachable_time(
        ball.location.subtract(car.location),
        ball.linear_velocity?,
        car.linear_velocity?.length(),
        player.bounds?.radius,
    )
}

/// The two radial windows and reachable entry times constrain the common arrival.
/// The earliest entry is meaningful even when the shared window closes before it.
pub(crate) fn common_arrival(
    context: &SelectionContext<'_>,
    first: usize,
    second: usize,
    frame: usize,
) -> Option<Arrival> {
    let ContactWindow::Observed { entry: a, exit: b } = radial_window(context, first, frame) else {
        return None;
    };
    let ContactWindow::Observed { entry: c, exit: d } = radial_window(context, second, frame)
    else {
        return None;
    };
    let start = a
        .max(c)
        .max(player_reachable_time(context, first, frame)?)
        .max(player_reachable_time(context, second, frame)?);
    start.is_finite().then_some(Arrival {
        start,
        end: b.min(d),
    })
}

fn arrives_before_other_teammates(
    context: &SelectionContext<'_>,
    first: usize,
    second: usize,
    frame: usize,
    arrival: f64,
) -> bool {
    let team = context.players[first].team;
    context.players.iter().enumerate().all(|(index, player)| {
        if index == first || index == second || player.team != team {
            return true;
        }
        match radial_window(context, index, frame) {
            ContactWindow::Unknown => false,
            ContactWindow::Empty => true,
            ContactWindow::Observed { entry, .. } => arrival <= entry,
        }
    })
}

pub(crate) fn base_episodes(
    context: &SelectionContext<'_>,
    first: usize,
    second: usize,
) -> Result<Vec<Episode>, String> {
    let a = context
        .players
        .get(first)
        .ok_or("invalid first teammate index")?;
    let b = context
        .players
        .get(second)
        .ok_or("invalid second teammate index")?;
    if first == second || a.team != b.team {
        return Err("challenge selection requires two different teammates".into());
    }
    let joint_approach: Vec<_> = (0..context.frames.len())
        .map(|frame| {
            if context.kickoff[frame] {
                return false;
            }
            let Some(((a, b), ball)) = a.bodies[frame]
                .zip(b.bodies[frame])
                .zip(context.ball[frame])
            else {
                return false;
            };
            approach(a, ball) == Some(true) && approach(b, ball) == Some(true)
        })
        .collect();
    let mut episodes = Vec::new();
    for play in &context.plays {
        for (start, end) in contiguous_spans(&joint_approach, play.first, play.end) {
            if context.frames[start].time >= context.frames[end].time {
                continue;
            }
            let anchor = (start..=end)
                .filter_map(|frame| {
                    common_arrival(context, first, second, frame).map(|arrival| (frame, arrival))
                })
                .min_by(|a, b| a.1.start.total_cmp(&b.1.start));
            if let Some((marker, arrival)) = anchor
                && arrival.start <= arrival.end
                && arrives_before_other_teammates(context, first, second, marker, arrival.start)
            {
                episodes.push(Episode { start, end, marker });
            }
        }
    }
    Ok(episodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(value: f64) -> Vector {
        Vector {
            x: value,
            y: 0.0,
            z: 0.0,
        }
    }

    #[test]
    fn reach_uses_ball_motion_and_observed_car_speed() {
        assert_eq!(reachable_time(x(1000.0), x(0.0), 400.0, 100.0), Some(2.25));
        assert_eq!(reachable_time(x(1000.0), x(100.0), 400.0, 100.0), Some(3.0));
        assert_eq!(
            reachable_time(x(1000.0), x(-100.0), 400.0, 100.0),
            Some(1.8)
        );
        assert_eq!(reachable_time(x(1000.0), x(400.0), 400.0, 100.0), None);
        assert_eq!(reachable_time(x(50.0), x(400.0), 0.0, 100.0), Some(0.0));
    }
}
