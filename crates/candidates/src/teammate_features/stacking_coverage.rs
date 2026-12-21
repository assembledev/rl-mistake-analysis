use super::{Frame, PairInterval, PairMeasurements, schema, tracked_body};
use crate::feature_input::{Metadata, Vector};
use crate::feature_measurements::time_weighted_mean;
use crate::feature_values::Values;
use crate::live_play::Play;
use crate::paired_geometry::{cosine, planar};
use subtr_actor::STANDARD_GOAL_LINE_Y;

fn mean(times: &[Metadata], value: impl FnMut(usize) -> Option<f64>) -> Option<f64> {
    time_weighted_mean(times, Some((0, times.len().checked_sub(1)?)), value)
}

fn positions(samples: &[Frame<'_>]) -> Option<Vec<[Vector; 2]>> {
    samples
        .iter()
        .map(|frame| Some([frame.cars[0]?.location, frame.cars[1]?.location]))
        .collect()
}

fn alignment(route: Option<&[[Vector; 2]]>) -> Option<f64> {
    let route = route?;
    let first = route.first()?;
    let last = route.last()?;
    cosine(
        planar(last[0].subtract(first[0])),
        planar(last[1].subtract(first[1])),
    )
}

fn nearest_on_route(point: Vector, route: &[[Vector; 2]], role: usize) -> Option<(usize, f64)> {
    let (index, squared) = route
        .iter()
        .enumerate()
        .map(|(index, positions)| {
            let gap = planar(point.subtract(positions[role]));
            (index, gap.dot(gap))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))?;
    Some((index, squared.sqrt()))
}

fn route_distance(route: Option<&[[Vector; 2]]>, times: &[Metadata]) -> Option<f64> {
    let route = route?;
    let directed = |role: usize| {
        mean(times, |index| {
            nearest_on_route(route[index][role], route, 1 - role).map(|(_, distance)| distance)
        })
    };
    Some((directed(0)? + directed(1)?) / 2.0)
}

fn preceding_route(
    values: &mut Values,
    before: Option<&[[Vector; 2]]>,
    interval: Option<&[[Vector; 2]]>,
    times: &[Metadata],
    interval_times: &[Metadata],
) -> Result<(), String> {
    let history = before.zip(interval).map(|(before, interval)| {
        before[..before.len() - 1]
            .iter()
            .chain(interval)
            .copied()
            .collect::<Vec<_>>()
    });
    let simultaneous_distance = interval.and_then(|interval| {
        mean(interval_times, |index| {
            let [a, b] = interval[index];
            Some(a.horizontal_distance(b))
        })
    });
    for (role, name) in schema::ROLES.iter().enumerate() {
        let distances = history.as_ref().and_then(|history| {
            let interval = interval?;
            let offset = history.len() - interval.len();
            interval
                .iter()
                .enumerate()
                .map(|(index, positions)| {
                    nearest_on_route(positions[role], &history[..=offset + index], 1 - role)
                })
                .collect::<Option<Vec<_>>>()
        });
        let distance = distances
            .as_ref()
            .and_then(|distances| mean(interval_times, |index| Some(distances[index].1)));
        let ratio = distance
            .zip(simultaneous_distance)
            .and_then(|(distance, simultaneous)| {
                (simultaneous > 0.0).then(|| distance / simultaneous)
            });
        let lag = distances.as_ref().and_then(|distances| {
            mean(interval_times, |index| {
                Some(interval_times[index].time - times[distances[index].0].time)
            })
        });
        values.float(&format!("{name}_prior_route_distance_ratio"), ratio)?;
        values.float(&format!("{name}_prior_route_lag_s"), lag)?;
    }
    Ok(())
}

fn pressure_margin(
    measurements: PairMeasurements<'_, '_>,
    frame_index: usize,
    time: f64,
    frame: Frame<'_>,
) -> Option<f64> {
    let ball = frame.ball?.location;
    let mut nearest: [Option<f64>; 2] = [None, None];
    for player in &measurements.live.players {
        if player.state(time) == Some("demolished") {
            continue;
        }
        let car = tracked_body(player, frame_index, time)?;
        let team = usize::from(player.team != measurements.players[0].team);
        let distance = car.location.subtract(ball).length();
        nearest[team] = Some(nearest[team].map_or(distance, |previous| previous.min(distance)));
    }
    Some(nearest[1]? - nearest[0]?)
}

fn mean_pressure(
    measurements: PairMeasurements<'_, '_>,
    first: usize,
    samples: &[Frame<'_>],
    times: &[Metadata],
) -> Option<f64> {
    mean(times, |index| {
        pressure_margin(
            measurements,
            first + index,
            times[index].time,
            samples[index],
        )
    })
}

fn ball_order(frame: Frame<'_>) -> Option<f64> {
    Some(frame.ball_distance(0)? - frame.ball_distance(1)?)
}

fn goal_order(frame: Frame<'_>, goal: Vector) -> Option<f64> {
    Some(
        frame.cars[0]?.location.subtract(goal).length()
            - frame.cars[1]?.location.subtract(goal).length(),
    )
}

fn ball_goal_distance_change(samples: &[Frame<'_>], goal: Vector) -> Option<f64> {
    if samples.len() < 2 || samples.iter().any(|frame| frame.ball.is_none()) {
        return None;
    }
    Some(
        samples.last()?.ball?.location.subtract(goal).length()
            - samples.first()?.ball?.location.subtract(goal).length(),
    )
}

pub(super) fn measure(
    values: &mut Values,
    measurements: PairMeasurements<'_, '_>,
    interval: &PairInterval,
    play: &Play,
) -> Result<(), String> {
    let metadata = &measurements
        .context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames;
    let start = interval.start_frame;
    let end = interval.end_frame;
    let duration = interval.end_time - interval.start_time;
    let before_start = play.first
        + metadata[play.first..=start]
            .partition_point(|frame| frame.time < interval.start_time - duration);
    let after_end = end
        + metadata[end..=play.end]
            .partition_point(|frame| frame.time <= interval.end_time + duration)
        - 1;
    let samples = |first, last| {
        (first..=last)
            .map(|index| Frame::new(measurements.context, measurements.players, index))
            .collect::<Vec<_>>()
    };
    let before = samples(before_start, start);
    let during = samples(start, end);
    let after = samples(end, after_end);
    let before_times = &metadata[before_start..=start];
    let interval_times = &metadata[start..=end];
    let after_times = &metadata[end..=after_end];
    let before_positions = positions(&before);
    let interval_positions = positions(&during);
    let after_positions = positions(&after);
    let goal = Vector {
        x: 0.0,
        y: f64::from(STANDARD_GOAL_LINE_Y)
            * if measurements.players[0].team {
                -1.0
            } else {
                1.0
            },
        z: 0.0,
    };

    values.float(
        "before_pair_route_alignment",
        alignment(before_positions.as_deref()),
    )?;
    values.float(
        "after_pair_route_alignment",
        alignment(after_positions.as_deref()),
    )?;
    values.float(
        "interval_pair_route_distance_mean",
        route_distance(interval_positions.as_deref(), interval_times),
    )?;
    values.float(
        "after_pair_route_distance_mean",
        route_distance(after_positions.as_deref(), after_times),
    )?;
    values.float(
        "interval_pair_ball_goal_axis_lateral_gap_mean",
        mean(interval_times, |index| {
            let frame = during[index];
            let direction = frame.ball?.location.subtract(goal).horizontal_unit()?;
            Some(frame.pair_vector()?.project(direction)[1].abs())
        }),
    )?;
    values.float(
        "interval_pair_distance_change_rate",
        interval_positions.as_ref().map(|route| {
            let [a, b] = route[0];
            let [c, d] = route[route.len() - 1];
            (c.horizontal_distance(d) - a.horizontal_distance(b)) / duration
        }),
    )?;

    let before_pressure = mean_pressure(measurements, before_start, &before, before_times);
    let after_pressure = mean_pressure(measurements, end, &after, after_times);
    values.float("before_ball_pressure_margin_mean", before_pressure)?;
    values.float(
        "interval_ball_pressure_margin_mean",
        mean_pressure(measurements, start, &during, interval_times),
    )?;
    values.float(
        "ball_pressure_margin_change",
        before_pressure
            .zip(after_pressure)
            .map(|(before, after)| after - before),
    )?;
    values.float(
        "before_ball_goal_distance_change",
        ball_goal_distance_change(&before, goal),
    )?;
    values.float(
        "after_distinct_ball_goal_roles_fraction",
        mean(after_times, |index| {
            let frame = after[index];
            Some(f64::from(u8::from(
                ball_order(frame)? * goal_order(frame, goal)? < 0.0,
            )))
        }),
    )?;
    let marker_order = ball_order(Frame::new(
        measurements.context,
        measurements.players,
        interval.frame,
    ));
    values.float(
        "after_ball_role_exchange_fraction",
        marker_order
            .filter(|order| *order != 0.0)
            .and_then(|order| {
                mean(after_times, |index| {
                    Some(f64::from(u8::from(ball_order(after[index])? * order < 0.0)))
                })
            }),
    )?;
    preceding_route(
        values,
        before_positions.as_deref(),
        interval_positions.as_deref(),
        &metadata[before_start..=end],
        interval_times,
    )
}
