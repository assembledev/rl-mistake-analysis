use super::{Frame, PairInterval, PairMeasurements, nearest, schema, tracked_body};
use crate::feature_input::Vector;
use crate::feature_measurements::team_basis;
use crate::feature_values::Values;
use crate::live_play::Play;
use crate::paired_geometry::{cosine, planar};

fn spread(
    measurements: PairMeasurements<'_, '_>,
    frame_index: usize,
    time: f64,
) -> Option<(f64, f64)> {
    let mut positions = Vec::new();
    for player in &measurements.live.players {
        if player.team == measurements.players[0].team && player.state(time) != Some("demolished") {
            positions.push(tracked_body(player, frame_index, time)?.location);
        }
    }
    let first = *positions.first()?;
    let (min_x, max_x, min_y, max_y) = positions.iter().fold(
        (first.x, first.x, first.y, first.y),
        |(min_x, max_x, min_y, max_y), body| {
            (
                min_x.min(body.x),
                max_x.max(body.x),
                min_y.min(body.y),
                max_y.max(body.y),
            )
        },
    );
    Some((max_x - min_x, max_y - min_y))
}

fn toward_partner(frame: Frame<'_>, role: usize) -> Option<f64> {
    let car = frame.cars[role]?;
    let teammate = frame.cars[1 - role]?;
    Some(
        planar(car.linear_velocity?)
            .dot(teammate.location.subtract(car.location).horizontal_unit()?),
    )
}

pub(super) fn stage(
    values: &mut Values,
    measurements: PairMeasurements<'_, '_>,
    stage: &str,
    index: usize,
) -> Result<(), String> {
    let context = measurements.context;
    let pair = measurements.players;
    let frame = Frame::new(context, pair, index);
    let time = context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames[index]
        .time;
    let mut put = |name: &str, value| values.float(&format!("{stage}_{name}"), value);
    let spread = spread(measurements, index, time);
    put("team_width", spread.map(|(width, _)| width))?;
    put("team_depth", spread.map(|(_, depth)| depth))?;
    let ball_velocity = frame.ball.and_then(|ball| ball.linear_velocity);
    put(
        "ball_goalward_velocity",
        ball_velocity.map(|velocity| velocity.dot(team_basis(pair[0].team))),
    )?;
    put(
        "ball_crossfield_speed",
        ball_velocity.map(|velocity| velocity.x.abs()),
    )?;
    for (role, name) in schema::ROLES.iter().enumerate() {
        let car = frame.cars[role];
        let relative = car
            .zip(frame.cars[1 - role])
            .map(|(car, teammate)| teammate.location.subtract(car.location));
        let ball_ray = car
            .zip(frame.ball)
            .map(|(car, ball)| ball.location.subtract(car.location));
        put(
            &format!("{name}_partner_ball_ray_alignment"),
            relative
                .zip(ball_ray)
                .and_then(|(teammate, ball)| cosine(teammate, ball)),
        )?;
        put(
            &format!("{name}_toward_partner_speed"),
            toward_partner(frame, role),
        )?;
        let travel_direction = car
            .and_then(|car| car.linear_velocity)
            .and_then(Vector::horizontal_unit);
        put(
            &format!("{name}_partner_travel_line_distance"),
            relative
                .zip(travel_direction)
                .map(|(gap, direction)| gap.project(direction)[1].abs()),
        )?;
        let other_distance = match car {
            Some(car) => nearest(measurements.live, pair, index, time, true, |other| {
                Ok(other.location.horizontal_distance(car.location))
            })?,
            None => None,
        };
        put(
            &format!("{name}_nearest_other_teammate_distance"),
            other_distance,
        )?;
    }
    Ok(())
}

pub(super) fn interval(
    values: &mut Values,
    measurements: PairMeasurements<'_, '_>,
    interval: &PairInterval,
    play: &Play,
) -> Result<(), String> {
    let context = measurements.context;
    let pair = measurements.players;
    let times = &context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames;
    let frame = |index| Frame::new(context, pair, index);
    // Trace the uninterrupted decrease in pair separation preceding the interval.
    let distance = |index| frame(index).pair_vector().map(|gap| planar(gap).length());
    let mut first = interval.start_frame;
    while first > play.first
        && distance(first - 1)
            .zip(distance(first))
            .is_some_and(|(previous, current)| previous > current)
    {
        first -= 1;
    }
    let start = frame(interval.start_frame);
    let marker = frame(interval.frame);
    for (role, name) in schema::ROLES.iter().enumerate() {
        let approach = |index| toward_partner(frame(index), role).is_some_and(|speed| speed > 0.0);
        let onset = approach(interval.start_frame).then(|| {
            let mut onset = interval.start_frame;
            while onset > play.first && approach(onset - 1) {
                onset -= 1;
            }
            onset
        });
        values.float(
            &format!("{name}_pair_approach_start_s"),
            onset.map(|index| times[index].time - interval.start_time),
        )?;
        let displacement = onset.and_then(|index| {
            let prior = frame(index).cars[role]?;
            let current = start.cars[role]?;
            let direction = start.cars[1 - role]?
                .location
                .subtract(current.location)
                .horizontal_unit()?;
            Some(current.location.subtract(prior.location).dot(direction))
        });
        values.float(&format!("{name}_pair_approach_displacement"), displacement)?;
        // Compare the judged car's current position with the teammate's earlier route.
        let closest = marker.cars[role].and_then(|car| {
            (first..interval.frame)
                .filter_map(|index| {
                    let other = frame(index).cars[1 - role]?;
                    Some((index, car.location.horizontal_distance(other.location)))
                })
                .min_by(|left, right| left.1.total_cmp(&right.1))
        });
        values.float(
            &format!("{name}_earlier_partner_path_distance"),
            closest.map(|(_, distance)| distance),
        )?;
        values.float(
            &format!("{name}_earlier_partner_path_lag_s"),
            closest.map(|(index, _)| interval.raw_time - times[index].time),
        )?;
    }
    Ok(())
}
