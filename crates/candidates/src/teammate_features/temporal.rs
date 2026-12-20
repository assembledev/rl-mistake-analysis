use super::{Frame, PairInterval, PairedFeatureKind, horizontal_opponent_distance};
use crate::feature_context::Context;
use crate::feature_geometry::point_goal_opening_distance;
use crate::feature_input::{Body, Metadata};
use crate::feature_measurements::{team_basis, time_weighted_mean};
use crate::feature_values::Values;
use crate::live_play::{Play, Player};
use crate::paired_geometry::{cosine, planar};

fn minimum<'a>(
    samples: &[Frame<'a>],
    mut measure: impl FnMut(Frame<'a>) -> Option<f64>,
) -> Option<(usize, f64)> {
    let mut best = (0, measure(*samples.first()?)?);
    for (index, sample) in samples.iter().enumerate().skip(1) {
        let value = measure(*sample)?;
        if value < best.1 {
            best = (index, value);
        }
    }
    Some(best)
}

fn mean<'a>(
    samples: &[Frame<'a>],
    times: &[Metadata],
    mut measure: impl FnMut(Frame<'a>) -> Option<f64>,
) -> Option<f64> {
    time_weighted_mean(times, Some((0, samples.len() - 1)), |index| {
        measure(samples[index])
    })
}

fn fraction(
    samples: &[Frame<'_>],
    times: &[Metadata],
    mut predicate: impl FnMut(usize, Frame<'_>) -> Option<bool>,
) -> Option<f64> {
    let mut prior = predicate(0, *samples.first()?)?;
    let mut elapsed = 0.0;
    for (index, sample) in samples.iter().enumerate().skip(1) {
        let current = predicate(index, *sample)?;
        if prior && current {
            elapsed += times[index].time - times[index - 1].time;
        }
        prior = current;
    }
    let duration = times.last()?.time - times.first()?.time;
    (duration > 0.0).then(|| elapsed / duration)
}

fn same_nonzero_direction(first: f64, second: f64) -> bool {
    first > 0.0 && second > 0.0 || first < 0.0 && second < 0.0
}

fn approach_onset(
    context: &Context<'_>,
    pair: [&Player<'_>; 2],
    role: usize,
    first: usize,
    play: &Play,
) -> Option<usize> {
    if !Frame::new(context, pair, first).approach(role)? {
        return None;
    }
    let mut start = first;
    while start > play.first {
        if !Frame::new(context, pair, start - 1).approach(role)? {
            break;
        }
        start -= 1;
    }
    Some(start)
}

fn approach_end(
    context: &Context<'_>,
    pair: [&Player<'_>; 2],
    role: usize,
    marker: usize,
    play: &Play,
) -> Option<usize> {
    if !Frame::new(context, pair, marker).approach(role)? {
        return None;
    }
    for frame in marker + 1..=play.end {
        if !Frame::new(context, pair, frame).approach(role)? {
            return Some(frame);
        }
    }
    None
}

fn elevated_ascent_start(
    context: &Context<'_>,
    pair: [&Player<'_>; 2],
    role: usize,
    first: usize,
    last: usize,
    floor_envelope: f64,
) -> Option<usize> {
    for frame in (first..=last).rev() {
        let body = Frame::new(context, pair, frame).cars[role]?;
        if body.location.z > floor_envelope && body.linear_velocity?.z > 0.0 {
            let mut onset = frame;
            while onset > first {
                let previous = Frame::new(context, pair, onset - 1).cars[role]?;
                if previous.location.z <= floor_envelope || previous.linear_velocity?.z <= 0.0 {
                    break;
                }
                onset -= 1;
            }
            return Some(onset);
        }
    }
    None
}

pub(super) fn measure(
    kind: PairedFeatureKind,
    values: &mut Values,
    measurements: super::PairMeasurements<'_, '_>,
    interval: &PairInterval,
    play: &Play,
) -> Result<(), String> {
    let super::PairMeasurements {
        context,
        live,
        players: pair,
        bounds,
    } = measurements;
    let metadata = &context
        .analysis
        .outputs
        .replay_data
        .frame_data
        .metadata_frames;
    let first = interval.start_frame;
    let last = interval.end_frame;
    let marker = interval.frame - first;
    let samples: Vec<_> = (first..=last)
        .map(|frame| Frame::new(context, pair, frame))
        .collect();
    let times = &metadata[first..=last];
    let relative_time = |index: usize| times[index].time - interval.start_time;
    let pair_min = minimum(&samples, |frame| frame.pair_distance(kind));
    values.float("pair_distance_min", pair_min.map(|(_, distance)| distance))?;
    values.float(
        "pair_distance_mean",
        mean(&samples, times, |frame| frame.pair_distance(kind)),
    )?;
    values.float(
        "pair_closest_time_s",
        pair_min.map(|(index, _)| relative_time(index)),
    )?;
    let closest = [0, 1].map(|role| minimum(&samples, |sample| sample.ball_distance(role)));
    for (role, name) in super::schema::ROLES.iter().enumerate() {
        let nearest = closest[role];
        values.float(
            &format!("{name}_ball_distance_min"),
            nearest.map(|(_, distance)| distance),
        )?;
        values.float(
            &format!("{name}_ball_closest_time_s"),
            nearest.map(|(index, _)| relative_time(index)),
        )?;
        values.float(
            &format!("{name}_ball_distance_mean"),
            mean(&samples, times, |sample| sample.ball_distance(role)),
        )?;
    }
    values.float(
        "planar_velocity_alignment_mean",
        mean(&samples, times, Frame::velocity_alignment),
    )?;
    values.float(
        "both_ball_closing_fraction",
        fraction(&samples, times, |_, sample| {
            sample
                .approach(0)
                .zip(sample.approach(1))
                .map(|(a, b)| a && b)
        }),
    )?;
    if kind == PairedFeatureKind::StackedTooClose {
        values.float(
            "relative_ball_gap_mean",
            mean(&samples, times, Frame::relative_ball_gap),
        )?;
        values.float(
            "same_ballward_role_fraction",
            fraction(&samples, times, |_, frame| {
                Some(same_nonzero_direction(
                    frame.planar_ballward(0)?,
                    frame.planar_ballward(1)?,
                ))
            }),
        )?;
        let attack = team_basis(pair[0].team);
        values.float(
            "same_goalward_role_fraction",
            fraction(&samples, times, |_, frame| {
                Some(same_nonzero_direction(
                    frame.cars[0]?.linear_velocity?.dot(attack),
                    frame.cars[1]?.linear_velocity?.dot(attack),
                ))
            }),
        )?;
        values.float(
            "mutual_approach_fraction",
            fraction(&samples, times, |_, frame| {
                let gap = planar(frame.pair_vector()?);
                let subject = planar(frame.cars[0]?.linear_velocity?);
                let teammate = planar(frame.cars[1]?.linear_velocity?);
                Some(gap.dot(subject) > 0.0 && gap.dot(teammate) < 0.0)
            }),
        )?;
        let opening = samples[0].pair_vector().map(planar);
        let anchor = samples[marker].pair_vector().map(planar);
        let closing = samples[last - first].pair_vector().map(planar);
        values.float(
            "relative_order_start_marker_cosine",
            opening.zip(anchor).and_then(|(a, b)| cosine(a, b)),
        )?;
        values.float(
            "relative_order_marker_end_cosine",
            anchor.zip(closing).and_then(|(a, b)| cosine(a, b)),
        )?;
        for (role, role_name) in super::schema::ROLES.iter().enumerate() {
            let displacement = samples[0].cars[role]
                .zip(samples[marker].cars[role])
                .map(|(start, end)| planar(end.location.subtract(start.location)));
            let contribution = opening
                .and_then(|gap| gap.horizontal_unit())
                .zip(displacement)
                .map(|(axis, distance)| axis.dot(distance) * if role == 0 { 1.0 } else { -1.0 });
            values.float(
                &format!("{role_name}_convergence_displacement"),
                contribution,
            )?;
        }
        let mut nearer = Vec::new();
        for (index, frame) in samples.iter().enumerate() {
            let time = times[index].time;
            let result = if let (Some(a), Some(b), Some(gap)) =
                (frame.cars[0], frame.cars[1], frame.pair_distance(kind))
            {
                let a = horizontal_opponent_distance(live, pair, first + index, time, a)?;
                let b = horizontal_opponent_distance(live, pair, first + index, time, b)?;
                a.zip(b).map(|(a, b)| gap < a && gap < b)
            } else {
                None
            };
            nearer.push(result);
        }
        values.float(
            "pair_nearer_than_opponents_fraction",
            fraction(&samples, times, |index, _| nearer[index]),
        )?;
    } else {
        let approach_ends =
            [0, 1].map(|role| approach_end(context, pair, role, interval.frame, play));
        for (role, role_name) in super::schema::ROLES.iter().enumerate() {
            let onset = approach_onset(context, pair, role, first, play);
            let end = approach_ends[role];
            values.float(
                &format!("{role_name}_approach_start_s"),
                onset.map(|frame| metadata[frame].time - interval.start_time),
            )?;
            values.float(
                &format!("{role_name}_approach_end_s"),
                end.map(|frame| metadata[frame].time - interval.start_time),
            )?;
            let elevated = |body: &Body| Some(body.location.z > bounds[role]?.floor_envelope);
            values.float(
                &format!("{role_name}_elevated_ascent_start_s"),
                onset
                    .zip(closest[role])
                    .zip(bounds[role])
                    .and_then(|((onset, (closest, _)), bounds)| {
                        elevated_ascent_start(
                            context,
                            pair,
                            role,
                            onset,
                            first + closest,
                            bounds.floor_envelope,
                        )
                    })
                    .map(|frame| metadata[frame].time - interval.start_time),
            )?;
            values.float(
                &format!("{role_name}_elevated_fraction"),
                fraction(&samples, times, |_, frame| elevated(frame.cars[role]?)),
            )?;
            let vertical_gap = minimum(&samples, |sample| {
                Some((sample.ball?.location.z - sample.cars[role]?.location.z).abs())
            });
            values.float(
                &format!("{role_name}_min_vertical_ball_gap"),
                vertical_gap.map(|(_, distance)| distance),
            )?;
        }
        let withdrawal = approach_ends[0]
            .zip(approach_ends[1])
            .filter(|(a, b)| a != b)
            .map(|(a, b)| {
                (
                    usize::from(a > b),
                    Frame::new(context, pair, a.min(b)),
                    Frame::new(context, pair, a.max(b)),
                )
            });
        values.boolean(
            "subject_withdrew_first",
            withdrawal.map(|(role, _, _)| role == 0),
        );
        values.float(
            "withdrawal_ball_distance_change",
            withdrawal.and_then(|(role, before, after)| {
                Some(after.ball_distance(role)? - before.ball_distance(role)?)
            }),
        )?;
        let goal_distance = |frame: Frame<'_>, role: usize| {
            frame.cars[role]
                .map(|car| point_goal_opening_distance(car.location, !pair[0].team))
                .transpose()
        };
        let goal_change = if let Some((role, before, after)) = withdrawal {
            goal_distance(before, role)?
                .zip(goal_distance(after, role)?)
                .map(|(before, after)| after - before)
        } else {
            None
        };
        values.float("withdrawal_own_goal_distance_change", goal_change)?;
        values.float(
            "withdrawal_pair_distance_change",
            withdrawal.and_then(|(_, before, after)| {
                Some(after.pair_distance(kind)? - before.pair_distance(kind)?)
            }),
        )?;
    }
    Ok(())
}
