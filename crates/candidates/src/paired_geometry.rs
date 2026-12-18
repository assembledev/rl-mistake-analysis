use crate::feature_input::{Body, Vector};
use crate::feature_measurements::velocity_toward;
use subtr_actor::{BALL_COLLISION_RADIUS, CarHitbox, CarHitboxFamily};

pub(crate) fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator > 0.0).then(|| numerator / denominator)
}

pub(crate) fn planar(vector: Vector) -> Vector {
    Vector { z: 0.0, ..vector }
}

pub(crate) fn cosine(first: Vector, second: Vector) -> Option<f64> {
    Some(first.unit()?.dot(second.unit()?).clamp(-1.0, 1.0))
}

pub(crate) fn closing(body: &Body, target: &Body) -> Option<f64> {
    Some(
        body.linear_velocity?
            .subtract(target.linear_velocity?)
            .dot(target.location.subtract(body.location).unit()?),
    )
}

pub(crate) fn approach(body: &Body, target: &Body) -> Option<bool> {
    Some(velocity_toward(body, target)? > 0.0 && closing(body, target)? > 0.0)
}

#[derive(Clone, Copy)]
pub(crate) struct ContactBounds {
    pub radius: f64,
    pub floor_envelope: f64,
    pub car_radius: f64,
}

pub(crate) fn car_hitbox(family: Option<&str>) -> Result<Option<CarHitbox>, String> {
    let Some(family) = family else {
        return Ok(None);
    };
    let family = match family {
        "Breakout" => CarHitboxFamily::Breakout,
        "Dominus" => CarHitboxFamily::Dominus,
        "Hybrid" => CarHitboxFamily::Hybrid,
        "Merc" => CarHitboxFamily::Merc,
        "Octane" => CarHitboxFamily::Octane,
        "Plank" => CarHitboxFamily::Plank,
        _ => return Err(format!("unknown native car hitbox family {family}")),
    };
    Ok(Some(CarHitbox::for_family(family)))
}

pub(crate) fn contact_bounds(family: Option<&str>) -> Result<Option<ContactBounds>, String> {
    Ok(car_hitbox(family)?.map(contact_bounds_for))
}

pub(crate) fn contact_bounds_for(hitbox: CarHitbox) -> ContactBounds {
    let car_radius = f64::from(hitbox.length)
        .hypot(f64::from(hitbox.width))
        .hypot(f64::from(hitbox.height))
        / 2.0;
    ContactBounds {
        radius: car_radius + f64::from(BALL_COLLISION_RADIUS),
        floor_envelope: car_radius + f64::from(hitbox.offset).hypot(f64::from(hitbox.elevation)),
        car_radius,
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ContactWindow {
    Unknown,
    Empty,
    Observed { entry: f64, exit: f64 },
}

impl ContactWindow {
    pub(crate) fn vertical(body: Option<&Body>, ball: Option<&Body>, radius: Option<f64>) -> Self {
        let Some(((body, ball), radius)) = body.zip(ball).zip(radius) else {
            return Self::Unknown;
        };
        let Some(velocity) = body
            .linear_velocity
            .zip(ball.linear_velocity)
            .map(|(car, ball)| ball.z - car.z)
        else {
            return Self::Unknown;
        };
        let gap = ball.location.z - body.location.z;
        if velocity == 0.0 {
            return if gap.abs() <= radius {
                Self::Observed {
                    entry: 0.0,
                    exit: f64::INFINITY,
                }
            } else {
                Self::Empty
            };
        }
        let limits = [(-radius - gap) / velocity, (radius - gap) / velocity];
        let entry = limits[0].min(limits[1]).max(0.0);
        let exit = limits[0].max(limits[1]);
        if exit >= entry {
            Self::Observed { entry, exit }
        } else {
            Self::Empty
        }
    }

    pub(crate) fn radial(body: Option<&Body>, ball: Option<&Body>, radius: Option<f64>) -> Self {
        let Some(((body, ball), radius)) = body.zip(ball).zip(radius) else {
            return Self::Unknown;
        };
        let Some(relative_velocity) = body
            .linear_velocity
            .zip(ball.linear_velocity)
            .map(|(car, ball)| car.subtract(ball))
        else {
            return Self::Unknown;
        };
        let relative = ball.location.subtract(body.location);
        let gap = relative.length();
        let closing = relative
            .unit()
            .map_or(0.0, |direction| relative_velocity.dot(direction));
        if closing > 0.0 {
            Self::Observed {
                entry: ((gap - radius) / closing).max(0.0),
                exit: (gap + radius) / closing,
            }
        } else if gap <= radius {
            let exit = if closing == 0.0 {
                f64::INFINITY
            } else {
                (radius - gap) / -closing
            };
            Self::Observed { entry: 0.0, exit }
        } else {
            Self::Empty
        }
    }

    pub(crate) fn possible(self) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Empty => Some(false),
            Self::Observed { .. } => Some(true),
        }
    }

    pub(crate) fn entry(self) -> Option<f64> {
        match self {
            Self::Observed { entry, .. } => Some(entry),
            _ => None,
        }
    }

    pub(crate) fn overlap(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::Observed { entry: a, exit: b }, Self::Observed { entry: c, exit: d }) => {
                let (entry, exit) = (a.max(c), b.min(d));
                if entry <= exit {
                    Self::Observed { entry, exit }
                } else {
                    Self::Empty
                }
            }
        }
    }

    pub(crate) fn duration(self) -> Option<f64> {
        match self {
            Self::Observed { entry, exit } if exit.is_finite() => Some(exit - entry),
            Self::Empty => Some(0.0),
            _ => None,
        }
    }
}
