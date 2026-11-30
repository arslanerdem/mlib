//! Finding the lowest point of a function.
//!
//! For a smooth function, standing at a point, the gradient says which
//! way is downhill, but not how far to go or how the slope will bend.
//! L-BFGS remembers the last few steps it took and how the gradient
//! changed over each of them; from that it estimates the bend and
//! proposes a much better step than "straight downhill". It never builds
//! the full matrix of second derivatives, so it stays cheap with many
//! parameters. Each proposed step is then shortened until the function
//! really has gone down by a fair amount.
//!
//! A function with an L1 penalty added — a sum of absolute values — has
//! corners where the gradient does not exist, so L-BFGS cannot be used.
//! [`minimise_with_l1`] handles those: step downhill on the smooth part,
//! then pull every parameter towards zero by the penalty (a parameter
//! whose step does not clear the penalty lands on exactly zero, which is
//! the point of the penalty), with momentum to carry the search along
//! valleys (FISTA).

use std::collections::VecDeque;

/// How many past steps are remembered.
const MEMORY: usize = 10;

/// A step must lower the function by at least this share of what the
/// slope promised.
const ENOUGH_DECREASE: f64 = 1e-4;

/// Where a search ended.
pub(crate) struct Minimum {
    pub point: Vec<f64>,
    pub n_iterations: usize,
    /// Whether the slope fell below the tolerance, or steps stopped
    /// making any difference. `false` means the iterations ran out first.
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Minimise a function, starting from `start`.
///
/// `value_and_gradient(point)` returns the function's value at a point
/// and its gradient there. The search stops when no gradient entry is
/// larger than `tolerance` in size, or after `max_iterations` steps.
pub(crate) fn minimise(
    start: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    value_and_gradient: impl Fn(&[f64]) -> (f64, Vec<f64>),
) -> Minimum {
    let mut point = start;
    let (mut value, mut gradient) = value_and_gradient(&point);
    // Past steps: (the step taken, the change in gradient over it), oldest first.
    let mut history: VecDeque<(Vec<f64>, Vec<f64>)> = VecDeque::new();

    for iteration in 0..max_iterations {
        let steepest = gradient.iter().fold(0.0, |largest: f64, entry| largest.max(entry.abs()));
        if steepest <= tolerance {
            return Minimum { point, n_iterations: iteration, converged: true };
        }

        let direction = downhill_direction(&gradient, &history);
        let slope = dot(&gradient, &direction);
        // With no history the direction is the raw gradient, whose length
        // says nothing about distance: start with a step of length one.
        let mut step = if history.is_empty() { 1.0 / dot(&gradient, &gradient).sqrt().max(1.0) } else { 1.0 };

        // Shorten the step until the function has gone down enough.
        let moved = loop {
            let candidate: Vec<f64> = point.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
            let (new_value, new_gradient) = value_and_gradient(&candidate);
            if new_value <= value + ENOUGH_DECREASE * step * slope {
                break Some((candidate, new_value, new_gradient));
            }
            step /= 2.0;
            if step < 1e-12 {
                break None;
            }
        };
        // No step, however short, lowers the function: this is as low as
        // the arithmetic can tell.
        let Some((new_point, new_value, new_gradient)) = moved else {
            return Minimum { point, n_iterations: iteration, converged: true };
        };

        let taken: Vec<f64> = new_point.iter().zip(&point).map(|(new, old)| new - old).collect();
        let change: Vec<f64> = new_gradient.iter().zip(&gradient).map(|(new, old)| new - old).collect();
        // A step is worth remembering only if the slope along it increased,
        // as it does in a valley.
        if dot(&taken, &change) > 1e-12 * dot(&change, &change) {
            if history.len() == MEMORY {
                history.pop_front();
            }
            history.push_back((taken, change));
        }
        (point, value, gradient) = (new_point, new_value, new_gradient);
    }
    Minimum { point, n_iterations: max_iterations, converged: false }
}

/// The step L-BFGS proposes: downhill, corrected for the bend of the
/// function as learned from the remembered steps (the "two-loop
/// recursion"). With no history it is simply the negative gradient.
fn downhill_direction(gradient: &[f64], history: &VecDeque<(Vec<f64>, Vec<f64>)>) -> Vec<f64> {
    let mut direction: Vec<f64> = gradient.iter().map(|entry| -entry).collect();
    let add = |to: &mut [f64], amount: f64, of: &[f64]| to.iter_mut().zip(of).for_each(|(to, of)| *to += amount * of);

    // Newest step first.
    let mut amounts = Vec::new();
    for (taken, change) in history.iter().rev() {
        let amount = dot(taken, &direction) / dot(taken, change);
        add(&mut direction, -amount, change);
        amounts.push(amount);
    }
    // The newest step also gives the overall scale of the bend.
    if let Some((taken, change)) = history.back() {
        let scale = dot(taken, change) / dot(change, change);
        direction.iter_mut().for_each(|entry| *entry *= scale);
    }
    // Oldest step first.
    for ((taken, change), amount) in history.iter().zip(amounts.iter().rev()) {
        let correction = dot(change, &direction) / dot(taken, change);
        add(&mut direction, amount - correction, taken);
    }
    direction
}

/// Minimise a smooth function plus a weighted sum of absolute values (an
/// L1 penalty): `value_and_gradient` gives the smooth part, and `l1[i]`
/// is the penalty weight of parameter `i` — 0 for a parameter that is not
/// penalised, such as an intercept.
///
/// Each step goes downhill on the smooth part and is then pulled towards
/// zero by the penalty. The step length is shortened until the smooth
/// part at the new point is below what its slope at the old point
/// promised, and momentum (FISTA) carries the search along valleys; if a
/// step ever raises the total, the momentum restarts.
///
/// The search stops when the *gradient mapping* — how far the
/// pull-towards-zero step moves the point, per unit of step — is nowhere
/// larger than `tolerance`. For a parameter the penalty holds at zero,
/// the mapping measures how much weaker the pull towards moving it is
/// than the penalty, so this is the same flatness test as [`minimise`]'s
/// gradient test.
pub(crate) fn minimise_with_l1(
    start: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    l1: &[f64],
    value_and_gradient: impl Fn(&[f64]) -> (f64, Vec<f64>),
) -> Minimum {
    let total = |point: &[f64], smooth: f64| smooth + point.iter().zip(l1).map(|(x, w)| w * x.abs()).sum::<f64>();
    // Pull every parameter towards zero by `step` times its penalty
    // weight, stopping at zero.
    let pull_to_zero = |point: &mut [f64], step: f64| {
        for (x, w) in point.iter_mut().zip(l1) {
            let pull = step * w;
            *x = if *x > pull {
                *x - pull
            } else if *x < -pull {
                *x + pull
            } else {
                0.0
            };
        }
    };

    let mut point = start;
    let (start_value, _) = value_and_gradient(&point);
    let mut total_value = total(&point, start_value);
    // The extrapolated point the next step is taken from, and the
    // momentum's clock.
    let mut ahead = point.clone();
    let mut clock: f64 = 1.0;
    let mut step = 1.0;

    for iteration in 0..max_iterations {
        let (ahead_value, ahead_gradient) = value_and_gradient(&ahead);
        // The slope may have flattened since the step was last shortened,
        // so each step starts by trying a little longer than the last.
        step *= 1.1;
        // Shorten the step until the smooth part at the candidate is
        // below what its slope at the extrapolated point promised.
        let (candidate, candidate_value) = loop {
            let mut candidate: Vec<f64> = ahead.iter().zip(&ahead_gradient).map(|(y, g)| y - step * g).collect();
            pull_to_zero(&mut candidate, step);
            let (candidate_value, _) = value_and_gradient(&candidate);
            let (mut slope, mut distance) = (0.0, 0.0);
            for ((c, y), g) in candidate.iter().zip(&ahead).zip(&ahead_gradient) {
                slope += g * (c - y);
                distance += (c - y).powi(2);
            }
            if candidate_value <= ahead_value + slope + distance / (2.0 * step) {
                break (candidate, candidate_value);
            }
            step /= 2.0;
            if step < 1e-12 {
                // No step, however short, lowers the function: this is as
                // low as the arithmetic can tell.
                return Minimum { point, n_iterations: iteration, converged: true };
            }
        };

        // The gradient mapping: how far the step moved, per unit of step.
        let mapping = candidate.iter().zip(&ahead).map(|(c, y)| (y - c).abs() / step).fold(0.0, f64::max);
        let candidate_total = total(&candidate, candidate_value);
        if mapping <= tolerance {
            return Minimum { point: candidate, n_iterations: iteration + 1, converged: true };
        }

        // Momentum, restarted whenever the total went up.
        if candidate_total > total_value {
            ahead.clone_from(&candidate);
            clock = 1.0;
        } else {
            let new_clock = (1.0 + (1.0 + 4.0 * clock * clock).sqrt()) / 2.0;
            let carry = (clock - 1.0) / new_clock;
            ahead = candidate.iter().zip(&point).map(|(c, x)| c + carry * (c - x)).collect();
            clock = new_clock;
        }
        (point, total_value) = (candidate, candidate_total);
    }
    Minimum { point, n_iterations: max_iterations, converged: false }
}
