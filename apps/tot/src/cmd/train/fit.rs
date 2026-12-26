//! The fit of a linear model: logistic regression with an L2 penalty.
//!
//! It minimizes the mean log loss plus `l2 / 2` times the sum of the squared weights, the bias one of
//! them. That sum has one minimum. Its curvature is at most a quarter of the rows' mean squared
//! norm (the bias counted as a feature that is always 1) plus `l2`, and at least `l2`, so gradient
//! descent with Nesterov's momentum reaches the minimum with fixed steps and no search along them.
//!
//! One thread, sums in order, and [`logistic`] is tot's own: the same rows give the same bits on
//! every platform.

use tot_model::math::logistic;

/// The fit is done when no part of the gradient is larger than this.
const TOLERANCE: f64 = 1e-6;

/// The most steps before the fit is given up.
const MAX_STEPS: u32 = 100_000;

/// The examples' features, each row holding only the ones that are not 0.
#[derive(Debug, Default)]
pub(super) struct Rows {
    /// Where each row ends in `at` and `values`.
    ends: Vec<usize>,
    at: Vec<u32>,
    values: Vec<f64>,
}

impl Rows {
    /// Adds a row: the number and value of each feature, a value of 0 left out.
    pub(super) fn push(&mut self, row: impl IntoIterator<Item = f64>) {
        for (i, v) in (0..).zip(row) {
            if v != 0.0 {
                self.at.push(i);
                self.values.push(v);
            }
        }
        self.ends.push(self.at.len());
    }

    /// Each row's features and their values.
    fn iter(&self) -> impl Iterator<Item = (&[u32], &[f64])> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts.zip(&self.ends).map(|(start, end)| (&self.at[start..*end], &self.values[start..*end]))
    }
}

/// A fitted model, and the steps it took.
#[derive(Debug, PartialEq)]
pub(super) struct Fit {
    pub(super) bias: f64,
    pub(super) weights: Vec<f64>,
    pub(super) steps: u32,
}

/// `at`'s next place: a step down `slope`, and past it by the momentum. `last` is where the step
/// before this one ended, and then where this one does.
fn step(at: &mut f64, last: &mut f64, slope: f64, size: f64, momentum: f64) {
    let new = *at - slope * size;
    *at = new + momentum * (new - *last);
    *last = new;
}

/// Fits `features` weights to `rows`, whose labels are `positive`, one each. `Err` has the largest part
/// of the gradient that was left when the steps ran out.
pub(super) fn fit(rows: &Rows, positive: &[bool], features: usize, l2: f64) -> Result<Fit, f64> {
    let count = positive.len() as f64;
    let squares: f64 = rows.values.iter().map(|v| v * v).sum();
    let most = 0.25 * (squares / count + 1.0) + l2;
    let root = (l2 / most).sqrt();
    let momentum = (1.0 - root) / (1.0 + root);

    let (mut bias, mut bias_ahead) = (0.0, 0.0);
    let (mut weights, mut ahead) = (vec![0.0; features], vec![0.0; features]);
    let mut slopes = vec![0.0; features];
    let mut steepest = f64::INFINITY;
    for steps in 1..=MAX_STEPS {
        let mut bias_slope = 0.0;
        slopes.fill(0.0);
        for ((at, values), positive) in rows.iter().zip(positive) {
            let mut margin = bias_ahead;
            for (i, v) in at.iter().zip(values) {
                margin += ahead[*i as usize] * v;
            }
            let error = logistic(margin) - f64::from(u8::from(*positive));
            bias_slope += error;
            for (i, v) in at.iter().zip(values) {
                slopes[*i as usize] += error * v;
            }
        }
        let slope = bias_slope / count + l2 * bias_ahead;
        steepest = slope.abs();
        step(&mut bias_ahead, &mut bias, slope, 1.0 / most, momentum);
        for ((at, last), slope) in ahead.iter_mut().zip(&mut weights).zip(&slopes) {
            let slope = slope / count + l2 * *at;
            steepest = steepest.max(slope.abs());
            step(at, last, slope, 1.0 / most, momentum);
        }
        if steepest <= TOLERANCE {
            return Ok(Fit { bias, weights, steps });
        }
    }
    Err(steepest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tear_pbt::prelude::*;
    use tear_pbt::property;

    fn rows(all: &[Vec<f64>]) -> Rows {
        let mut rows = Rows::default();
        for row in all {
            rows.push(row.iter().copied());
        }
        rows
    }

    /// What [`fit`] minimizes, worked out the plain way.
    fn loss(all: &[Vec<f64>], positive: &[bool], bias: f64, weights: &[f64], l2: f64) -> f64 {
        let mean = all.iter().zip(positive).map(|(row, positive)| {
            let margin = bias + row.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
            (if *positive { -margin } else { margin }).exp().ln_1p()
        });
        let squares = bias * bias + weights.iter().map(|w| w * w).sum::<f64>();
        mean.sum::<f64>() / positive.len() as f64 + l2 / 2.0 * squares
    }

    /// With no feature to tell them apart, the score of 1 positive in 4 is a quarter, less the pull
    /// of the penalty; with a feature that does, its weight has the label's sign.
    #[test]
    fn small_fits_are_what_they_should_be() {
        let share = fit(&rows(&vec![vec![]; 4]), &[true, false, false, false], 0, 1e-6).expect("fits");
        assert!((logistic(share.bias) - 0.25).abs() < 1e-4, "{share:?}");
        let all = [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let told = fit(&rows(&all), &[true, false], 3, 0.01).expect("fits");
        assert!(told.weights[0] > 1.0 && told.weights[1] < -1.0 && told.bias.abs() < 1e-3, "{told:?}");
        assert_eq!(told.weights[2].to_bits(), 0.0_f64.to_bits(), "a feature no row has");
    }

    /// No step away from the fit, along any one weight, lowers the loss; and a second fit has the same
    /// bits. Any rows, labels (all of one kind too) and penalty.
    #[test]
    fn the_fit_is_the_minimum() {
        let input = (gens::vec(gens::vec(gens::i64_range(-30..=30), 3..=3), 1..=12), gens::u64_range(0..=4095), gens::u64_range(0..=3));
        property(input, |cx, (all, labels, l2): (Vec<Vec<i64>>, u64, u64)| {
            let all: Vec<Vec<f64>> = all.iter().map(|r| r.iter().map(|v| *v as f64 / 10.0).collect()).collect();
            let positive: Vec<bool> = (0..all.len()).map(|i| labels >> i & 1 == 1).collect();
            let l2 = [0.001, 0.01, 0.1, 10.0][usize::try_from(l2).unwrap_or(0)];
            cx.collect(if positive.contains(&true) && positive.contains(&false) { "both labels" } else { "one label" });
            let found = fit(&rows(&all), &positive, 3, l2);
            prop_assert!(found.is_ok(), "{found:?}");
            let Ok(found) = found else { return };
            let least = loss(&all, &positive, found.bias, &found.weights, l2);
            for i in 0..4 {
                for by in [-0.1, 0.1] {
                    let (mut bias, mut weights) = (found.bias, found.weights.clone());
                    *weights.get_mut(i).unwrap_or(&mut bias) += by;
                    prop_assert!(loss(&all, &positive, bias, &weights, l2) > least, "weight {i} by {by}");
                }
            }
            prop_assert_eq!(Ok(found), fit(&rows(&all), &positive, 3, l2));
        })
        .check();
    }
}
