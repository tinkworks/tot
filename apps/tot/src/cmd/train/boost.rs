//! The fit of a tree model: gradient boosting on the log loss.
//!
//! Each round adds one tree, grown level by level. A node is split where the second-order estimate
//! of the loss falls the most, over every feature and every place between two of its values; a
//! missing value goes to the side that is better. Of splits whose gains come out the same the first is
//! kept: the lowest feature, then the lowest threshold.
//!
//! One thread, sums in the order of the values (then of the rows), and tot's own [`logistic`] and
//! [`ln`]: the same rows give the same bits on every platform.

use anyhow::ensure;
use serde::{Deserialize, Serialize};
use tot_model::math::{ln, logistic};

/// The least a split has to lower the loss by: less is a rounding error.
const LEAST_GAIN: f64 = 1e-6;

/// The most nodes of all trees together. A node is at most about 110 bytes of the model file, so
/// a file of these is within the loader's limit of 32 MiB.
const MAX_NODES: usize = 250_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    /// How many trees.
    pub(super) rounds: usize,
    /// The most splits from a root to a leaf.
    pub(super) depth: u32,
    /// The share of each tree's step that is taken.
    pub(super) learning_rate: f64,
    /// The penalty on the squared leaves.
    pub(super) l2: f64,
    /// The least weight (the sum of `p * (1 - p)`) on each side of a split.
    pub(super) min_weight: f64,
}

/// `model.trees` of a model file.
#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Ensemble {
    base_score: f64,
    pub(super) trees: Vec<Tree>,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Tree {
    nodes: Vec<Node>,
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Node {
    Split { feature: usize, threshold: f64, left: usize, right: usize, missing: Side },
    Leaf(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Side {
    Left,
    Right,
}

/// The sums over some rows of the loss's first and second derivatives by the margin.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    slope: f64,
    weight: f64,
}

impl Sums {
    fn plus(self, o: Sums) -> Sums {
        Sums { slope: self.slope + o.slope, weight: self.weight + o.weight }
    }

    fn minus(self, o: Sums) -> Sums {
        Sums { slope: self.slope - o.slope, weight: self.weight - o.weight }
    }

    /// How much the best leaf for these rows lowers the loss, twice.
    fn score(self, l2: f64) -> f64 {
        self.slope * self.slope / (self.weight + l2)
    }
}

/// The best split found for a node.
#[derive(Clone, Copy)]
struct Best {
    gain: f64,
    feature: usize,
    threshold: f64,
    missing: Side,
}

/// A node of the level being split, and where the pass over a feature's values has got to in it.
#[derive(Default)]
struct Open {
    all: Sums,
    best: Option<Best>,
    missing: Sums,
    left: Sums,
    last: Option<f64>,
}

impl Open {
    /// Tries a split here, the rows passed so far on the left, with the missing ones on either side.
    fn consider(&mut self, feature: usize, threshold: f64, sides: &[Side], s: &Settings) {
        for missing in sides {
            let left = if *missing == Side::Left { self.left.plus(self.missing) } else { self.left };
            let right = self.all.minus(left);
            if left.weight < s.min_weight || right.weight < s.min_weight {
                continue;
            }
            let gain = left.score(s.l2) + right.score(s.l2) - self.all.score(s.l2);
            if gain > self.best.map_or(LEAST_GAIN, |b| b.gain) {
                self.best = Some(Best { gain, feature, threshold, missing: *missing });
            }
        }
    }
}

/// A threshold with `low` below it and `high` not: halfway, if there is a number between them.
fn between(low: f64, high: f64) -> f64 {
    let middle = low / 2.0 + high / 2.0;
    if low < middle && middle <= high { middle } else { high }
}

/// Which side of a split `value` goes to.
fn side(value: f64, threshold: f64, missing: Side) -> Side {
    match value {
        v if v.is_nan() => missing,
        v if v < threshold => Side::Left,
        _ => Side::Right,
    }
}

/// One feature's rows: those with a value, by value and then by row, and those without.
struct Column {
    sorted: Vec<usize>,
    missing: Vec<usize>,
}

/// Fits trees to `rows`, each with `features` values, whose labels are `positive`, one each. Some
/// must be positive and some not. A value that is NaN is missing.
pub(super) fn fit(rows: &[Vec<f64>], positive: &[bool], features: usize, s: &Settings) -> anyhow::Result<Ensemble> {
    let columns: Vec<Column> = (0..features)
        .map(|f| {
            let (missing, mut sorted): (Vec<usize>, Vec<usize>) = (0..rows.len()).partition(|r| rows[*r][f].is_nan());
            sorted.sort_by(|a, b| rows[*a][f].total_cmp(&rows[*b][f]));
            Column { sorted, missing }
        })
        .collect();
    let yes = positive.iter().filter(|p| **p).count();
    let base_score = ln(yes as f64 / (positive.len() - yes) as f64);
    let mut margins = vec![base_score; rows.len()];
    let mut trees = Vec::new();
    let mut nodes = 0;
    for _ in 0..s.rounds {
        let each: Vec<Sums> = margins
            .iter()
            .zip(positive)
            .map(|(m, positive)| {
                let p = logistic(*m);
                Sums { slope: p - f64::from(u8::from(*positive)), weight: p * (1.0 - p) }
            })
            .collect();
        let (tree, leaves) = Round { rows, columns: &columns, each: &each, settings: s }.grow();
        for (margin, leaf) in margins.iter_mut().zip(leaves) {
            *margin += leaf;
        }
        nodes += tree.nodes.len();
        ensure!(nodes <= MAX_NODES, "more than {MAX_NODES} nodes after {} trees; lower trees.rounds or trees.depth", trees.len() + 1);
        trees.push(tree);
    }
    ensure!(nodes > trees.len(), "no split lowers the loss; lower trees.min_weight or trees.l2, or add examples");
    Ok(Ensemble { base_score, trees })
}

/// What one tree is grown from.
struct Round<'a> {
    rows: &'a [Vec<f64>],
    columns: &'a [Column],
    /// Each row's derivatives, at its margin before this tree.
    each: &'a [Sums],
    settings: &'a Settings,
}

impl Round<'_> {
    /// One tree, and what it adds to each row.
    fn grow(&self) -> (Tree, Vec<f64>) {
        let Round { rows, columns, each, settings: s } = *self;
        // The node each row is in, and the nodes of this level: those from `first` on.
        let mut at = vec![0_usize; rows.len()];
        let mut nodes = vec![Node::Leaf(0.0)];
        let mut first = 0;
        for depth in 0..=s.depth {
            let mut level: Vec<Open> = (first..nodes.len()).map(|_| Open::default()).collect();
            for (n, sums) in at.iter().zip(each) {
                if let Some(open) = n.checked_sub(first).and_then(|n| level.get_mut(n)) {
                    open.all = open.all.plus(*sums);
                }
            }
            if depth < s.depth {
                for (feature, column) in columns.iter().enumerate() {
                    self.search(&at, first, &mut level, feature, column);
                }
            }
            let next = nodes.len();
            for (n, open) in (first..).zip(&level) {
                let leaf = -open.all.slope / (open.all.weight + s.l2) * s.learning_rate;
                nodes[n] = match open.best {
                    None => Node::Leaf(leaf),
                    Some(Best { feature, threshold, missing, .. }) => {
                        let left = nodes.len();
                        nodes.extend([Node::Leaf(0.0), Node::Leaf(0.0)]);
                        Node::Split { feature, threshold, left, right: left + 1, missing }
                    }
                };
            }
            for (n, row) in at.iter_mut().zip(rows) {
                if let Node::Split { feature, threshold, left, right, missing } = nodes[*n] {
                    *n = if side(row[feature], threshold, missing) == Side::Left { left } else { right };
                }
            }
            if nodes.len() == next {
                break;
            }
            first = next;
        }
        let leaves = at.iter().map(|n| if let Node::Leaf(v) = nodes[*n] { v } else { 0.0 }).collect();
        (Tree { nodes }, leaves)
    }

    /// Looks for a better split on `feature` for every node of the level, in one pass over its values.
    fn search(&self, at: &[usize], first: usize, level: &mut [Open], feature: usize, column: &Column) {
        let Round { rows, each, settings: s, .. } = *self;
        for open in &mut *level {
            (open.missing, open.left, open.last) = (Sums::default(), Sums::default(), None);
        }
        for row in &column.missing {
            if let Some(open) = at[*row].checked_sub(first).and_then(|n| level.get_mut(n)) {
                open.missing = open.missing.plus(each[*row]);
            }
        }
        for open in &mut *level {
            // Only what is missing on the left, as no value is below this, and every value on the right.
            open.consider(feature, -f64::MAX, &[Side::Left], s);
        }
        for row in &column.sorted {
            let Some(open) = at[*row].checked_sub(first).and_then(|n| level.get_mut(n)) else { continue };
            let value = rows[*row][feature];
            if let Some(last) = open.last.filter(|last| *last < value) {
                open.consider(feature, between(last, value), &[Side::Right, Side::Left], s);
            }
            open.left = open.left.plus(each[*row]);
            open.last = Some(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tear_pbt::prelude::*;
    use tear_pbt::property;

    const ONE: Settings = Settings { rounds: 1, depth: 1, learning_rate: 1.0, l2: 0.0, min_weight: 0.0 };

    fn trained(rows: &[Vec<f64>], positive: &[bool], features: usize, s: &Settings) -> Ensemble {
        fit(rows, positive, features, s).expect("a fit")
    }

    fn split(tree: &Tree) -> Option<(usize, f64, Side)> {
        match tree.nodes.first() {
            Some(Node::Split { feature, threshold, missing, .. }) => Some((*feature, *threshold, *missing)),
            _ => None,
        }
    }

    /// The first tree splits halfway between the two kinds, on the feature that tells them apart, and
    /// its leaves are the Newton step: with equal shares, 2 up and 2 down.
    #[test]
    fn one_split_is_where_and_what_it_should_be() {
        let rows = [vec![5.0, 1.0], vec![5.0, 2.0], vec![5.0, 4.0], vec![5.0, 9.0]];
        let found = trained(&rows, &[true, true, false, false], 2, &ONE);
        assert_eq!(found.base_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(found.trees.len(), 1);
        assert_eq!(split(&found.trees[0]), Some((1, 3.0, Side::Right)));
        assert_eq!(found.trees[0].nodes[1..], [Node::Leaf(2.0), Node::Leaf(-2.0)]);
    }

    /// Two rounds worked out by hand: the penalty and the learning rate are in each leaf, and the
    /// second tree starts from the margins that the first one gives.
    #[test]
    fn each_tree_adds_to_the_ones_before() {
        let s = Settings { rounds: 2, learning_rate: 0.5, l2: 1.0, ..ONE };
        let found = trained(&[vec![0.0], vec![1.0]], &[true, false], 1, &s);
        // At 0 each slope is a half and each weight a quarter.
        let first = 0.5 / (0.25 + 1.0) * 0.5;
        let p = logistic(first);
        let second = (1.0 - p) / (p * (1.0 - p) + 1.0) * 0.5;
        assert_eq!(found.trees.len(), 2);
        for (tree, leaf) in found.trees.iter().zip([first, second]) {
            assert!(
                matches!(tree.nodes[..], [Node::Split { .. }, Node::Leaf(a), Node::Leaf(b)] if (a - leaf).abs() < 1e-12 && (b + leaf).abs() < 1e-12),
                "{tree:?}"
            );
        }
    }

    #[test]
    fn a_tree_is_as_deep_as_it_may_be() {
        let rows: Vec<Vec<f64>> = (0..8).map(|i| vec![f64::from(i)]).collect();
        let positive: Vec<bool> = (0..8).map(|i| i % 2 == 0).collect();
        for (depth, most) in [(1, 3), (2, 7)] {
            let nodes = trained(&rows, &positive, 1, &Settings { depth, ..ONE }).trees[0].nodes.len();
            assert!((3..=most).contains(&nodes) && (depth == 1 || nodes > 3), "depth {depth}: {nodes} nodes");
        }
    }

    /// A round that finds no split only moves the base, and a later one can split again.
    #[test]
    fn a_round_without_a_split_is_not_the_last() {
        let s = Settings { rounds: 40, depth: 1, learning_rate: 1.0, l2: 0.01, min_weight: 0.05 };
        let mut again = false;
        for labels in 1..7 {
            let positive: Vec<bool> = (0..3).map(|i| labels >> i & 1 == 1).collect();
            let sizes: Vec<usize> =
                trained(&[vec![0.0], vec![1.0], vec![2.0]], &positive, 1, &s).trees.iter().map(|t| t.nodes.len()).collect();
            again |= sizes.iter().skip_while(|n| **n > 1).any(|n| *n > 1);
        }
        assert!(again);
    }

    #[test]
    fn trees_that_never_split_or_are_too_many_are_refused() {
        let rows: Vec<Vec<f64>> = (0..8).map(|i| vec![f64::from(i)]).collect();
        let positive: Vec<bool> = (0..8).map(|i| i % 2 == 0).collect();
        let err = |s: &Settings| fit(&rows, &positive, 1, s).expect_err("refused").to_string();
        assert!(err(&Settings { min_weight: 9.0, ..ONE }).contains("no split lowers the loss"));
        let many = err(&Settings { rounds: MAX_NODES, learning_rate: 0.001, l2: 1.0, ..ONE });
        assert!(many.contains("lower trees.rounds or trees.depth"), "{many}");
    }

    /// A missing value goes to the side it is like, and being missing can be all that tells.
    #[test]
    fn missing_values_go_where_they_belong() {
        let rows = [vec![1.0], vec![2.0], vec![8.0], vec![f64::NAN]];
        assert_eq!(split(&trained(&rows, &[true, true, false, true], 1, &ONE).trees[0]), Some((0, 5.0, Side::Left)));
        assert_eq!(split(&trained(&rows, &[true, true, false, false], 1, &ONE).trees[0]), Some((0, 5.0, Side::Right)));
        let rows = [vec![1.0], vec![2.0], vec![f64::NAN], vec![f64::NAN]];
        assert_eq!(split(&trained(&rows, &[true, true, false, false], 1, &ONE).trees[0]), Some((0, -f64::MAX, Side::Left)));
    }

    #[test]
    fn a_threshold_parts_even_neighbors() {
        for (low, high) in [(1.0, 1.0_f64.next_up()), (0.0, f64::from_bits(1)), (-f64::MAX, f64::MAX), (-1.0, 3.0)] {
            let t = between(low, high);
            assert!(low < t && t <= high, "{low} {t} {high}");
        }
    }

    /// The root's split is as good as the best of all of them, tried one by one, and no split is made
    /// that leaves too little on a side. Any rows, missing values too.
    #[test]
    fn the_root_split_is_the_best_one() {
        let value = gens::i64_range(-4..=4);
        let input = (gens::vec(gens::vec(value, 2..=2), 2..=10), gens::u64_range(0..=1023), gens::u64_range(0..=2));
        property(input, |cx, (all, labels, least): (Vec<Vec<i64>>, u64, u64)| {
            let rows: Vec<Vec<f64>> = all.iter().map(|r| r.iter().map(|v| if *v == 4 { f64::NAN } else { *v as f64 }).collect()).collect();
            let positive: Vec<bool> = (0..rows.len()).map(|i| labels >> i & 1 == 1).collect();
            if !positive.contains(&true) || !positive.contains(&false) {
                return;
            }
            let s = Settings { l2: 1.0, min_weight: least as f64 / 4.0, ..ONE };
            let p = positive.iter().filter(|p| **p).count() as f64 / rows.len() as f64;
            let gain = |(feature, threshold, missing): (usize, f64, Side)| {
                let (mut left, mut right) = (Sums::default(), Sums::default());
                for (row, positive) in rows.iter().zip(&positive) {
                    let one = Sums { slope: p - f64::from(u8::from(*positive)), weight: p * (1.0 - p) };
                    let to = if side(row[feature], threshold, missing) == Side::Left { &mut left } else { &mut right };
                    *to = to.plus(one);
                }
                let enough = left.weight.min(right.weight) >= s.min_weight - 1e-9;
                enough.then(|| left.score(1.0) + right.score(1.0) - left.plus(right).score(1.0))
            };
            let mut most = 0.0_f64;
            for feature in 0..2 {
                for threshold in (-4..=4).map(|t| f64::from(t) + 0.5) {
                    for missing in [Side::Left, Side::Right] {
                        most = most.max(gain((feature, threshold, missing)).unwrap_or(0.0));
                    }
                }
            }
            let found = fit(&rows, &positive, 2, &s).ok().and_then(|e| split(&e.trees[0]));
            cx.collect(if found.is_some() { "split" } else { "no split" });
            let got = found.map_or(Some(0.0), gain);
            prop_assert!(got.is_some_and(|got| (got - most).abs() < 2e-6), "{found:?} gains {got:?}, the best {most}");
        })
        .check();
    }
}
