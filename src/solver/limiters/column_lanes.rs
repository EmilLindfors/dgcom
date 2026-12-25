//! The columns the Kuzmin limiter compares at equal heights, for a vector of
//! levels at a time.
//!
//! On a steep level ([`super::tracer_3d::STEEP_LEVEL`]) the limiter takes, at
//! the height of every node, the columns of the element's nodes
//! ([`columns_at_height`]) and the layer means of every other element of the
//! node's patch ([`pair_bounds_at`]): some 130 columns per layer of a P2
//! element, each a pair of cells around the height and a dozen operations on
//! it. Here all the steep levels of a node go through a column together. The
//! pairs are looked up level by level; the operations on them run on
//! [`LANES`] levels at once with `simd`, one by one without. Both are the
//! pointwise forms' operations in their order ([`Lane`]), so the values are
//! theirs to the bit.
//!
//! [`columns_at_height`]: super::tracer_3d::columns_at_height

use std::ops::Range;

use super::tracer_3d::{HeightBracket, bounds_of_pair, pair_bounds_at, value_beyond};
use crate::types::Lane;

/// Levels per vector, with `simd` or without (the scratch is padded to it).
const LANES: usize = 8;

/// How the operations take their numbers from the levels' arrays: one, or a
/// vector of them.
trait Vector: Copy {
    type Number: Lane;
    const WIDTH: usize;
    fn load(self, from: &[f64], at: usize) -> Self::Number;
    fn store(self, number: Self::Number, to: &mut [f64], at: usize);
}

#[cfg(any(test, not(feature = "simd")))]
#[derive(Clone, Copy)]
struct One;

#[cfg(any(test, not(feature = "simd")))]
impl Vector for One {
    type Number = f64;
    const WIDTH: usize = 1;

    #[inline(always)]
    fn load(self, from: &[f64], at: usize) -> f64 {
        from[at]
    }

    #[inline(always)]
    fn store(self, number: f64, to: &mut [f64], at: usize) {
        to[at] = number;
    }
}

#[cfg(feature = "simd")]
mod simd {
    use super::{LANES, Vector};
    use fearless_simd::{f64x8, prelude::*};

    #[derive(Clone, Copy)]
    pub(super) struct Eight<S>(pub S);

    impl<S: Simd> Vector for Eight<S> {
        type Number = f64x8<S>;
        const WIDTH: usize = LANES;

        #[inline(always)]
        fn load(self, from: &[f64], at: usize) -> f64x8<S> {
            f64x8::<S>::from_slice(self.0, &from[at..at + LANES])
        }

        #[inline(always)]
        fn store(self, number: f64x8<S>, to: &mut [f64], at: usize) {
            to[at..at + LANES].copy_from_slice(number.as_slice());
        }
    }
}

/// The nodes' columns of an element, `[node][level]`: the heights of the
/// cells, and for T and S the departures from the reference and the
/// reference itself.
#[derive(Clone, Copy)]
pub(super) struct NodeColumns<'a> {
    pub centres: &'a [f64],
    pub departures: [&'a [f64]; 2],
    pub references: [&'a [f64]; 2],
    /// The nodes' beds.
    pub beds: &'a [f64],
    /// The nodes' masses, 0 for a thin column, which is left out.
    pub mass: &'a [f64],
    pub n_levels: usize,
}

/// The layers of another element's column, `[level]`: their mean heights,
/// and for T and S the mean departures and the mean references.
#[derive(Clone, Copy)]
pub(super) struct MeanColumn<'a> {
    pub heights: &'a [f64],
    pub departures: [&'a [f64]; 2],
    pub references: [&'a [f64]; 2],
}

/// What an element's nodes find at their heights on `levels`, `[tracer]
/// [node][level − levels.start]` (rows of [`Self::row`] numbers), and the
/// scratch it is found with.
#[derive(Default)]
pub(super) struct AtHeights {
    /// The levels, all between the first and the last that is wanted.
    levels: Range<usize>,
    /// The levels' number, padded to whole vectors.
    row: usize,
    /// The element's own columns at the node's height.
    pub own: [Vec<f64>; 2],
    /// The bounds of its own columns there.
    pub own_range: [[Vec<f64>; 2]; 2],
    /// These and the patch's together.
    pub bounds: [[Vec<f64>; 2]; 2],
    pairs: Pairs,
    /// `[value, lower, upper]` of the node's columns so far, by their
    /// masses, and the masses.
    sums: [[Vec<f64>; 3]; 2],
    total: Vec<f64>,
}

/// Two cells of a column around every height of a node, `[level]`.
#[derive(Default)]
struct Pairs {
    /// Of T and S: the two cells' departures and references.
    departures: [[Vec<f64>; 2]; 2],
    references: [[Vec<f64>; 2]; 2],
    /// The reference at the node.
    at_node: [Vec<f64>; 2],
    /// The node's height, the lower cell's and the upper cell's.
    z: Vec<f64>,
    heights: [Vec<f64>; 2],
    /// What the column weighs at that height: 0 where it has no water.
    mass: Vec<f64>,
}

impl Pairs {
    fn clear(&mut self, row: usize) {
        let both = self.departures.iter_mut().chain(&mut self.references);
        for v in both
            .flatten()
            .chain(&mut self.at_node)
            .chain(&mut self.heights)
            .chain([&mut self.z, &mut self.mass])
        {
            v.clear();
            v.resize(row, 0.0);
        }
    }

    /// The bounds the pairs of tracer `c` from `at` on give the water
    /// between them, and their departures ([`bounds_of_pair`]).
    #[inline(always)]
    fn bounds<V: Vector>(&self, v: V, c: usize, at: usize) -> [V::Number; 4] {
        let [a, b] = self.departures[c].each_ref().map(|d| v.load(d, at));
        let [ref_a, ref_b] = self.references[c].each_ref().map(|r| v.load(r, at));
        let at_node = v.load(&self.at_node[c], at);
        let (lower, upper) = bounds_of_pair((a, b), (ref_a - at_node, ref_b - at_node));
        [lower, upper, a, b]
    }
}

impl AtHeights {
    /// Look the columns up at the heights of the element's nodes `nodes`
    /// that are not thin, on `levels`: its own nodes' and, for node `i`,
    /// the layer means `mean(e)` of the elements `patch(i)` but itself.
    pub fn fill<'a, P: Iterator<Item = usize>>(
        &mut self,
        levels: Range<usize>,
        nodes: NodeColumns,
        patch: impl Fn(usize) -> P,
        mean: impl Fn(usize) -> MeanColumn<'a>,
    ) {
        self.row = levels.len().next_multiple_of(LANES);
        self.levels = levels;
        let all = self.row * nodes.beds.len();
        let ranges = self.own_range.iter_mut().chain(&mut self.bounds).flatten();
        for v in self.own.iter_mut().chain(ranges) {
            v.clear();
            v.resize(all, 0.0);
        }
        self.pairs.clear(self.row);
        #[cfg(feature = "simd")]
        {
            use fearless_simd::{Level, dispatch};
            let level = Level::new();
            dispatch!(level, simd => self.fill_with(simd::Eight(simd), nodes, &patch, &mean));
        }
        #[cfg(not(feature = "simd"))]
        self.fill_with(One, nodes, &patch, &mean);
    }

    /// Where node `i`'s numbers on `level` stand.
    #[inline]
    pub fn at(&self, i: usize, level: usize) -> usize {
        i * self.row + level - self.levels.start
    }

    #[inline(always)]
    fn fill_with<'a, V: Vector, P: Iterator<Item = usize>>(
        &mut self,
        v: V,
        nodes: NodeColumns,
        patch: &impl Fn(usize) -> P,
        mean: &impl Fn(usize) -> MeanColumn<'a>,
    ) {
        let nl = nodes.n_levels;
        for i in (0..nodes.beds.len()).filter(|&i| nodes.mass[i] > 0.0) {
            let column = i * nl + self.levels.start..i * nl + self.levels.end;
            let n = column.len();
            self.pairs.z[..n].copy_from_slice(&nodes.centres[column.clone()]);
            for c in 0..2 {
                self.pairs.at_node[c][..n].copy_from_slice(&nodes.references[c][column.clone()]);
            }
            self.own_columns(v, i, nodes);
            for e in patch(i) {
                self.widen(v, i, mean(e));
            }
        }
    }

    /// The element's own columns at node `i`'s heights: their mean by mass,
    /// over the nodes with water there.
    #[inline(always)]
    fn own_columns<V: Vector>(&mut self, v: V, i: usize, nodes: NodeColumns) {
        let (nl, first, n) = (nodes.n_levels, self.levels.start, self.levels.len());
        let top = nl - 1;
        for sum in self.sums.iter_mut().flatten().chain([&mut self.total]) {
            sum.clear();
            sum.resize(self.row, 0.0);
        }
        let pairs = &mut self.pairs;
        for (j, &bed) in nodes.beds.iter().enumerate() {
            let mass = nodes.mass[j];
            if mass <= 0.0 {
                continue;
            }
            // The levels rise: the column has water from one of them on
            // (the node's own column is at its own height by definition)
            let from = match j == i {
                true => 0,
                false => pairs.z[..n].partition_point(|&z| z < bed),
            };
            if from == n {
                continue;
            }
            let block = j * nl..(j + 1) * nl;
            let centres = &nodes.centres[block.clone()];
            let departures = nodes.departures.map(|d| &d[block.clone()]);
            let references = nodes.references.map(|r| &r[block.clone()]);
            pairs.mass[..from].fill(0.0);
            let mut m = 0;
            for q in from..n {
                let z = pairs.z[q];
                pairs.mass[q] = mass;
                if top == 0 || z < centres[0] || z > centres[top] {
                    // One value, as two cells that agree
                    let end = if top == 0 || z < centres[0] { 0 } else { top };
                    for c in 0..2 {
                        let at_node = pairs.at_node[c][q];
                        let value = value_beyond(
                            departures[c][end],
                            references[c][end],
                            at_node,
                            nodes.departures[c][i * nl + first + q],
                        );
                        for cell in 0..2 {
                            pairs.departures[c][cell][q] = value;
                            pairs.references[c][cell][q] = at_node;
                        }
                    }
                    pairs.heights[0][q] = z;
                    pairs.heights[1][q] = z;
                    continue;
                }
                while m + 2 < nl && z >= centres[m + 1] {
                    m += 1;
                }
                for cell in 0..2 {
                    for c in 0..2 {
                        pairs.departures[c][cell][q] = departures[c][m + cell];
                        pairs.references[c][cell][q] = references[c][m + cell];
                    }
                    pairs.heights[cell][q] = centres[m + cell];
                }
            }
            pairs.mass[n..].fill(0.0);

            for at in (from / V::WIDTH * V::WIDTH..n).step_by(V::WIDTH) {
                let mass = v.load(&pairs.mass, at);
                let [below, above] = pairs.heights.each_ref().map(|h| v.load(h, at));
                let spacing = above - below;
                let zero = mass.constant(0.0);
                let fraction = (v.load(&pairs.z, at) - below) / spacing;
                let w = Lane::select(spacing.greater_than(zero), fraction, zero);
                for (c, sums) in self.sums.iter_mut().enumerate() {
                    let [lower, upper, a, b] = pairs.bounds(v, c, at);
                    let value = Lane::min(Lane::max(a + w * (b - a), lower), upper);
                    for (sum, part) in sums.iter_mut().zip([value, lower, upper]) {
                        let so_far = v.load(sum, at);
                        v.store(so_far + mass * part, sum, at);
                    }
                }
                let so_far = v.load(&self.total, at);
                v.store(so_far + mass, &mut self.total, at);
            }
        }

        for at in (0..n).step_by(V::WIDTH) {
            let to = i * self.row + at;
            // (a padded level has no mass: 0/0, and nobody reads it)
            let total = v.load(&self.total, at);
            for c in 0..2 {
                let [value, lower, upper] =
                    self.sums[c].each_ref().map(|sum| v.load(sum, at) / total);
                v.store(value, &mut self.own[c], to);
                let least = Lane::min(Lane::min(value, lower), upper);
                let most = Lane::max(Lane::max(value, lower), upper);
                for (end, bound) in [least, most].into_iter().enumerate() {
                    v.store(bound, &mut self.own_range[c][end], to);
                    v.store(bound, &mut self.bounds[c][end], to);
                }
            }
        }
    }

    /// Widen node `i`'s bounds by those of another element's `column`.
    #[inline(always)]
    fn widen<V: Vector>(&mut self, v: V, i: usize, column: MeanColumn) {
        let (first, n) = (self.levels.start, self.levels.len());
        let (nl, row) = (column.heights.len(), i * self.row);
        if !column.departures[0].iter().all(|d| d.is_finite()) {
            // An element with hardly any water, level by level
            for q in (0..n).filter(|q| column.departures[0][first + q].is_finite()) {
                let bracket = HeightBracket::find(column.heights, self.pairs.z[q], first + q);
                for c in 0..2 {
                    let (means, references) = (column.departures[c], column.references[c]);
                    let at_node = self.pairs.at_node[c][q];
                    let (lower, upper) = pair_bounds_at(&bracket, means, references, at_node);
                    let [lo, hi] = &mut self.bounds[c];
                    lo[row + q] = f64::min(lo[row + q], lower);
                    hi[row + q] = f64::max(hi[row + q], upper);
                }
            }
            return;
        }
        let pairs = &mut self.pairs;
        for q in 0..n {
            let lo = HeightBracket::lower_layer(column.heights, pairs.z[q], first + q);
            for (cell, layer) in [lo, (lo + 1).min(nl - 1)].into_iter().enumerate() {
                for c in 0..2 {
                    pairs.departures[c][cell][q] = column.departures[c][layer];
                    pairs.references[c][cell][q] = column.references[c][layer];
                }
            }
        }
        for at in (0..n).step_by(V::WIDTH) {
            for c in 0..2 {
                let [lower, upper, ..] = pairs.bounds(v, c, at);
                let [lo, hi] = &mut self.bounds[c];
                let (least, most) = (v.load(lo, row + at), v.load(hi, row + at));
                v.store(Lane::min(least, lower), lo, row + at);
                v.store(Lane::max(most, upper), hi, row + at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tracer_3d::columns_at_height;
    use super::*;

    /// An element's nodes with beds up to 60 m apart, one of them thin, and
    /// three other elements, one above most of the nodes, one without water
    /// on its upper layers: numbers in the ranges of the sea's, without
    /// order, and heights that coincide between the columns.
    struct Water {
        nl: usize,
        beds: Vec<f64>,
        mass: Vec<f64>,
        centres: Vec<f64>,
        departures: [Vec<f64>; 2],
        references: [Vec<f64>; 2],
        heights: Vec<f64>,
        means: [Vec<f64>; 2],
        mean_references: [Vec<f64>; 2],
    }

    impl Water {
        fn new(nl: usize) -> Self {
            let beds = vec![-80.0, -20.0, -60.0, -0.5, -40.0, -21.0, -80.0, -33.0, -57.0];
            let mass = [3.0, 1.0, 2.0, 0.0, 5.0, 1.5, 2.5, 1.0, 0.7].to_vec();
            let column = |bed: f64| (0..nl).map(move |l| bed * (nl - l) as f64 / nl as f64);
            let centres: Vec<f64> = beds.iter().flat_map(|&bed| column(bed)).collect();
            let heights: Vec<f64> = [-40.0, -5.0, -120.0].into_iter().flat_map(column).collect();
            let noise = |n: usize, seed: f64, size: f64| {
                (0..n).map(move |i| size * (seed * (i as f64 + 1.0) * 12.9898).sin())
            };
            let reference = |z: &f64| [8.0 + 3.0 * (z / 20.0).exp(), 34.0 + z / 100.0];
            let references = [0, 1].map(|c| centres.iter().map(|z| reference(z)[c]).collect());
            let mean_references = [0, 1].map(|c| heights.iter().map(|z| reference(z)[c]).collect());
            let mut means = [0.7, 1.3].map(|seed| noise(3 * nl, seed, 0.4).collect::<Vec<f64>>());
            for means in &mut means {
                means[3 * nl - nl.div_ceil(2) + 1..].fill(f64::NAN);
            }
            Self {
                nl,
                departures: [1.1, 0.3].map(|seed| noise(centres.len(), seed, 0.5).collect()),
                beds,
                mass,
                centres,
                references,
                heights,
                means,
                mean_references,
            }
        }

        fn nodes(&self) -> NodeColumns<'_> {
            NodeColumns {
                centres: &self.centres,
                departures: self.departures.each_ref().map(|d| &d[..]),
                references: self.references.each_ref().map(|r| &r[..]),
                beds: &self.beds,
                mass: &self.mass,
                n_levels: self.nl,
            }
        }

        fn mean(&self, e: usize) -> MeanColumn<'_> {
            let column = e * self.nl..(e + 1) * self.nl;
            MeanColumn {
                heights: &self.heights[column.clone()],
                departures: self.means.each_ref().map(|m| &m[column.clone()]),
                references: self.mean_references.each_ref().map(|r| &r[column.clone()]),
            }
        }

        /// `found` against the pointwise forms, to the bit, on `levels`.
        fn check(&self, found: &AtHeights, levels: Range<usize>) {
            let nl = self.nl;
            for i in (0..self.beds.len()).filter(|&i| self.mass[i] > 0.0) {
                for level in levels.clone() {
                    let nodes = self.nodes();
                    let own = columns_at_height(
                        nodes.centres,
                        nodes.beds,
                        |j| (self.mass[j] > 0.0).then_some(self.mass[j]),
                        nodes.departures,
                        nodes.references,
                        (i, level),
                        nl,
                    );
                    let (at, z) = (found.at(i, level), self.centres[i * nl + level]);
                    for c in 0..2 {
                        let (value, lower, upper) = own[c];
                        let range = (value.min(lower).min(upper), value.max(lower).max(upper));
                        let mut bounds = range;
                        for column in Self::patch(i).map(|e| self.mean(e)) {
                            if !column.departures[c][level].is_finite() {
                                continue;
                            }
                            let (lower, upper) = pair_bounds_at(
                                &HeightBracket::find(column.heights, z, level),
                                column.departures[c],
                                column.references[c],
                                self.references[c][i * nl + level],
                            );
                            bounds = (bounds.0.min(lower), bounds.1.max(upper));
                        }
                        let bits = |x: [f64; 5]| x.map(f64::to_bits);
                        let ([lo, hi], [low, high]) = (&found.own_range[c], &found.bounds[c]);
                        assert_eq!(
                            bits([found.own[c][at], lo[at], hi[at], low[at], high[at]]),
                            bits([value, range.0, range.1, bounds.0, bounds.1]),
                            "node {i}, level {level} of {nl}, tracer {c}"
                        );
                    }
                }
            }
        }

        /// The other elements in node `i`'s patch.
        fn patch(i: usize) -> impl Iterator<Item = usize> {
            (0..3).filter(move |e| i % 4 != *e)
        }
    }

    /// A vector of levels finds what each level finds alone, to the bit: on
    /// one layer to more than a vector, on all the levels and on some, with
    /// the crate's vectors and one by one.
    #[test]
    fn the_levels_together_find_what_each_finds_alone() {
        for nl in [1, 2, 3, 8, 20, 33] {
            let water = Water::new(nl);
            let mut found = AtHeights::default();
            for levels in [0..nl, nl / 3..nl, 0..nl.div_ceil(2)] {
                found.fill(levels.clone(), water.nodes(), Water::patch, |e| {
                    water.mean(e)
                });
                water.check(&found, levels.clone());
                // (over what the vectors left)
                found.fill_with(One, water.nodes(), &Water::patch, &|e| water.mean(e));
                water.check(&found, levels);
            }
        }
    }
}
