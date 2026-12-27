//! The static equilibrium of a network of ropes and chains: a fish farm on
//! its moorings ([`super::FarmMoorings`]).
//!
//! # Model
//!
//! A line ([`CableLine`]) is made of ropes and chains end to end
//! ([`Cable`]), each cut into straight elements of unstretched length `l₀`
//! that pull and never push,
//!
//! ```text
//! T = EA max(l/l₀ − 1, 0),
//! ```
//!
//! (rounded over a stretch of 10⁻⁵ about `l = l₀`, so that its slope has no
//! jump) with their weight in water halved onto their two ends. Lines meet in
//! joints ([`Joint`]): a coupling plate under its buoy, or a cage's collar,
//! a rigid ring that moves without turning, each line at its own point of
//! it. A joint's float lifts in proportion to how deep it is drawn, up to
//! what it can carry. A line's inner points rest on the bed, which pushes
//! along its normal (stiff, without friction).
//!
//! The equilibrium is the minimum of the potential energy
//!
//! ```text
//! E(x) = Σ ½ EA l₀ max(l/l₀ − 1, 0)² + Σ w z + floats + bed − Σ F·x.
//! ```
//!
//! Every term is convex in the points' positions (the length of a segment
//! is, and so is an increasing convex function of it; the bed's is if the bed
//! is flat or hollow), so the equilibrium exists for loads the lines can
//! take and is the only one but for slack lines, and a Newton iteration with
//! a line search gets there from any start. The line search needs the
//! gradient alone: along a descent direction the derivative of a convex
//! function grows, and the step is where it has nearly vanished, short of
//! Newton's own or beyond it.
//!
//! Each Newton step eliminates a line's inner points one after another (a
//! block-tridiagonal system, 3 × 3 blocks), which leaves a dense system of
//! the joints: the cost is linear in the lines' elements, and a farm of 40
//! lines takes a few milliseconds.
//!
//! The discretization is second order in the elements' length against the
//! elastic catenary (Irvine, *Cable Structures*, 1981), with the forces at the
//! ends taken as the reactions there; the tests hold it to that, to the
//! catenary with a part on the bed (Jonkman, 2007, NREL/TP-500-41958) and to
//! a network solved by MoorPy (`scripts/moorpy_farm.py`).

use faer::linalg::solvers::Solve;
use faer::{Mat, Side};

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

/// How hard the bed pushes back per metre a point of a line is in it (N/m):
/// a chain's element rests within a centimetre of it.
const BED_STIFFNESS: f64 = 1e5;
/// Added to every point's stiffness (N/m), which holds the points of a slack
/// line. It slows the iteration and does not move the equilibrium.
const HOLD: f64 = 5.0;
/// The equilibrium's largest force out of balance at a point (N).
const BALANCED: f64 = 1e-2;
/// The range of stretch, half on either side of none, over which an element
/// takes its stiffness up in proportion: a jump there from none to `EA` has
/// Newton's method step back and forth over it at a line that is all but
/// slack. A line that is taut pulls as if it were not there.
const TAUT: f64 = 1e-5;
/// The farthest a step goes along Newton's direction, over the whole step.
const FARTHEST: f64 = 1e4;
/// Newton steps before giving up.
const MAX_STEPS: usize = 500;

/// A rope or a chain of one kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cable {
    /// Its length without tension (m)
    pub length: f64,
    /// Its stiffness `EA` (N): the tension over the share it stretches
    pub stiffness: f64,
    /// Its weight in water (N/m; negative for a rope that floats)
    pub weight: f64,
}

/// What one end of a line is made fast to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineEnd {
    /// A point that does not move: an anchor, a bolt
    Fixed(V3),
    /// A joint, at `arm` from its own place
    Joint { joint: usize, arm: V3 },
}

/// A line of the network.
#[derive(Clone, Debug, PartialEq)]
pub struct CableLine {
    /// What it is made fast to at its first and last end
    pub ends: [LineEnd; 2],
    /// What it is made of, from its first end to its last
    pub cables: Vec<Cable>,
    /// The bed's height (m) under it at equal steps from its first end to its
    /// last, straight between them (one value: a level bed); empty for a line
    /// that never comes near it
    pub bed: Vec<f64>,
}

/// What holds a joint up: nothing above `level`, then in proportion to how far
/// it is drawn below it, up to `lift` at `height` further down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Float {
    /// The joint's height, over the water's surface, where the float is
    /// out of the water (m; −8: a plate on 8 m of rope under its buoy)
    pub level: f64,
    /// What it carries drawn under (N)
    pub lift: f64,
    /// The float's own height (m)
    pub height: f64,
}

/// A point where lines meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    /// Where the search for the equilibrium starts
    pub start: V3,
    /// What holds it up, if anything does
    pub float: Option<Float>,
}

/// Where every point of a [`CableNet`] is: the start of a search, and its
/// result. A result is the best start for a load near its own.
#[derive(Clone, Debug, PartialEq)]
pub struct NetShape {
    joints: Vec<V3>,
    /// The lines' inner points, line after line
    inner: Vec<V3>,
}

impl NetShape {
    /// The joints' places.
    pub fn joints(&self) -> &[V3] {
        &self.joints
    }
}

/// The search for an equilibrium ended without one: the loads are more than
/// the lines hold, or a joint has nothing to hold it.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("no equilibrium of the lines within {steps} steps: {unbalanced:.1} N out of balance")]
pub struct Unbalanced {
    /// Newton steps taken
    pub steps: usize,
    /// The largest force left out of balance at a point (N)
    pub unbalanced: f64,
}

/// One straight element of a line.
#[derive(Clone, Copy, Debug)]
struct Element {
    length: f64,
    stiffness: f64,
    /// Its whole weight (N)
    weight: f64,
}

#[derive(Clone, Debug)]
struct Chain {
    ends: [LineEnd; 2],
    elements: Vec<Element>,
    bed: Vec<f64>,
    /// First of its inner points in [`NetShape::inner`]
    first: usize,
}

/// A network of ropes and chains (see the [module docs](self)).
#[derive(Clone, Debug)]
pub struct CableNet {
    joints: Vec<Joint>,
    lines: Vec<Chain>,
    n_inner: usize,
}

/// Work arrays of a search, kept between searches.
#[derive(Default)]
struct Work {
    /// Per inner point: its eliminated diagonal's inverse, its coupling to
    /// the line's first end and its right-hand side
    inverse: Vec<M3>,
    to_first: Vec<M3>,
    rhs: Vec<V3>,
    /// ... and the element after it
    next: Vec<M3>,
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn matvec(m: &M3, v: V3) -> V3 {
    m.map(|row| dot(row, v))
}
fn transposed(m: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[j][i]))
}
fn matmul(a: &M3, b: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn plus(a: &M3, b: &M3, scale: f64) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| a[i][j] + scale * b[i][j]))
}
/// The inverse of a symmetric positive definite 3 × 3 matrix.
fn inverse(m: &M3) -> M3 {
    let [[a, b, c], [_, d, e], [_, _, f]] = *m;
    let (x, y, z) = (d * f - e * e, c * e - b * f, b * e - c * d);
    let r = 1.0 / (a * x + b * y + c * z);
    let (p, q, s) = (a * f - c * c, b * c - a * e, a * d - b * b);
    [
        [x * r, y * r, z * r],
        [y * r, p * r, q * r],
        [z * r, q * r, s * r],
    ]
}
const HELD: M3 = [[HOLD, 0.0, 0.0], [0.0, HOLD, 0.0], [0.0, 0.0, HOLD]];

impl Element {
    /// Its pull on its first end towards its second, and with it the
    /// stiffness between them.
    fn pull(&self, from: V3, to: V3) -> (V3, M3) {
        let along = sub(to, from);
        let l = norm(along);
        let stretch = l / self.length - 1.0;
        if stretch <= -0.5 * TAUT {
            return ([0.0; 3], [[0.0; 3]; 3]);
        }
        let n = along.map(|x| x / l);
        let (tension, axial) = if stretch < 0.5 * TAUT {
            let share = stretch / TAUT + 0.5;
            (
                0.5 * self.stiffness * TAUT * share * share,
                self.stiffness * share,
            )
        } else {
            (self.stiffness * stretch, self.stiffness)
        };
        let (axial, across) = (axial / self.length, tension / l);
        let k = [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| (axial - across) * n[i] * n[j] + if i == j { across } else { 0.0 })
        });
        (n.map(|x| x * tension), k)
    }
}

impl Float {
    /// Its lift (N) on a joint at height `z` with the water at `surface`, and
    /// how much more it lifts per metre deeper.
    fn lift(&self, z: f64, surface: f64) -> (f64, f64) {
        let share = (self.level + surface - z) / self.height;
        if share <= 0.0 {
            (0.0, 0.0)
        } else if share < 1.0 {
            (self.lift * share, self.lift / self.height)
        } else {
            (self.lift, 0.0)
        }
    }
}

impl Chain {
    fn n_inner(&self) -> usize {
        self.elements.len() - 1
    }

    /// The bed's push on a point `p` of the line between `ends` (horizontal
    /// chord), and its stiffness; `None` over the bed.
    fn bed(&self, p: V3, ends: [V3; 2]) -> Option<(V3, M3)> {
        let steps = self.bed.len().checked_sub(1)?;
        let chord = [ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]];
        let length2 = chord[0] * chord[0] + chord[1] * chord[1];
        let (height, slope) = if steps == 0 || length2 == 0.0 {
            (self.bed[0], [0.0; 2])
        } else {
            let share = ((p[0] - ends[0][0]) * chord[0] + (p[1] - ends[0][1]) * chord[1]) / length2;
            let at = (share * steps as f64).clamp(0.0, steps as f64);
            let i = (at as usize).min(steps - 1);
            let rise = self.bed[i + 1] - self.bed[i];
            let per_metre = rise * steps as f64 / length2;
            (
                self.bed[i] + (at - i as f64) * rise,
                chord.map(|c| c * per_metre),
            )
        };
        let depth = height - p[2];
        if depth <= 0.0 {
            return None;
        }
        let g = [-slope[0], -slope[1], 1.0];
        let push = g.map(|x| BED_STIFFNESS * depth * x);
        let k = [0, 1, 2].map(|i| [0, 1, 2].map(|j| BED_STIFFNESS * g[i] * g[j]));
        Some((push, k))
    }
}

impl CableNet {
    /// A network of `lines` between `joints`, each rope and chain cut into
    /// elements of at most `element` m; a weightless rope is straight, and one
    /// element does.
    ///
    /// # Panics
    ///
    /// For a line without cables, or a cable without length or stiffness.
    pub fn new(joints: Vec<Joint>, lines: &[CableLine], element: f64) -> Self {
        let mut n_inner = 0;
        let lines = lines
            .iter()
            .map(|line| {
                let mut elements = Vec::new();
                for c in &line.cables {
                    assert!(c.length > 0.0 && c.stiffness > 0.0, "a cable of {c:?}");
                    let n = if c.weight == 0.0 {
                        1
                    } else {
                        (c.length / element).ceil().max(1.0) as usize
                    };
                    let length = c.length / n as f64;
                    let one = Element {
                        length,
                        stiffness: c.stiffness,
                        weight: c.weight * length,
                    };
                    elements.extend(std::iter::repeat_n(one, n));
                }
                assert!(!elements.is_empty(), "a line of nothing");
                let first = n_inner;
                n_inner += elements.len() - 1;
                Chain {
                    ends: line.ends,
                    elements,
                    bed: line.bed.clone(),
                    first,
                }
            })
            .collect();
        Self {
            joints,
            lines,
            n_inner,
        }
    }

    /// The shape a search starts from: the joints at their start, each line
    /// straight between its ends.
    pub fn start(&self) -> NetShape {
        let joints: Vec<V3> = self.joints.iter().map(|j| j.start).collect();
        let mut inner = Vec::with_capacity(self.n_inner);
        for line in &self.lines {
            let [a, b] = line.ends.map(|e| place(e, &joints));
            let whole: f64 = line.elements.iter().map(|e| e.length).sum();
            let mut along = 0.0;
            for e in &line.elements[..line.n_inner()] {
                along += e.length / whole;
                inner.push([0, 1, 2].map(|d| a[d] + along * (b[d] - a[d])));
            }
        }
        NetShape { joints, inner }
    }

    /// Bring `shape` to the equilibrium under the `loads` on the joints (N;
    /// `z` up), the water's surface at height `surface`. The number of Newton
    /// steps it took.
    pub fn balance(
        &self,
        loads: &[V3],
        surface: f64,
        shape: &mut NetShape,
    ) -> Result<usize, Unbalanced> {
        let mut work = Work::default();
        let mut force = self.unbalanced(shape, loads, surface);
        for step in 0..MAX_STEPS {
            if force.largest() <= BALANCED {
                return Ok(step);
            }
            let direction = self.newton(shape, &force, surface, &mut work);
            // −dE/dα along the direction falls as α grows, from `begin`: to
            // where it is at most half of that, either way. Its zero is past
            // the whole step where the net is softer than `HOLD`
            let begin = force.dot(&direction);
            let (mut low, mut high) = ((0.0, begin), None::<(f64, f64)>);
            let mut alpha = 1.0;
            loop {
                let trial = shape.moved(&direction, alpha);
                force = self.unbalanced(&trial, loads, surface);
                let there = (alpha, force.dot(&direction));
                let along = 0.5 * begin;
                if there.1 > along {
                    low = there;
                } else if there.1 < -along {
                    high = Some(there);
                }
                let secant = |to: (f64, f64)| low.0 + (to.0 - low.0) * low.1 / (low.1 - to.1);
                let next = match high {
                    // Kept off the ends
                    Some(high) => {
                        let width = high.0 - low.0;
                        secant(high).clamp(low.0 + 0.2 * width, high.0 - 0.2 * width)
                    }
                    None => (alpha * begin / (begin - there.1)).clamp(2.0 * alpha, 10.0 * alpha),
                };
                let found = there.1.abs() <= along;
                if found || (next - alpha).abs() < 1e-9 || next > FARTHEST {
                    *shape = trial;
                    break;
                }
                alpha = next;
            }
        }
        Err(Unbalanced {
            steps: MAX_STEPS,
            unbalanced: force.largest(),
        })
    }

    /// How many lines it has.
    pub fn n_lines(&self) -> usize {
        self.lines.len()
    }

    /// The pull of line `i` on what holds it at its first and last end (N),
    /// with the weight there.
    pub fn pulls(&self, i: usize, shape: &NetShape) -> [V3; 2] {
        let line = &self.lines[i];
        let [a, b] = line.ends.map(|e| place(e, &shape.joints));
        let inner = &shape.inner[line.first..line.first + line.n_inner()];
        let first = line.elements[0];
        let last = line.elements[line.elements.len() - 1];
        let mut from_first = first.pull(a, inner.first().copied().unwrap_or(b)).0;
        let mut from_last = last.pull(b, inner.last().copied().unwrap_or(a)).0;
        from_first[2] -= 0.5 * first.weight;
        from_last[2] -= 0.5 * last.weight;
        [from_first, from_last]
    }

    /// The tension of line `i` at its first and last end (N).
    pub fn tension(&self, i: usize, shape: &NetShape) -> [f64; 2] {
        self.pulls(i, shape).map(norm)
    }

    /// The force out of balance at every point.
    fn unbalanced(&self, shape: &NetShape, loads: &[V3], surface: f64) -> NetShape {
        let mut force = NetShape {
            joints: loads.to_vec(),
            inner: vec![[0.0; 3]; self.n_inner],
        };
        for ((f, x), joint) in force.joints.iter_mut().zip(&shape.joints).zip(&self.joints) {
            if let Some(float) = joint.float {
                f[2] += float.lift(x[2], surface).0;
            }
        }
        for line in &self.lines {
            let ends = line.ends.map(|e| place(e, &shape.joints));
            let mut at = [ends[0]; 2];
            // The point before the element: an inner one, or none for the end
            for (i, e) in line.elements.iter().enumerate() {
                let inner = (i < line.n_inner()).then(|| line.first + i);
                at[1] = inner.map_or(ends[1], |p| shape.inner[p]);
                let mut pull = e.pull(at[0], at[1]).0;
                pull[2] -= 0.5 * e.weight;
                match i.checked_sub(1) {
                    Some(before) => {
                        let f = &mut force.inner[line.first + before];
                        *f = add(*f, pull);
                    }
                    None => on_joint(line.ends[0], pull, &mut force.joints),
                }
                pull[2] += e.weight;
                let on_next = pull.map(|x| -x);
                match inner {
                    Some(p) => {
                        let mut on_next = on_next;
                        if let Some((push, _)) = line.bed(at[1], ends) {
                            on_next = add(on_next, push);
                        }
                        force.inner[p] = add(force.inner[p], on_next);
                    }
                    None => on_joint(line.ends[1], on_next, &mut force.joints),
                }
                at[0] = at[1];
            }
        }
        force
    }

    /// The Newton step from `shape` with `force` out of balance.
    fn newton(&self, shape: &NetShape, force: &NetShape, surface: f64, w: &mut Work) -> NetShape {
        let n = self.joints.len();
        let mut k = Mat::<f64>::zeros(3 * n, 3 * n);
        let mut r = Mat::<f64>::zeros(3 * n, 1);
        for (i, (joint, f)) in self.joints.iter().zip(&force.joints).enumerate() {
            for d in 0..3 {
                r[(3 * i + d, 0)] = f[d];
                k[(3 * i + d, 3 * i + d)] = HOLD;
            }
            if let Some(float) = joint.float {
                k[(3 * i + 2, 3 * i + 2)] += float.lift(shape.joints[i][2], surface).1;
            }
        }
        for work in [&mut w.inverse, &mut w.to_first, &mut w.next] {
            work.resize(self.n_inner, [[0.0; 3]; 3]);
        }
        w.rhs.clear();
        w.rhs.extend_from_slice(&force.inner);
        let index = |end: LineEnd| match end {
            LineEnd::Fixed(_) => None,
            LineEnd::Joint { joint, .. } => Some(3 * joint),
        };
        for line in &self.lines {
            let ends = line.ends.map(|e| place(e, &shape.joints));
            let [first, last] = line.ends.map(index);
            let point = |i: usize| {
                if i < line.n_inner() {
                    shape.inner[line.first + i]
                } else {
                    ends[1]
                }
            };
            // What the elimination has made of the first end's own block and
            // right-hand side, of its coupling to the point in hand and of
            // that point's block
            let mut stiffness = line.elements[0].pull(ends[0], point(0)).1;
            let mut own = stiffness;
            let mut own_rhs = [0.0; 3];
            let mut coupling = stiffness.map(|row| row.map(|x| -x));
            let mut block = stiffness;
            let mut carried = [0.0; 3];
            for i in 0..line.n_inner() {
                let p = line.first + i;
                stiffness = line.elements[i + 1].pull(point(i), point(i + 1)).1;
                block = plus(&plus(&block, &stiffness, 1.0), &HELD, 1.0);
                if let Some((_, bed)) = line.bed(point(i), ends) {
                    block = plus(&block, &bed, 1.0);
                }
                let rhs = add(w.rhs[p], carried);
                let inv = inverse(&block);
                let through = matmul(&coupling, &inv);
                own = plus(&own, &matmul(&through, &transposed(&coupling)), -1.0);
                own_rhs = sub(own_rhs, matvec(&through, rhs));
                (w.inverse[p], w.to_first[p], w.next[p], w.rhs[p]) =
                    (inv, coupling, stiffness, rhs);
                // On to the next point, coupled by −stiffness
                let onward = matmul(&stiffness, &inv);
                carried = matvec(&onward, rhs);
                block = plus(&stiffness, &matmul(&onward, &stiffness), -1.0);
                coupling = matmul(&through, &stiffness);
            }
            let mut put = |row: usize, column: usize, m: &M3| {
                for i in 0..3 {
                    for j in 0..3 {
                        k[(row + i, column + j)] += m[i][j];
                    }
                }
            };
            if let Some(a) = first {
                put(a, a, &own);
            }
            if let Some(b) = last {
                put(b, b, &block);
            }
            if let (Some(a), Some(b)) = (first, last) {
                put(a, b, &coupling);
                put(b, a, &transposed(&coupling));
            }
            for (end, rhs) in [(first, own_rhs), (last, carried)] {
                if let Some(at) = end {
                    for d in 0..3 {
                        r[(at + d, 0)] += rhs[d];
                    }
                }
            }
        }
        let solved = if n == 0 {
            r
        } else {
            k.llt(Side::Lower)
                .expect("a stiffness held at every point is positive definite")
                .solve(&r)
        };
        let joints: Vec<V3> = (0..n)
            .map(|i| [0, 1, 2].map(|d| solved[(3 * i + d, 0)]))
            .collect();
        let mut inner = vec![[0.0; 3]; self.n_inner];
        for line in &self.lines {
            let [first, mut next] = line.ends.map(|e| match e {
                LineEnd::Fixed(_) => [0.0; 3],
                LineEnd::Joint { joint, .. } => joints[joint],
            });
            for i in (0..line.n_inner()).rev() {
                let p = line.first + i;
                let from_first = matvec(&transposed(&w.to_first[p]), first);
                let rhs = add(sub(w.rhs[p], from_first), matvec(&w.next[p], next));
                next = matvec(&w.inverse[p], rhs);
                inner[p] = next;
            }
        }
        NetShape { joints, inner }
    }
}

/// Where an end of a line is.
fn place(end: LineEnd, joints: &[V3]) -> V3 {
    match end {
        LineEnd::Fixed(at) => at,
        LineEnd::Joint { joint, arm } => add(joints[joint], arm),
    }
}

fn on_joint(end: LineEnd, force: V3, joints: &mut [V3]) {
    if let LineEnd::Joint { joint, .. } = end {
        joints[joint] = add(joints[joint], force);
    }
}

impl NetShape {
    fn points(&self) -> impl Iterator<Item = &V3> {
        self.joints.iter().chain(&self.inner)
    }

    /// It moved by `scale` times `by`.
    fn moved(&self, by: &Self, scale: f64) -> Self {
        let go = |x: &[V3], d: &[V3]| {
            let points = x.iter().zip(d);
            points.map(|(&x, d)| add(x, d.map(|d| scale * d))).collect()
        };
        Self {
            joints: go(&self.joints, &by.joints),
            inner: go(&self.inner, &by.inner),
        }
    }

    fn dot(&self, other: &Self) -> f64 {
        self.points()
            .zip(other.points())
            .map(|(&a, &b)| dot(a, b))
            .sum()
    }

    fn largest(&self) -> f64 {
        self.points().map(|&f| norm(f)).fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chain hung from an anchor, pulled at its top by `h` across and `v`
    /// up: Irvine's elastic catenary from the bottom end.
    fn irvine(h: f64, v: f64, w: f64, length: f64, ea: f64) -> [f64; 2] {
        let below = v - w * length;
        let (top, bottom) = (v / h, below / h);
        let across = h / w * (top.asinh() - bottom.asinh()) + h * length / ea;
        let up = h / w * ((1.0 + top * top).sqrt() - (1.0 + bottom * bottom).sqrt())
            + length / ea * (below + 0.5 * w * length);
        [across, up]
    }

    fn one_line(cables: Vec<Cable>, start: V3, bed: Vec<f64>, element: f64) -> CableNet {
        let line = CableLine {
            ends: [
                LineEnd::Fixed([0.0; 3]),
                LineEnd::Joint {
                    joint: 0,
                    arm: [0.0; 3],
                },
            ],
            cables,
            bed,
        };
        CableNet::new(vec![Joint { start, float: None }], &[line], element)
    }

    /// The top of a hanging chain converges to the elastic catenary's at
    /// second order, in any vertical plane, and carries the load to the
    /// newton.
    #[test]
    fn a_chain_hangs_in_irvines_catenary() {
        let (w, length, ea) = (150.0, 200.0, 7e7);
        let (h, v) = (20e3, 35e3);
        let [across, up] = irvine(h, v, w, length, ea);
        let error = |element: f64| {
            let chain = Cable {
                length,
                stiffness: ea,
                weight: w,
            };
            let net = one_line(vec![chain], [100.0, 140.0, 50.0], Vec::new(), element);
            let mut shape = net.start();
            net.balance(&[[0.6 * h, 0.8 * h, v]], 0.0, &mut shape)
                .unwrap();
            let [bottom, top] = net.tension(0, &shape);
            assert!((top - h.hypot(v)).abs() < 0.1, "{top}");
            assert!((bottom - h.hypot(v - w * length)).abs() < 1.0, "{bottom}");
            let [x, y, z] = shape.joints()[0];
            assert!((x / y - 0.75).abs() < 1e-5, "out of its plane: {x} {y}");
            (x.hypot(y) - across).hypot(z - up)
        };
        let (coarse, fine) = (error(20.0), error(10.0));
        assert!(
            coarse < 0.1 && (3.5..4.5).contains(&(coarse / fine)),
            "{coarse} {fine}"
        );
    }

    /// A chain partly on a level bed: what hangs is a catenary from its
    /// touchdown, `s = V/w` of it, the rest lies straight and carries `H`.
    #[test]
    fn a_chain_rests_on_the_bed_up_to_its_touchdown() {
        let (w, length, ea) = (150.0, 200.0, 7e7);
        let (h, hanging) = (20e3, 90.0);
        let v = w * hanging;
        let [across, up] = irvine(h, v, w, hanging, ea);
        let lying = (length - hanging) * (1.0 + h / ea);
        let chain = Cable {
            length,
            stiffness: ea,
            weight: w,
        };
        let net = one_line(vec![chain], [190.0, 0.0, 30.0], vec![0.0], 2.0);
        let mut shape = net.start();
        net.balance(&[[h, 0.0, v]], 0.0, &mut shape).unwrap();
        let [x, _, z] = shape.joints()[0];
        assert!((x - across - lying).abs() < 0.02, "{x} {}", across + lying);
        // The bed's give, 3 mm, and the elements
        assert!((z - up).abs() < 0.05, "{z} {up}");
        assert!((net.tension(0, &shape)[0] - h).abs() < 1.0);
    }

    /// The equilibrium does not depend on where the search starts.
    #[test]
    fn any_start_finds_the_same_equilibrium() {
        let cables = vec![
            Cable {
                length: 30.0,
                stiffness: 7.7e7,
                weight: 150.0,
            },
            Cable {
                length: 120.0,
                stiffness: 3e6,
                weight: -2.0,
            },
        ];
        let load = [[30e3, -4e3, 9e3]];
        let found: Vec<V3> = [[100.0, 0.0, 40.0], [-60.0, 90.0, 5.0], [1.0, 1.0, 300.0]]
            .into_iter()
            .map(|start| {
                let net = one_line(cables.clone(), start, Vec::new(), 10.0);
                let mut shape = net.start();
                net.balance(&load, 0.0, &mut shape).unwrap();
                shape.joints()[0]
            })
            .collect();
        for at in &found[1..] {
            assert!(norm(sub(*at, found[0])) < 1e-3, "{found:?}");
        }
    }

    /// An element's stiffness is its pull's slope through the range where it
    /// takes it up, without a jump, and past that its pull is `EA` times its
    /// stretch.
    #[test]
    fn an_element_takes_its_stiffness_up() {
        let element = Element {
            length: 5.0,
            stiffness: 1e7,
            weight: 0.0,
        };
        let pull = |stretch: f64| {
            let (pull, k) = element.pull([0.0; 3], [5.0 * (1.0 + stretch), 0.0, 0.0]);
            (pull[0], k[0][0])
        };
        assert_eq!(pull(-0.51 * TAUT), (0.0, 0.0));
        assert!((pull(1e-3).0 - 1e4).abs() < 1e-6);
        let step = 1e-3 * TAUT;
        for i in -600..600 {
            let at = i as f64 * step;
            let ((low, k), (high, k_next)) = (pull(at), pull(at + step));
            let slope = (high - low) / (5.0 * step);
            assert!((slope - 0.5 * (k + k_next)).abs() < 2.0, "{i} {slope} {k}");
            assert!((k_next - k).abs() < 2.1e3, "{i} {k} {k_next}");
        }
    }

    /// The joint turns by 90° against a stiffness of 0.01 N/m, far under
    /// [`HOLD`]: the steps go on past the whole one.
    #[test]
    fn a_slight_pull_swings_a_long_rope_round() {
        let rope = Cable {
            length: 100.0,
            stiffness: 1e6,
            weight: 0.0,
        };
        let line = CableLine {
            ends: [
                LineEnd::Fixed([0.0; 3]),
                LineEnd::Joint {
                    joint: 0,
                    arm: [0.0; 3],
                },
            ],
            cables: vec![rope],
            bed: Vec::new(),
        };
        let joint = Joint {
            start: [0.0, 100.0, 0.0],
            float: None,
        };
        let net = CableNet::new(vec![joint], &[line], 10.0);
        let mut shape = net.start();
        net.balance(&[[1.0, 0.0, 0.0]], 0.0, &mut shape).unwrap();
        let [x, y, _] = shape.joints()[0];
        assert!((x - 100.0).abs() < 0.02 && y.abs() < 1.5, "{x} {y}");
    }

    /// Nothing holds this joint: said, not looped on.
    #[test]
    fn a_load_no_line_takes_is_an_error() {
        let rope = Cable {
            length: 10.0,
            stiffness: 1e6,
            weight: 0.0,
        };
        let mut net = one_line(vec![rope], [5.0, 0.0, 0.0], Vec::new(), 10.0);
        net.joints.push(Joint {
            start: [0.0; 3],
            float: None,
        });
        let mut shape = net.start();
        let loads = [[0.0; 3], [100.0, 0.0, 0.0]];
        let e = net.balance(&loads, 0.0, &mut shape).unwrap_err();
        assert!((e.unbalanced - 100.0).abs() < 1e-6, "{e}");
    }

    /// Per load on the collar (N): its place, each anchor line's tension at
    /// its bottom and top, and the largest of each frame rope and bridle.
    #[allow(clippy::type_complexity)]
    const MOORPY: [([f64; 2], [f64; 2], [[f64; 2]; 8], [f64; 4], [f64; 8]); 3] = [
        (
            [0.0, 0.0],
            [0.0, 0.0],
            [[9862.6, 10357.5]; 8],
            [9213.7; 4],
            [484.7; 8],
        ),
        (
            [40e3, 0.0],
            [2.2622, 0.0],
            [
                [22407.7, 23278.9],
                [14669.9, 15342.3],
                [2500.2, 2681.8],
                [10249.4, 10763.0],
                [2500.2, 2681.8],
                [10249.4, 10763.0],
                [22407.7, 23278.9],
                [14669.9, 15342.3],
            ],
            [2352.9, 10132.5, 2352.9, 436.5],
            [3775.2, 21571.8, 74.6, 89.9, 89.9, 74.6, 21571.8, 3775.2],
        ),
        (
            [90e3, 60e3],
            [5.5111, 4.1683],
            [
                [66932.0, 68008.9],
                [61670.7, 62738.6],
                [6454.7, 6812.0],
                [17744.8, 18520.4],
                [1337.5, 1467.5],
                [5053.1, 5352.4],
                [30715.6, 31685.2],
                [14609.5, 15278.0],
            ],
            [228.4, 4998.8, 1213.6, 210.6],
            [41599.1, 53220.0, 55.4, 14403.4, 40.0, 39.6, 33285.6, 61.9],
        ),
    ];

    /// One cage in its frame on eight anchor lines of chain and rope, under
    /// a pull along the frame and one across it: every line's tension is
    /// MoorPy's (`scripts/moorpy_farm.py`, closed-form catenaries), which
    /// shares nothing with this but the numbers.
    #[test]
    fn one_cage_hangs_as_in_moorpy() {
        let (cell, radius, bed, reach) = (100.0, 25.5, -60.0, 190.0);
        let of = |length, weight, stiffness| Cable {
            length,
            stiffness,
            weight,
        };
        let corners: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let mut joints: Vec<Joint> = corners
            .iter()
            .map(|c| Joint {
                start: [c[0] * cell / 2.0, c[1] * cell / 2.0, -8.5],
                float: Some(Float {
                    level: -8.0,
                    lift: 15e3,
                    height: 1.5,
                }),
            })
            .collect();
        joints.push(Joint {
            start: [0.0; 3],
            float: Some(Float {
                level: 0.0,
                lift: 1.2e6,
                height: 1.0,
            }),
        });
        let plate = |joint| LineEnd::Joint {
            joint,
            arm: [0.0; 3],
        };
        let mut lines = Vec::new();
        for (i, c) in corners.iter().enumerate() {
            for way in [[c[0], 0.0], [0.0, c[1]]] {
                let [x, y] = [0, 1].map(|d| c[d] * cell / 2.0 + reach * way[d]);
                lines.push(CableLine {
                    ends: [LineEnd::Fixed([x, y, bed]), plate(i)],
                    cables: vec![of(30.0, 150.0, 7.7e7), of(167.0, 2.0, 3e6)],
                    bed: vec![bed],
                });
            }
        }
        for i in 0..4 {
            lines.push(CableLine {
                ends: [plate(i), plate((i + 1) % 4)],
                cables: vec![of(99.6, 2.0, 4e6)],
                bed: Vec::new(),
            });
        }
        for (i, c) in corners.iter().enumerate() {
            for off in [-0.125, 0.125] {
                let angle = c[1].atan2(c[0]) + off * std::f64::consts::PI;
                let arm = [radius * angle.cos(), radius * angle.sin(), 0.0];
                let [x, y] = [0, 1].map(|d| c[d] * cell / 2.0 - arm[d]);
                lines.push(CableLine {
                    ends: [plate(i), LineEnd::Joint { joint: 4, arm }],
                    cables: vec![of(x.hypot(y).hypot(8.0), 1.0, 2e6)],
                    bed: Vec::new(),
                });
            }
        }
        let net = CableNet::new(joints, &lines, 1.0);
        let mut shape = net.start();
        for (load, collar, anchor, frame, bridles) in MOORPY {
            let mut loads = [[0.0; 3]; 5];
            loads[4] = [load[0], load[1], 0.0];
            net.balance(&loads, 0.0, &mut shape).unwrap();
            let at = shape.joints()[4];
            println!("{load:?}: {at:?}");
            let close = |a: f64, b: f64| (a - b).abs() < 8.0 + 2e-4 * b;
            assert!((at[0] - collar[0]).hypot(at[1] - collar[1]) < 1e-3);
            for (i, m) in anchor.iter().enumerate() {
                let t = net.tension(i, &shape);
                println!("  anchor {i}: {t:.1?} {m:?}");
                assert!(
                    close(t[0], m[0]) && close(t[1], m[1]),
                    "anchor {i}: {t:?} {m:?}"
                );
            }
            for (i, &m) in frame.iter().chain(&bridles).enumerate() {
                let [a, b] = net.tension(anchor.len() + i, &shape);
                assert!(close(a.max(b), m), "rope {i}: {a} {b} {m}");
            }
        }
    }
}
