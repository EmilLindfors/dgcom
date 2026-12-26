//! A fish farm on its moorings: the tension of every line and how far the
//! frame gives in a current (TODO F.1).
//!
//! A Norwegian farm lies in a frame, a grid of ropes some 8 m down with a
//! coupling plate in each knot under a buoy. Each cage floats in a cell,
//! its collar on bridles to the cell's four plates, and anchor lines run
//! from the outer plates to anchors or bolts. [`FarmMoorings`] builds that
//! network ([`CableNet`]) from
//!
//! - the frame's cells and the cages ([`crate::io::FarmSite`]);
//! - the certificate's anchor lines, each from its top at a plate to its
//!   bottom at its depth ([`crate::io::Mooring`]);
//! - what the lines are made of ([`MooringBuild`]), which no certificate has
//!   in public.
//!
//! The length of each anchor line follows from its pretension: the one that
//! gives it that tension at its top between the certificate's two points.
//! Then [`FarmMoorings::hold`] gives the equilibrium under the water's force
//! on each cage's net, frame by frame of a run.
//!
//! # What it is not
//!
//! - **Static.** Each frame is the equilibrium in that frame's current, which
//!   is right for a tide (minutes to hours against the farm's own period of
//!   some tens of seconds). Waves, which set a line's largest load at an
//!   exposed site, are not in it.
//! - **One way.** The farm moves by metres, less than the model's elements,
//!   so the current does not feel it.
//! - The collars are rigid rings that move without turning, the drag on the
//!   ropes themselves (1 to 2 % of the nets') and on the feed raft, which has
//!   lines of its own, is left out, and the bed takes no friction, so the
//!   anchors get all of a line's pull.
//!
//! The tensions answer to the current, the certificate's geometry and the
//! pretension; with typical figures for the rest they show which lines carry
//! the farm in which current. They are no mooring analysis under NS 9415,
//! which needs the site's own components, its design currents and its waves.

use faer::linalg::solvers::Solve;
use faer::{Mat, Side};

use super::cable_net::{Cable, CableLine, CableNet, Float, Joint, LineEnd, NetShape, Unbalanced};
use crate::io::FrameCells;

/// A collar's rise per force (N/m): two tubes of 0.5 m along a ring of 160 m,
/// half in the water. It stands in for the ring's heave alone, which hardly
/// matters to the lines' tension.
const COLLAR_HEAVE: f64 = 1.2e6;
/// A buoy's height (m), over which it takes up its lift.
const BUOY_HEIGHT: f64 = 1.5;
/// The longest straight element of an anchor line (m).
const ELEMENT: f64 = 5.0;
/// The bed is sampled this often along an anchor line (m).
const BED_STEP: f64 = 10.0;

/// A rope or chain's strength, stiffness and weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rope {
    /// Its breaking load (N)
    pub breaking: f64,
    /// Its stiffness `EA` (N)
    pub stiffness: f64,
    /// Its weight in water (N/m; negative if it floats)
    pub weight: f64,
}

/// What a farm's moorings are made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MooringBuild {
    /// The anchor lines' rope, from the chain to the frame
    pub anchor_rope: Rope,
    /// The chain at their bottom end ...
    pub chain: Rope,
    /// ... and its length (m; 0: none)
    pub chain_length: f64,
    /// The frame's ropes
    pub frame_rope: Rope,
    /// Each bridle
    pub bridle: Rope,
    /// Bridles from each plate of a cell to its cage, the cage's evenly
    /// round its collar
    pub bridles: usize,
    /// Tension at the top of each anchor line in still water (N)
    pub pretension: f64,
    /// Depth of the frame (m): its plates' under their buoys
    pub frame_depth: f64,
    /// Lift of each plate's buoy, drawn under (N)
    pub buoy_lift: f64,
}

/// An anchor line as the certificate has it, in mesh coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct AnchorLine {
    /// Its id
    pub id: String,
    /// Where it leaves the frame
    pub top: [f64; 2],
    /// Its bottom end ...
    pub bottom: [f64; 2],
    /// ... and how deep that is (m)
    pub depth: f64,
}

/// A farm on its moorings (see the [module docs](self)).
#[derive(Clone, Debug)]
pub struct FarmMoorings {
    net: CableNet,
    build: MooringBuild,
    lines: Vec<AnchorLine>,
    /// Length of each anchor line without tension (m)
    lengths: Vec<f64>,
    n_plates: usize,
    n_frame_ropes: usize,
    n_cages: usize,
    rest: NetShape,
}

/// The lines' tensions and the frame's place in one current.
#[derive(Clone, Debug, PartialEq)]
pub struct MooringState {
    /// Tension of each anchor line at its bottom and at its top (N)
    pub anchor: Vec<[f64; 2]>,
    /// The largest tension of a rope of the frame, and of a bridle (N)
    pub frame: f64,
    pub bridle: f64,
    /// How far each cage lies from its place in still water (m)
    pub offset: Vec<[f64; 2]>,
}

/// A farm on its moorings through the frames of a run.
#[derive(Clone, Debug)]
pub struct MooringLoads {
    /// The farm on its lines
    pub moorings: FarmMoorings,
    /// In still water
    pub rest: MooringState,
    /// In each frame's current
    pub states: Vec<MooringState>,
}

/// An anchor line's tension at its top through a run ([`MooringLoads::line`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineLoad {
    /// In still water (N)
    pub rest: f64,
    /// Its mean (N)
    pub mean: f64,
    /// Its largest (N), and the frame it is in
    pub largest: (f64, usize),
    /// The largest share of its breaking load that a part of the line carries
    pub utilization: f64,
}

/// Why a farm's moorings cannot be built or held.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MooringError {
    /// The certificate's anchor lines or the cages do not fit the frame
    #[error("{0}")]
    Layout(String),
    /// The lines find no equilibrium
    #[error("{what}: {source}")]
    Unbalanced { what: String, source: Unbalanced },
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The index of the nearest of `points` to `p`, and its distance.
fn nearest(points: &[[f64; 2]], p: [f64; 2]) -> (usize, f64) {
    let all = points.iter().map(|&q| distance(p, q)).enumerate();
    all.min_by(|a, b| a.1.total_cmp(&b.1)).expect("some points")
}

impl Rope {
    fn cable(&self, length: f64) -> Cable {
        Cable {
            length,
            stiffness: self.stiffness,
            weight: self.weight,
        }
    }
}

impl FarmMoorings {
    /// The farm of `cages` (centre and radius) in the `frame`, on the
    /// certificate's `lines` made as `build`. `bed` is the bed's height at a
    /// point (m, negative under water), where it is known: the lines rest on
    /// it, shifted to their own depth at their bottom end.
    ///
    /// The plates lie where the certificate's lines leave the frame, the
    /// others on the frame's cells.
    pub fn new(
        frame: &FrameCells,
        cages: &[([f64; 2], f64)],
        lines: Vec<AnchorLine>,
        build: MooringBuild,
        bed: impl Fn([f64; 2]) -> Option<f64>,
    ) -> Result<Self, MooringError> {
        let layout = |m: String| Err(MooringError::Layout(m));
        if lines.is_empty() {
            return layout("the site file has no anchor lines on the farm".into());
        }
        let (n_s, n_t) = (frame.n_s, frame.n_t);
        let knot = |i: usize, j: usize| j * (n_s + 1) + i;
        let mut plates: Vec<[f64; 2]> = (0..=n_t)
            .flat_map(|j| (0..=n_s).map(move |i| (i, j)))
            .map(|(i, j)| frame.point(i as f64 / n_s as f64, j as f64 / n_t as f64))
            .collect();
        let cell = distance(plates[0], plates[1]).min(distance(plates[0], plates[knot(0, 1)]));

        // Each line's plate, and the plates where the lines have them
        let mut at_plate = Vec::with_capacity(lines.len());
        let mut tops = vec![([0.0; 2], 0.0); plates.len()];
        for line in &lines {
            let (plate, off) = nearest(&plates, line.top);
            if off > 0.3 * cell {
                return layout(format!(
                    "anchor line {} leaves the frame {off:.0} m from its nearest plate, in cells \
                     of {cell:.0} m: check farm.cage_spacing_m",
                    line.id
                ));
            }
            at_plate.push(plate);
            let (sum, n) = &mut tops[plate];
            *sum = [sum[0] + line.top[0], sum[1] + line.top[1]];
            *n += 1.0;
        }
        for (plate, (sum, n)) in plates.iter_mut().zip(tops) {
            if n > 0.0 {
                *plate = sum.map(|x| x / n);
            }
        }

        // Each cage's cell
        let centres = frame.centres();
        let mut in_cell = Vec::with_capacity(cages.len());
        for &(centre, radius) in cages {
            let (i, off) = nearest(&centres, centre);
            if off + radius > 0.5 * std::f64::consts::SQRT_2 * cell || in_cell.contains(&i) {
                return layout(format!(
                    "a cage of {radius:.1} m lies {off:.0} m from the centre of its nearest cell \
                     of the frame, or shares it: check farm.cage_spacing_m"
                ));
            }
            in_cell.push(i);
        }

        let z = -build.frame_depth;
        let buoy = Float {
            level: z,
            lift: build.buoy_lift,
            height: BUOY_HEIGHT,
        };
        let collar = Float {
            level: 0.0,
            lift: 0.5 * COLLAR_HEAVE,
            height: 0.5,
        };
        let joint = |[x, y]: [f64; 2], z: f64, float: Float| Joint {
            start: [x, y, z],
            float: Some(float),
        };
        let joints: Vec<Joint> = plates
            .iter()
            .map(|&p| joint(p, z, buoy))
            .chain(cages.iter().map(|&(c, _)| joint(c, 0.0, collar)))
            .collect();

        let mut net_lines = Vec::new();
        let mut lengths = Vec::with_capacity(lines.len());
        for (line, &plate) in lines.iter().zip(&at_plate) {
            let [x, y] = plates[plate];
            let made = made_to_pretension(line, [x, y, z], &build, &bed)?;
            lengths.push(made.cables.iter().map(|c| c.length).sum());
            net_lines.push(CableLine {
                ends: [
                    made.ends[0],
                    LineEnd::Joint {
                        joint: plate,
                        arm: [0.0; 3],
                    },
                ],
                ..made
            });
        }
        // The frame's ropes, cut to carry the pretension from side to side
        let along = (0..=n_t).flat_map(|j| (0..n_s).map(move |i| [knot(i, j), knot(i + 1, j)]));
        let across = (0..n_t).flat_map(|j| (0..=n_s).map(move |i| [knot(i, j), knot(i, j + 1)]));
        let ropes: Vec<[usize; 2]> = along.chain(across).collect();
        let mut pull = vec![[0.0; 2]; plates.len()];
        for (line, &plate) in lines.iter().zip(&at_plate) {
            let (to, from) = (line.bottom, plates[plate]);
            let share = build.pretension / distance(to, from).hypot(line.depth + z);
            for d in 0..2 {
                pull[plate][d] += share * (to[d] - from[d]);
            }
        }
        for (ends, tension) in ropes.iter().zip(balancing(&plates, &ropes, &pull)) {
            let length = distance(plates[ends[0]], plates[ends[1]])
                / (1.0 + tension / build.frame_rope.stiffness);
            net_lines.push(CableLine {
                ends: ends.map(|joint| LineEnd::Joint {
                    joint,
                    arm: [0.0; 3],
                }),
                cables: vec![build.frame_rope.cable(length)],
                bed: Vec::new(),
            });
        }
        let n_frame_ropes = net_lines.len() - lines.len();
        for (c, (&(centre, radius), &i)) in cages.iter().zip(&in_cell).enumerate() {
            let (i, j) = (i % n_s, i / n_s);
            for plate in [
                knot(i, j),
                knot(i + 1, j),
                knot(i + 1, j + 1),
                knot(i, j + 1),
            ] {
                let p = plates[plate];
                let towards = (p[1] - centre[1]).atan2(p[0] - centre[0]);
                let pitch = std::f64::consts::FRAC_PI_2 / build.bridles as f64;
                for b in 0..build.bridles {
                    let angle = towards + (b as f64 - 0.5 * (build.bridles as f64 - 1.0)) * pitch;
                    let arm = [radius * angle.cos(), radius * angle.sin(), 0.0];
                    let on = [centre[0] + arm[0], centre[1] + arm[1]];
                    net_lines.push(CableLine {
                        ends: [
                            LineEnd::Joint {
                                joint: plate,
                                arm: [0.0; 3],
                            },
                            LineEnd::Joint {
                                joint: plates.len() + c,
                                arm,
                            },
                        ],
                        cables: vec![build.bridle.cable(distance(p, on).hypot(z))],
                        bed: Vec::new(),
                    });
                }
            }
        }

        let net = CableNet::new(joints, &net_lines, ELEMENT);
        let mut rest = net.start();
        net.balance(&vec![[0.0; 3]; plates.len() + cages.len()], 0.0, &mut rest)
            .map_err(|source| MooringError::Unbalanced {
                what: "the farm in still water".into(),
                source,
            })?;
        Ok(Self {
            net,
            build,
            lines,
            lengths,
            n_plates: plates.len(),
            n_frame_ropes,
            n_cages: cages.len(),
            rest,
        })
    }

    /// The anchor lines.
    pub fn lines(&self) -> &[AnchorLine] {
        &self.lines
    }

    /// The length of each without tension, chain and rope (m).
    pub fn lengths(&self) -> &[f64] {
        &self.lengths
    }

    /// What they are made of.
    pub fn build(&self) -> &MooringBuild {
        &self.build
    }

    /// The farm in still water: the start of the first [`Self::hold`].
    pub fn rest(&self) -> &NetShape {
        &self.rest
    }

    /// The equilibrium with the water's `force` on each cage's net (N) and
    /// its surface at height `surface` (m), from `shape` (the last one, or
    /// [`Self::rest`]), which becomes it.
    pub fn hold(
        &self,
        force: &[[f64; 2]],
        surface: f64,
        shape: &mut NetShape,
    ) -> Result<MooringState, Unbalanced> {
        assert_eq!(force.len(), self.n_cages, "a force on each cage");
        let mut loads = vec![[0.0; 3]; self.n_plates];
        loads.extend(force.iter().map(|&[x, y]| [x, y, 0.0]));
        self.net.balance(&loads, surface, shape)?;
        Ok(self.state(shape))
    }

    /// The tensions in `shape`, and how far it lies from still water.
    pub fn state(&self, shape: &NetShape) -> MooringState {
        let n = self.lines.len();
        let bridles = n + self.n_frame_ropes;
        let largest = |lines: std::ops::Range<usize>| {
            let all = lines.flat_map(|i| self.net.tension(i, shape));
            all.fold(0.0, f64::max)
        };
        let cages = |s: &NetShape| s.joints()[self.n_plates..].to_vec();
        MooringState {
            anchor: (0..n).map(|i| self.net.tension(i, shape)).collect(),
            frame: largest(n..bridles),
            bridle: largest(bridles..self.net.n_lines()),
            offset: cages(shape)
                .iter()
                .zip(cages(&self.rest))
                .map(|(a, b)| [a[0] - b[0], a[1] - b[1]])
                .collect(),
        }
    }

    /// The largest share of its breaking load a part of an anchor line
    /// carries with `[bottom, top]` tension.
    pub fn utilization(&self, [bottom, top]: [f64; 2]) -> f64 {
        let rope = if self.build.chain_length > 0.0 {
            top
        } else {
            top.max(bottom)
        };
        let of_rope = rope / self.build.anchor_rope.breaking;
        if self.build.chain_length > 0.0 {
            of_rope.max(bottom / self.build.chain.breaking)
        } else {
            of_rope
        }
    }
}

/// The tensions of the `ropes` between the `plates` that come nearest to
/// holding them against a `pull` on each (least squares; 0 for a rope that
/// would have to push).
fn balancing(plates: &[[f64; 2]], ropes: &[[usize; 2]], pull: &[[f64; 2]]) -> Vec<f64> {
    // Each rope pulls its ends towards each other: the normal equations
    let way = |[a, b]: [usize; 2]| {
        let l = distance(plates[a], plates[b]);
        [0, 1].map(|d| (plates[b][d] - plates[a][d]) / l)
    };
    let mut normal = Mat::<f64>::zeros(ropes.len(), ropes.len());
    let mut rhs = Mat::<f64>::zeros(ropes.len(), 1);
    for (i, &r) in ropes.iter().enumerate() {
        let u = way(r);
        for d in 0..2 {
            rhs[(i, 0)] += u[d] * (pull[r[1]][d] - pull[r[0]][d]);
        }
        for (j, &s) in ropes.iter().enumerate() {
            let v = way(s);
            let shared = f64::from(r[0] == s[0]) + f64::from(r[1] == s[1])
                - f64::from(r[0] == s[1])
                - f64::from(r[1] == s[0]);
            normal[(i, j)] = shared * (u[0] * v[0] + u[1] * v[1]);
        }
        // Of the solutions the smallest, if there are many
        normal[(i, i)] += 1e-6;
    }
    let solved = normal
        .llt(Side::Lower)
        .expect("normal equations with a positive diagonal added")
        .solve(&rhs);
    (0..ropes.len()).map(|i| solved[(i, 0)].max(0.0)).collect()
}

impl MooringLoads {
    /// `moorings` held in each of the `frames` of a run: its time (s), the
    /// force on each cage (N) and the water's surface (m).
    pub fn over<'a>(
        moorings: FarmMoorings,
        frames: impl Iterator<Item = (f64, &'a [[f64; 2]], f64)>,
    ) -> Result<Self, MooringError> {
        let mut shape = moorings.rest().clone();
        let states = frames
            .map(|(t, force, surface)| {
                moorings.hold(force, surface, &mut shape).map_err(|source| {
                    MooringError::Unbalanced {
                        what: format!("the farm at {:.2} h", t / 3600.0),
                        source,
                    }
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            rest: moorings.state(moorings.rest()),
            moorings,
            states,
        })
    }

    /// Anchor line `i` over the frames with a weight in `weights` (they sum to
    /// 1, [`super::mean_weights`]).
    pub fn line(&self, i: usize, weights: &[f64]) -> LineLoad {
        let mut load = LineLoad {
            rest: self.rest.anchor[i][1],
            mean: 0.0,
            largest: (0.0, 0),
            utilization: 0.0,
        };
        for (k, (state, &w)) in self.states.iter().zip(weights).enumerate() {
            if w > 0.0 {
                let tension = state.anchor[i];
                load.mean += w * tension[1];
                if tension[1] > load.largest.0 {
                    load.largest = (tension[1], k);
                }
                load.utilization = load.utilization.max(self.moorings.utilization(tension));
            }
        }
        load
    }
}

impl MooringState {
    /// The mean of the cages' offsets, and the largest distance of one (m).
    pub fn farm_offset(&self) -> ([f64; 2], f64) {
        let n = self.offset.len() as f64;
        let mean = [0, 1].map(|d| self.offset.iter().map(|o| o[d]).sum::<f64>() / n);
        let far = self.offset.iter().map(|o| o[0].hypot(o[1]));
        (mean, far.fold(0.0, f64::max))
    }
}

/// `line` from its bottom to the plate at `top`, its rope as long as gives the
/// pretension at the plate.
fn made_to_pretension(
    line: &AnchorLine,
    top: [f64; 3],
    build: &MooringBuild,
    bed: &impl Fn([f64; 2]) -> Option<f64>,
) -> Result<CableLine, MooringError> {
    let bottom = [line.bottom[0], line.bottom[1], -line.depth];
    let span = distance(line.bottom, line.top);
    let direct = span.hypot(top[2] - bottom[2]);
    let rope = direct - build.chain_length;
    if rope <= 0.0 {
        return Err(MooringError::Layout(format!(
            "anchor line {} is {direct:.0} m long, no longer than its chain of {:.1} m: check \
             farm.moorings.chain_m",
            line.id, build.chain_length
        )));
    }
    let made = |length: f64| {
        let mut cables = Vec::new();
        if build.chain_length > 0.0 {
            cables.push(build.chain.cable(build.chain_length));
        }
        cables.push(build.anchor_rope.cable(length));
        CableLine {
            ends: [LineEnd::Fixed(bottom), LineEnd::Fixed(top)],
            cables,
            bed: bed_under(line, top, bed),
        }
    };
    let tension = |length: f64| -> Result<f64, MooringError> {
        let net = CableNet::new(Vec::new(), &[made(length)], ELEMENT);
        let mut shape = net.start();
        net.balance(&[], 0.0, &mut shape)
            .map_err(|source| MooringError::Unbalanced {
                what: format!("anchor line {} in still water", line.id),
                source,
            })?;
        Ok(net.tension(0, &shape)[1])
    };
    // The tension falls as the rope gets longer: bracket it and halve. A slack
    // line's is its own weight's, which a small pretension may be under.
    let stretch = build.pretension / build.anchor_rope.stiffness;
    let (mut short, mut long) = (rope * (1.0 - 2.0 * stretch).max(0.5), rope);
    let mut lengthened = 0.0;
    while tension(long)? > build.pretension {
        if lengthened > 0.1 * direct {
            return Err(MooringError::Layout(format!(
                "anchor line {} hangs heavier than its pretension of {:.0} kN: check \
                 farm.moorings.pretension_kn and the chain",
                line.id,
                build.pretension / 1e3
            )));
        }
        short = long;
        lengthened = if lengthened == 0.0 {
            1e-3 * direct
        } else {
            2.0 * lengthened
        };
        long += lengthened;
    }
    while long - short > 1e-6 * rope {
        let middle = 0.5 * (short + long);
        if tension(middle)? > build.pretension {
            short = middle;
        } else {
            long = middle;
        }
    }
    Ok(made(0.5 * (short + long)))
}

/// The bed under `line` at equal steps from its bottom to its `top`: the
/// model's, shifted to the line's own depth at its bottom (the shift fading
/// to nothing at the frame), and never above the straight line between the
/// two, for the lines were laid clear of the bed. Where the model has none,
/// it is level from a bottom deeper than the frame, and nowhere near the
/// line from a shallower one.
fn bed_under(line: &AnchorLine, top: [f64; 3], bed: &impl Fn([f64; 2]) -> Option<f64>) -> Vec<f64> {
    let steps = (distance(line.bottom, line.top) / BED_STEP).ceil().max(1.0) as usize;
    let at = |s: f64| [0, 1].map(|d| line.bottom[d] + s * (top[d] - line.bottom[d]));
    let shares = || (0..=steps).map(|i| i as f64 / steps as f64);
    let Some(known) = shares().map(|s| bed(at(s))).collect::<Option<Vec<f64>>>() else {
        return if -line.depth < top[2] {
            vec![-line.depth]
        } else {
            Vec::new()
        };
    };
    let shift = -line.depth - known[0];
    let straight = |s: f64| -line.depth + s * (top[2] + line.depth);
    let there = known.iter().zip(shares());
    there
        .map(|(b, s)| (b + (1.0 - s) * shift).min(straight(s)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROPE: Rope = Rope {
        breaking: 500e3,
        stiffness: 3e6,
        weight: 0.0,
    };
    const BUILD: MooringBuild = MooringBuild {
        anchor_rope: ROPE,
        chain: Rope {
            breaking: 700e3,
            stiffness: 7.7e7,
            weight: 153.0,
        },
        chain_length: 27.5,
        frame_rope: Rope {
            stiffness: 4e6,
            ..ROPE
        },
        bridle: Rope {
            stiffness: 2e6,
            ..ROPE
        },
        bridles: 2,
        pretension: 20e3,
        frame_depth: 8.0,
        buoy_lift: 15e3,
    };

    /// A frame of 3 × 2 cells of 100 m about the origin.
    fn frame() -> FrameCells {
        FrameCells {
            corners: [
                [-150.0, -100.0],
                [150.0, -100.0],
                [150.0, 100.0],
                [-150.0, 100.0],
            ],
            n_s: 3,
            n_t: 2,
        }
    }

    fn cages() -> Vec<([f64; 2], f64)> {
        frame().centres().into_iter().map(|c| (c, 25.5)).collect()
    }

    /// One line straight out of each outer plate, 300 m long, two at the
    /// corners.
    fn lines(depth: f64) -> Vec<AnchorLine> {
        let mut lines = Vec::new();
        let mut line = |top: [f64; 2], way: [f64; 2]| {
            lines.push(AnchorLine {
                id: format!("L{}", lines.len() + 1),
                top,
                bottom: [0, 1].map(|d| top[d] + 300.0 * way[d]),
                depth,
            });
        };
        for x in [-150.0, -50.0, 50.0, 150.0] {
            line([x, -100.0], [0.0, -1.0]);
            line([x, 100.0], [0.0, 1.0]);
        }
        for y in [-100.0, 0.0, 100.0] {
            line([-150.0, y], [-1.0, 0.0]);
            line([150.0, y], [1.0, 0.0]);
        }
        lines
    }

    fn farm(build: MooringBuild) -> FarmMoorings {
        FarmMoorings::new(&frame(), &cages(), lines(60.0), build, |_| None).unwrap()
    }

    /// In still water every line has its pretension and the farm lies where
    /// the certificate has it.
    #[test]
    fn still_water_leaves_the_pretension() {
        let farm = farm(BUILD);
        let still = farm.state(farm.rest());
        for (line, t) in farm.lines().iter().zip(&still.anchor) {
            assert!((t[1] / 20e3 - 1.0).abs() < 0.05, "{}: {t:?}", line.id);
        }
        for (at, (c, _)) in farm.rest().joints()[farm.n_plates..].iter().zip(cages()) {
            assert!((at[0] - c[0]).hypot(at[1] - c[1]) < 0.1, "{at:?} {c:?}");
        }
        assert!(still.farm_offset().1 < 1e-9);
    }

    /// The anchors take the whole of the current's pull, whatever its
    /// direction, and the farm gives that way.
    #[test]
    fn the_anchors_carry_the_drag() {
        let farm = farm(BUILD);
        let n = farm.lines().len();
        let mut shape = farm.rest().clone();
        for degrees in [0.0_f64, 40.0, 90.0, 200.0] {
            let d = [degrees.to_radians().cos(), degrees.to_radians().sin()];
            // Not the same on every cage: the first row shades the second
            let force: Vec<[f64; 2]> = (0..6)
                .map(|i| d.map(|d| d * if i < 3 { 40e3 } else { 25e3 }))
                .collect();
            let state = farm.hold(&force, 0.0, &mut shape).unwrap();
            let mut anchors = [0.0; 2];
            for i in 0..n {
                let pull = farm.net.pulls(i, &shape)[0];
                anchors[0] += pull[0];
                anchors[1] += pull[1];
            }
            // What the lines pull on the anchors is what the water pulls on
            // the farm
            for (a, d) in anchors.iter().zip(d) {
                assert!((a - 195e3 * d).abs() < 5.0, "{degrees}: {anchors:?}");
            }
            let ([x, y], far) = state.farm_offset();
            assert!(
                x * d[0] + y * d[1] > 1.0 && far < 15.0,
                "{degrees}: {x} {y} {far}"
            );
            // The lines down-current slacken, those up-current take it
            for (line, t) in farm.lines().iter().zip(&state.anchor) {
                let way = [0, 1].map(|d| (line.bottom[d] - line.top[d]) / 300.0);
                let along = way[0] * d[0] + way[1] * d[1];
                if along < -0.99 {
                    assert!(t[1] > 25e3, "{degrees}: {} {t:?}", line.id);
                } else if along > 0.99 {
                    assert!(t[1] < 15e3, "{degrees}: {} {t:?}", line.id);
                }
            }
        }
        // ... and it comes back
        let state = farm.hold(&[[0.0; 2]; 6], 0.0, &mut shape).unwrap();
        assert!(state.farm_offset().1 < 1e-2, "{:?}", state.offset);
    }

    /// The lines are as long as gives the pretension: a higher one shortens
    /// them, and the farm gives less.
    #[test]
    fn a_tighter_farm_gives_less() {
        let give = |pretension: f64| {
            let farm = farm(MooringBuild {
                pretension,
                ..BUILD
            });
            let mut shape = farm.rest().clone();
            let state = farm.hold(&[[20e3, 0.0]; 6], 0.0, &mut shape).unwrap();
            (state.farm_offset().0[0], farm.lengths()[0])
        };
        let (loose, tight) = (give(10e3), give(40e3));
        assert!(tight.0 < 0.95 * loose.0, "{loose:?} {tight:?}");
        assert!(tight.1 < loose.1);
    }

    /// The model's bed holds up a line's chain, shifted to the line's own
    /// depth at its anchor and never above the straight line to the frame.
    #[test]
    fn a_line_lies_on_the_models_bed() {
        let line = &lines(60.0)[0];
        let top = [line.top[0], line.top[1], -8.0];
        // A bed 5 m too shallow at the anchor, with a shoal under the frame
        let bed = |p: [f64; 2]| Some(if p[1] > -200.0 { -2.0 } else { -55.0 });
        let under = bed_under(line, top, &bed);
        assert_eq!((under[0], under.len()), (-60.0, 31));
        assert!(under[1..20].iter().all(|b| (-60.0..-55.0).contains(b)));
        assert_eq!(*under.last().unwrap(), -8.0);
        // Off the model's mesh it is level, or not there for a shore bolt
        assert_eq!(bed_under(line, top, &|_| None), [-60.0]);
        let ashore = AnchorLine {
            depth: 3.0,
            ..line.clone()
        };
        assert!(bed_under(&ashore, top, &|_| None).is_empty());
    }

    /// Lines that do not fit the frame, a chain longer than its line and a
    /// site without lines are named.
    #[test]
    fn what_does_not_fit_is_named() {
        let refused = |lines: Vec<AnchorLine>, build: MooringBuild| {
            let built = FarmMoorings::new(&frame(), &cages(), lines, build, |_| None);
            built.unwrap_err().to_string()
        };
        let mut off = lines(60.0);
        off[2].top = [0.0, -100.0];
        assert!(refused(off, BUILD).contains("anchor line L3 leaves the frame 50 m"));
        assert!(refused(Vec::new(), BUILD).contains("no anchor lines"));
        let long = MooringBuild {
            chain_length: 400.0,
            ..BUILD
        };
        assert!(refused(lines(60.0), long).contains("no longer than its chain"));
    }
}
