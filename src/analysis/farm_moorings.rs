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
//! gives it that tension at its top between the certificate's two points. The
//! pretensions are as near to the one asked for as lets the farm lie still
//! where the certificate has it, for lines that pull unevenly are tensioned
//! unevenly. Then [`FarmMoorings::hold`] gives the equilibrium under the
//! water's force on each cage's net, frame by frame of a run.
//!
//! A run's own currents are a few days'. For a site survey's largest in 10 or
//! 50 years there is [`FarmMoorings::in_current`], one current over the whole
//! farm, with no cage in another's lee.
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
/// A line whose top is within this share of a cell of a corner of the cells
/// leaves the frame there; and none leaves it from farther beside it.
const AT_CORNER: f64 = 0.3;
/// The lines' tensions in still water, over the pretension asked for, lie
/// between these.
const PRETENSIONS: [f64; 2] = [0.5, 2.0];
/// The farthest (m) the still farm may lie from where the certificate has it.
/// 98 of 100 sites are within 1 m; lines that turn the farm take it tens of
/// metres away.
const OFF_PLACE: f64 = 5.0;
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
    /// Tension at the top of each anchor line in still water (N), as near as
    /// the farm's balance lets it be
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
    /// In each design current asked for
    pub design: Vec<DesignLoad>,
}

/// A farm on its moorings in a current from outside the run: a site survey's
/// for a return period ([`FarmMoorings::in_current`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DesignLoad {
    /// The current (m/s)
    pub current: [f64; 2],
    /// Its force on the farm (N)
    pub force: [f64; 2],
    /// The lines in it
    pub state: MooringState,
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
    /// The plates lie at the corners of the frame's cells, moved to where the
    /// certificate's lines leave them. A line that leaves the frame between
    /// two corners has a plate of its own on the rope there, with bridles to
    /// the cage in that cell.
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

        let [p0, p1, p2, p3] = frame.corners;
        for [a, b] in [[p0, p1], [p1, p2], [p2, p3], [p3, p0]] {
            let l = distance(a, b);
            let off = |line: &AnchorLine| {
                let [x, y] = [0, 1].map(|d| line.top[d] - a[d]);
                ((x * (b[1] - a[1]) - y * (b[0] - a[0])) / l).abs()
            };
            let off = lines.iter().map(off).fold(f64::INFINITY, f64::min);
            if off > AT_CORNER * cell {
                return layout(format!(
                    "no anchor line leaves one side of the frame, the nearest {off:.0} m off it: \
                     the site file's `boundary` is not the frame, or lines are missing"
                ));
            }
        }

        // The frame's ropes, from corner to corner, and those round it
        let along = (0..=n_t).flat_map(|j| (0..n_s).map(move |i| [knot(i, j), knot(i + 1, j)]));
        let across = (0..n_t).flat_map(|j| (0..=n_s).map(move |i| [knot(i, j), knot(i, j + 1)]));
        let sides: Vec<[usize; 2]> = along.chain(across).collect();
        let outer = |&[a, b]: &[usize; 2]| {
            let (i, j) = (
                [a % (n_s + 1), b % (n_s + 1)],
                [a / (n_s + 1), b / (n_s + 1)],
            );
            i == [0, 0] || i == [n_s, n_s] || j == [0, 0] || j == [n_t, n_t]
        };

        // Each line's corner, and the corners where the lines have them
        let mut at_plate = vec![usize::MAX; lines.len()];
        let mut tops = vec![([0.0; 2], 0.0); plates.len()];
        for (line, at) in lines.iter().zip(&mut at_plate) {
            let (plate, off) = nearest(&plates, line.top);
            if off <= AT_CORNER * cell {
                *at = plate;
                let (sum, n) = &mut tops[plate];
                *sum = [sum[0] + line.top[0], sum[1] + line.top[1]];
                *n += 1.0;
            }
        }
        for (plate, (sum, n)) in plates.iter_mut().zip(tops) {
            if n > 0.0 {
                *plate = sum.map(|x| x / n);
            }
        }
        // The others' plates, each a share of the way along a side
        let mut between: Vec<Vec<(f64, usize)>> = vec![Vec::new(); sides.len()];
        for (line, at) in lines.iter().zip(&mut at_plate) {
            if *at != usize::MAX {
                continue;
            }
            let (side, share, off) = sides
                .iter()
                .enumerate()
                .filter(|(_, side)| outer(side))
                .map(|(i, &[a, b])| {
                    let way = [0, 1].map(|d| plates[b][d] - plates[a][d]);
                    let top = [0, 1].map(|d| line.top[d] - plates[a][d]);
                    let share =
                        (top[0] * way[0] + top[1] * way[1]) / (way[0] * way[0] + way[1] * way[1]);
                    let share = share.clamp(0.0, 1.0);
                    (i, share, distance(top, way.map(|w| share * w)))
                })
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .expect("a frame has sides");
            if off > AT_CORNER * cell {
                return layout(format!(
                    "anchor line {} leaves something {off:.0} m beside the frame: if it is the \
                     raft's, say so in the site file",
                    line.id
                ));
            }
            let [a, b] = sides[side];
            let length = distance(plates[a], plates[b]);
            // Straight out from a corner
            if share.min(1.0 - share) * length < AT_CORNER * cell {
                *at = if share < 0.5 { a } else { b };
                continue;
            }
            let near = |&&(s, _): &&(f64, usize)| (s - share).abs() * length < AT_CORNER * cell;
            *at = match between[side].iter().find(near) {
                Some(&(_, plate)) => plate,
                None => {
                    plates
                        .push([0, 1].map(|d| (1.0 - share) * plates[a][d] + share * plates[b][d]));
                    between[side].push((share, plates.len() - 1));
                    plates.len() - 1
                }
            };
        }
        let mut ropes = Vec::with_capacity(plates.len() + sides.len());
        // ... and the cell each is on
        let mut extra: Vec<(usize, usize)> = Vec::new();
        for ([a, b], mut on) in sides.into_iter().zip(between) {
            let (i, j) = (a % (n_s + 1), a / (n_s + 1));
            let cell = j.min(n_t - 1) * n_s + i.min(n_s - 1);
            extra.extend(on.iter().map(|&(_, plate)| (cell, plate)));
            on.sort_by(|p, q| p.0.total_cmp(&q.0));
            let mut from = a;
            for plate in on.into_iter().map(|(_, plate)| plate).chain([b]) {
                ropes.push([from, plate]);
                from = plate;
            }
        }

        // Each cage's cell, and the plates it hangs on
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
        let hangs_on: Vec<[usize; 2]> = in_cell
            .iter()
            .enumerate()
            .flat_map(|(cage, &cell)| {
                let (i, j) = (cell % n_s, cell / n_s);
                let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
                let on_its_sides = extra.iter().filter(move |(c, _)| *c == cell);
                let plates = corners.map(|(i, j)| knot(i, j)).into_iter();
                plates
                    .chain(on_its_sides.map(|&(_, plate)| plate))
                    .map(move |plate| [plate, cage])
            })
            .collect();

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
        let ways: Vec<[f64; 2]> = lines
            .iter()
            .zip(&at_plate)
            .map(|(line, &plate)| {
                let (to, from) = (line.bottom, plates[plate]);
                let length = distance(to, from).hypot(line.depth + z);
                [0, 1].map(|d| (to[d] - from[d]) / length)
            })
            .collect();
        // Is there a line against a pull whichever way?
        for degrees in (0..360).step_by(5) {
            let (x, y) = f64::from(degrees).to_radians().sin_cos();
            let against: f64 = ways.iter().map(|w| (-w[0] * x - w[1] * y).max(0.0)).sum();
            if against < 1.0 {
                return layout(format!(
                    "no anchor line holds the farm against a pull toward {degrees}°: lines are \
                     missing, or another unit (a raft) holds it too"
                ));
            }
        }
        let centres: Vec<[f64; 2]> = cages.iter().map(|&(c, _)| c).collect();
        let (shares, in_frame, in_bridles) =
            still_tensions(&plates, &centres, &at_plate, &ways, &ropes, &hangs_on);
        for ((line, &plate), share) in lines.iter().zip(&at_plate).zip(shares) {
            let [x, y] = plates[plate];
            let made = made_to_pretension(line, [x, y, z], share * build.pretension, &build, &bed)?;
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
        for (ends, share) in ropes.iter().zip(in_frame) {
            let length = distance(plates[ends[0]], plates[ends[1]])
                / (1.0 + share * build.pretension / build.frame_rope.stiffness);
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
        for (&[plate, cage], share) in hangs_on.iter().zip(in_bridles) {
            let (p, (centre, radius)) = (plates[plate], cages[cage]);
            let towards = (p[1] - centre[1]).atan2(p[0] - centre[0]);
            let pitch = std::f64::consts::FRAC_PI_2 / build.bridles as f64;
            let arms: Vec<[f64; 2]> = (0..build.bridles)
                .map(|b| towards + (b as f64 - 0.5 * (build.bridles as f64 - 1.0)) * pitch)
                .map(|angle| [radius * angle.cos(), radius * angle.sin()])
                .collect();
            let long =
                |arm: &[f64; 2]| distance(p, [centre[0] + arm[0], centre[1] + arm[1]]).hypot(z);
            // Their pull together is along the line from plate to centre
            let apart = distance(p, centre);
            let along = |arm: &[f64; 2]| {
                let on = [0, 1].map(|d| centre[d] + arm[d] - p[d]);
                let way = [0, 1].map(|d| (centre[d] - p[d]) / apart);
                (on[0] * way[0] + on[1] * way[1]) / long(arm)
            };
            let tension = share * build.pretension / arms.iter().map(along).sum::<f64>();
            for arm in &arms {
                net_lines.push(CableLine {
                    ends: [
                        LineEnd::Joint {
                            joint: plate,
                            arm: [0.0; 3],
                        },
                        LineEnd::Joint {
                            joint: plates.len() + cage,
                            arm: [arm[0], arm[1], 0.0],
                        },
                    ],
                    cables: vec![
                        build
                            .bridle
                            .cable(long(arm) / (1.0 + tension / build.bridle.stiffness)),
                    ],
                    bed: Vec::new(),
                });
            }
        }

        let net = CableNet::new(joints, &net_lines, ELEMENT);
        let mut rest = net.start();
        net.balance(&vec![[0.0; 3]; plates.len() + cages.len()], 0.0, &mut rest)
            .map_err(|source| MooringError::Unbalanced {
                what: "the farm in still water".into(),
                source,
            })?;
        let still = &rest.joints()[plates.len()..];
        let off = [0, 1].map(|d| {
            let off = still.iter().zip(cages).map(|(at, (c, _))| at[d] - c[d]);
            off.sum::<f64>() / cages.len() as f64
        });
        let off = off[0].hypot(off[1]);
        if off > OFF_PLACE {
            return layout(format!(
                "in still water the anchor lines pull the farm {off:.0} m off its place: lines \
                 are missing, or another unit (a raft) holds it too"
            ));
        }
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

    /// The farm in `current`, whose force on each cage's net is `force` (N),
    /// with the surface at mean sea level.
    pub fn in_current(
        &self,
        current: [f64; 2],
        force: &[[f64; 2]],
    ) -> Result<DesignLoad, MooringError> {
        let state = self
            .hold(force, 0.0, &mut self.rest.clone())
            .map_err(|source| MooringError::Unbalanced {
                what: format!("the farm in {:.2} m/s", current[0].hypot(current[1])),
                source,
            })?;
        Ok(DesignLoad {
            current,
            force: [0, 1].map(|d| force.iter().map(|f| f[d]).sum()),
            state,
        })
    }

    /// The anchor line that carries the largest share of its breaking load in
    /// `state`, and that share.
    pub fn most_loaded(&self, state: &MooringState) -> (usize, f64) {
        let shares = state.anchor.iter().map(|&t| self.utilization(t));
        let largest = shares.enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        largest.expect("a farm has anchor lines")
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

/// The tensions of the anchor lines at their plates, of the frame's `ropes`
/// and of each cage's bridles together from each plate it `hangs_on` (plate,
/// cage), in still water and over the pretension: those that hold the plates
/// and the cages' `centres` still and lie nearest to 1 in the lines (least
/// squares of both), each line within [`PRETENSIONS`] and no rope pushing.
/// `ways` are the level parts of the unit vectors along the lines from their
/// plates (`at_plate`).
fn still_tensions(
    plates: &[[f64; 2]],
    centres: &[[f64; 2]],
    at_plate: &[usize],
    ways: &[[f64; 2]],
    ropes: &[[usize; 2]],
    hangs_on: &[[usize; 2]],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    /// The weight of a force left on a joint against a line off its aim ...
    const BALANCE: f64 = 100.0;
    /// ... and of a frame rope's tension and a bridle's, of which the smallest
    /// will do, rather the frame's
    const ROPES: [f64; 2] = [1e-2, 1e-1];
    // What each pulls on its joints per unit of tension: the lines, then the
    // ropes and the bridles, on both their ends
    let joints: Vec<[f64; 2]> = plates.iter().chain(centres).copied().collect();
    let lines = at_plate.iter().zip(ways).map(|(&p, &way)| vec![(p, way)]);
    let n_ropes = ropes.len();
    let bridles = hangs_on.iter().map(|&[plate, c]| [plate, plates.len() + c]);
    let ropes = ropes.iter().copied().chain(bridles).map(|[a, b]| {
        let l = distance(joints[a], joints[b]);
        let way = [0, 1].map(|d| (joints[b][d] - joints[a][d]) / l);
        vec![(a, way), (b, way.map(|w| -w))]
    });
    let pulls: Vec<Vec<(usize, [f64; 2])>> = lines.chain(ropes).collect();
    // One tension after the other to its best within its bounds (a projected
    // Gauss–Seidel iteration on a convex problem)
    let n = ways.len();
    let mut tensions: Vec<f64> = (0..pulls.len()).map(|i| f64::from(i < n)).collect();
    let mut left = vec![[0.0; 2]; joints.len()];
    for &(joint, way) in pulls[..n].iter().flatten() {
        left[joint] = [0, 1].map(|d| left[joint][d] + way[d]);
    }
    for _ in 0..2000 {
        let mut largest = 0.0_f64;
        for (i, (tension, pulls)) in tensions.iter_mut().zip(&pulls).enumerate() {
            let (weight, aim, [least, most]) = if i < n {
                (1.0, 1.0, PRETENSIONS)
            } else {
                let bridle = usize::from(i >= n + n_ropes);
                (ROPES[bridle], 0.0, [0.0, f64::INFINITY])
            };
            let (mut slope, mut stiffness) = (weight * (*tension - aim), weight);
            for &(joint, way) in pulls {
                slope += BALANCE * (left[joint][0] * way[0] + left[joint][1] * way[1]);
                stiffness += BALANCE * (way[0] * way[0] + way[1] * way[1]);
            }
            let step = (*tension - slope / stiffness).clamp(least, most) - *tension;
            *tension += step;
            for &(joint, way) in pulls {
                left[joint] = [0, 1].map(|d| left[joint][d] + step * way[d]);
            }
            largest = largest.max(step.abs());
        }
        if largest < 1e-6 {
            break;
        }
    }
    let bridles = tensions.split_off(n + n_ropes);
    let ropes = tensions.split_off(n);
    (tensions, ropes, bridles)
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
            design: Vec::new(),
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
/// `pretension` at the plate.
fn made_to_pretension(
    line: &AnchorLine,
    top: [f64; 3],
    pretension: f64,
    build: &MooringBuild,
    bed: &impl Fn([f64; 2]) -> Option<f64>,
) -> Result<CableLine, MooringError> {
    let bottom = [line.bottom[0], line.bottom[1], -line.depth];
    let direct = distance(line.bottom, [top[0], top[1]]).hypot(top[2] - bottom[2]);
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
    let stretch = pretension / build.anchor_rope.stiffness;
    let (mut short, mut long) = (rope * (1.0 - 2.0 * stretch).max(0.5), rope);
    let mut lengthened = 0.0;
    while tension(long)? > pretension {
        if lengthened > 0.1 * direct {
            return Err(MooringError::Layout(format!(
                "anchor line {} hangs heavier than its pretension of {:.0} kN: check \
                 farm.moorings.pretension_kn and the chain",
                line.id,
                pretension / 1e3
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
        if tension(middle)? > pretension {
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
    let steps = (distance(line.bottom, [top[0], top[1]]) / BED_STEP)
        .ceil()
        .max(1.0) as usize;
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

    /// In still water every line has about its pretension (the plates sink a
    /// little under the lines' weight) and the farm lies where the certificate
    /// has it.
    #[test]
    fn still_water_leaves_the_pretension() {
        let farm = farm(BUILD);
        let still = farm.state(farm.rest());
        for (line, t) in farm.lines().iter().zip(&still.anchor) {
            assert!((t[1] / 20e3 - 1.0).abs() < 0.08, "{}: {t:?}", line.id);
        }
        for (at, (c, _)) in farm.rest().joints()[farm.n_plates..].iter().zip(cages()) {
            assert!((at[0] - c[0]).hypot(at[1] - c[1]) < 0.2, "{at:?} {c:?}");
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

    /// A line from the middle of a cell's side has a plate there, on the
    /// frame's rope, and does its share.
    #[test]
    fn a_line_between_two_corners_has_a_plate_of_its_own() {
        let mut with = lines(60.0);
        for y in [-100.0, 100.0] {
            with.push(AnchorLine {
                id: format!("middle {y}"),
                top: [0.0, y],
                bottom: [0.0, 4.0 * y],
                depth: 60.0,
            });
        }
        let without = farm(BUILD);
        let farm = FarmMoorings::new(&frame(), &cages(), with, BUILD, |_| None).unwrap();
        assert_eq!(farm.n_plates, without.n_plates + 2);
        assert_eq!(farm.n_frame_ropes, without.n_frame_ropes + 2);
        let state = farm
            .hold(&[[0.0, 40e3]; 6], 0.0, &mut farm.rest().clone())
            .unwrap();
        let of = |id: &str| {
            let i = farm.lines().iter().position(|l| l.id == id).unwrap();
            state.anchor[i][1]
        };
        // Less than its neighbours, for the rope gives there
        assert!(of("middle -100") > 15e3 && of("middle -100") < of("L3"));
        assert!(of("middle 100") < 5e3, "{:?}", state.anchor);
    }

    /// Lines that pull unevenly are tensioned unevenly, so that the still
    /// farm lies where the certificate has it.
    #[test]
    fn uneven_lines_are_tensioned_to_balance() {
        let mut uneven = lines(60.0);
        // Three more to the east
        for (k, y) in [-100.0, 0.0, 100.0].into_iter().enumerate() {
            uneven.push(AnchorLine {
                id: format!("E{k}"),
                top: [150.0, y],
                bottom: [450.0, y + 20.0],
                depth: 60.0,
            });
        }
        let farm = FarmMoorings::new(&frame(), &cages(), uneven, BUILD, |_| None).unwrap();
        let still = farm.state(farm.rest());
        let to = |way: f64| -> Vec<f64> {
            let lines = farm.lines().iter().zip(&still.anchor);
            lines
                .filter(|(l, _)| (l.bottom[0] - l.top[0]) * way > 250.0)
                .map(|(_, t)| t[1])
                .collect()
        };
        let (east, west) = (to(1.0), to(-1.0));
        assert_eq!((east.len(), west.len()), (6, 3));
        assert!(east.iter().all(|t| (9e3..20e3).contains(t)), "{east:?}");
        assert!(west.iter().all(|t| (22e3..41e3).contains(t)), "{west:?}");
        for (at, (c, _)) in farm.rest().joints()[farm.n_plates..].iter().zip(cages()) {
            assert!((at[0] - c[0]).hypot(at[1] - c[1]) < 1.0, "{at:?} {c:?}");
        }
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

    /// Lines that do not fit the frame or do not hold it, a chain longer than
    /// its line and a site without lines are named.
    #[test]
    fn what_does_not_fit_is_named() {
        let refused = |lines: Vec<AnchorLine>, build: MooringBuild| {
            let built = FarmMoorings::new(&frame(), &cages(), lines, build, |_| None);
            built.unwrap_err().to_string()
        };
        let mut off = lines(60.0);
        off[2].top = [0.0, -140.0];
        assert!(refused(off, BUILD).contains("line L3 leaves something 40 m beside the frame"));
        // None to the south
        let mut north = lines(60.0);
        north.retain(|l| l.top[1] > -100.0 || l.bottom[1] > -400.0);
        assert!(refused(north, BUILD).contains("against a pull toward 0°"));
        let mut north = lines(60.0);
        north.retain(|l| l.top[1] > -100.0);
        assert!(refused(north, BUILD).contains("no anchor line leaves one side of the frame"));
        assert!(refused(Vec::new(), BUILD).contains("no anchor lines"));
        let long = MooringBuild {
            chain_length: 400.0,
            ..BUILD
        };
        assert!(refused(lines(60.0), long).contains("no longer than its chain"));
    }
}
