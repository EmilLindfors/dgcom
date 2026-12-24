//! `[particles]`: particles in a finished run's current, and which zones they
//! reach (TODO F.2, [`CaseFile::track`]).
//!
//! The particles need nothing of the run but its current, and that is in its
//! snapshot file with the mesh, the bed and the cages. So they are tracked
//! from the file: at the end of the run, and again whenever another
//! diffusivity, depth, release or zone is asked for (`dgcom track`), on one
//! flow. A tracker in the running model would see the current no more often
//! (its states come at the output times too) and would have to be kept in
//! the restarts; a resumed run's file goes on where the stopped run's ended,
//! and so do its particles.
//!
//! The seeds' particles are tracked together, each with its own stream of
//! random numbers, so the result does not depend on the number of threads.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use super::{CaseError, CaseFile, ParticleZone, ParticlesSection, mesh_position};
use crate::boundary::TidalConstituent;
use crate::io::{
    LocalProjection, ParticleFileWriter, ParticleFrame, SnapshotFrame, SnapshotHeader,
    SnapshotReader, status_code,
};
use crate::mesh::{Bathymetry2D, Footprint, Mesh2D, PointLocator2D};
use crate::operators::DGOperators2D;
use crate::particles::{
    ConnectivityEnsemble, ConnectivityRecorder, ContactZone, Particle2D, ParticleStatus,
    ParticleTracker2D, ParticleVelocity2D, SnapshotVelocity2D, WalkTracer, release_points,
};
use crate::source::NetCage;

/// A zone of a case's particles: its name, where it is, and whether it
/// releases any.
#[derive(Clone, Debug)]
pub struct TrackedZone {
    /// Its name in `connectivity.csv`
    pub name: String,
    /// Its footprint on the mesh, depth range and return distance
    pub zone: ContactZone,
    /// Whether it releases particles
    pub release: bool,
}

/// What became of a case's particles ([`CaseFile::track`]).
#[derive(Clone, Debug)]
pub struct TrackReport {
    /// The zones, in the connectivity's order
    pub zones: Vec<TrackedZone>,
    /// The releases' times (s)
    pub released_s: Vec<f64>,
    /// Repetitions of every release
    pub seeds: usize,
    /// Every particle's source and contacts; its group is
    /// `seed · releases + release`
    pub contacts: ConnectivityRecorder,
    /// Every particle at the end, in the order of `contacts`
    pub particles: Vec<Particle2D>,
    /// The end of the tracking (s)
    pub end_s: f64,
    /// Wall-clock time (s)
    pub wall_time_s: f64,
    /// What was read and done, line by line
    pub notes: Vec<String>,
}

impl TrackReport {
    /// The connectivity of one release (`None`: of all), a matrix per seed.
    pub fn ensemble(&self, release: Option<usize>) -> ConnectivityEnsemble {
        let n = self.released_s.len();
        ConnectivityEnsemble::new(
            (0..self.seeds)
                .map(|seed| {
                    self.contacts.matrix(0.0, |group| {
                        group / n == seed && release.is_none_or(|r| group % n == r)
                    })
                })
                .collect(),
        )
    }

    /// The share of the particles from zone `source` that came into contact
    /// with at least one other releasing zone (a cage's larvae with another
    /// cage): its mean over the seeds, and their sample standard deviation
    /// (0 for one).
    pub fn reached_another(&self, source: usize) -> (f64, f64) {
        let (mut reached, mut released) = (vec![0.0; self.seeds], vec![0.0; self.seeds]);
        for i in 0..self.contacts.len() {
            let (from, group, _) = self.contacts.particle(i);
            if from != source {
                continue;
            }
            let seed = group / self.released_s.len();
            released[seed] += 1.0;
            let other = |zone: usize| zone != source && self.zones[zone].release;
            if self
                .contacts
                .particle_contacts(i)
                .iter()
                .any(|c| other(c.zone))
            {
                reached[seed] += 1.0;
            }
        }
        let shares = || std::iter::zip(&reached, &released).map(|(a, b): (&f64, &f64)| a / b);
        let n = self.seeds as f64;
        let mean = shares().sum::<f64>() / n;
        let squares: f64 = shares().map(|x| (x - mean).powi(2)).sum();
        (mean, (squares / (n - 1.0).max(1.0)).sqrt())
    }

    /// The share of the particles in the water, stranded and out through an
    /// open boundary at the end.
    pub fn fates(&self) -> [f64; 3] {
        let share = |is: fn(ParticleStatus) -> bool| {
            let n = self.particles.iter().filter(|p| is(p.status())).count();
            n as f64 / self.particles.len().max(1) as f64
        };
        [
            share(|s| s == ParticleStatus::Active),
            share(|s| s == ParticleStatus::Stranded),
            share(|s| matches!(s, ParticleStatus::Exited(_))),
        ]
    }

    /// `connectivity.csv`: per seed, release and pair of zones, the released
    /// particles, those in contact with the receiver, their share, the mean
    /// exposure per released particle (s) and the median age at first contact
    /// (h, empty without contacts).
    fn write_csv(&self, path: &Path) -> Result<(), CaseError> {
        let mut text = String::from(
            "seed,release,release_h,source,receiver,released,reached,share,exposure_s,\
             first_contact_h\n",
        );
        let n = self.released_s.len();
        for release in 0..n {
            for (seed, matrix) in self.ensemble(Some(release)).members().iter().enumerate() {
                for (i, source) in self.zones.iter().enumerate().filter(|(_, z)| z.release) {
                    for (j, receiver) in self.zones.iter().enumerate() {
                        let mut ages: Vec<f64> = self
                            .contacts
                            .contacts(i, j, |group| group == seed * n + release)
                            .iter()
                            .map(|c| c.first)
                            .collect();
                        ages.sort_by(f64::total_cmp);
                        let median = ages
                            .get(ages.len() / 2)
                            .map_or(String::new(), |age| format!("{:.4}", age / 3600.0));
                        let _ = writeln!(
                            text,
                            "{seed},{release},{},{},{},{},{},{},{},{median}",
                            self.released_s[release] / 3600.0,
                            source.name,
                            receiver.name,
                            matrix.released(i),
                            matrix.reached(i, j),
                            matrix.share(i, j),
                            matrix.mean_exposure(i, j),
                        );
                    }
                }
            }
        }
        fs::write(path, text).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))
    }
}

impl CaseFile {
    /// Track the case's particles (`[particles]`) in the snapshot file of its
    /// finished run in [`Self::output_dir`], and write `connectivity.csv` and
    /// `<run.name>.dgpart` beside it. The mesh, the bed, the projection and
    /// the farm's cages are the file's; the case gives the particles.
    pub fn track(&self) -> Result<TrackReport, CaseError> {
        let start = Instant::now();
        let spec = self.case.particles.as_ref().ok_or_else(|| {
            CaseError::Invalid("the case has no [particles] to track".to_string())
        })?;
        let dir = self.output_dir();
        let path = dir.join(format!("{}.dgsnap", self.case.run.name));
        let io = |e: &dyn std::fmt::Display| CaseError::Io(format!("{}: {e}", path.display()));
        let mut reader = SnapshotReader::open(&path).map_err(|e| io(&e))?;
        let header = reader.header().clone();
        let times = reader.times().map_err(|e| io(&e))?;
        let mut notes = vec![format!(
            "the current of {}{}",
            path.display(),
            header
                .metadata("build")
                .map_or(String::new(), |b| format!(" ({b})"))
        )];

        let releases = spec.release_times(self.case.spinup_hours());
        let hours = |t: f64| t / 3600.0;
        let (first, last) = (releases[0], releases[releases.len() - 1]);
        let (from, to) = match times[..] {
            [from, .., to] if from <= first + 1e-6 && last < to => (from, to),
            [from, .., to] => {
                return Err(CaseError::Invalid(format!(
                    "the particles are released at {:.2} to {:.2} h (particles.start_hours, \
                     .releases, .release_every_hours), the frames of {} are at {:.2} to {:.2} h",
                    hours(first),
                    hours(last),
                    path.display(),
                    hours(from),
                    hours(to)
                )));
            }
            _ => return Err(io(&"fewer than two frames")),
        };
        if spec.depth_m.is_some() && header.levels.is_none() {
            return Err(CaseError::Invalid(format!(
                "particles.depth_m: {} is a 2D run's, with the depth-mean current only",
                path.display()
            )));
        }

        let ops = DGOperators2D::new(header.order);
        let zones = tracked_zones(spec, header.projection().as_ref(), &header.cages())?;
        let mut tracker = ParticleTracker2D::new(&header.mesh, &ops)
            .with_diffusivity(spec.diffusivity_m2_s)
            .with_walk_tracer(match spec.depth_m {
                None => WalkTracer::DepthIntegrated,
                Some(_) => WalkTracer::Surface,
            });
        if spec.stranding_depth_m > 0.0 {
            tracker = tracker.with_stranding_depth(spec.stranding_depth_m);
        }
        // The viewer's file: the first seed's particles, by their zone
        let names: Vec<&str> = zones.iter().map(|z| z.name.as_str()).collect();
        let file = path.with_extension("dgpart");
        let mut writer = ParticleFileWriter::create(&file, &names, &[("source", "dgcom")])
            .map_err(|e| CaseError::Io(format!("{}: {e}", file.display())))?;

        let mut cloud = Cloud {
            spec,
            header: &header,
            ops: &ops,
            contacts: ConnectivityRecorder::new(zones.iter().map(|z| z.zone.clone()).collect()),
            zones: &zones,
            tracker,
            particles: Vec::new(),
            releases: &releases,
            released: 0,
            before_step: Vec::new(),
            longest_step: 0.0,
        };
        // From the last frame before the first release, a pair at a time
        let i0 = times.partition_point(|&t| t <= first + 1e-6) - 1;
        let mut frames = [SnapshotFrame::default(), SnapshotFrame::default()];
        reader
            .read_frame_into(i0, &mut frames[0])
            .map_err(|e| io(&e))?;
        let mut now = first.max(times[i0]);
        for i in i0 + 1..times.len() {
            reader
                .read_frame_into(i, &mut frames[1])
                .map_err(|e| io(&e))?;
            if frames[1].t <= frames[0].t {
                return Err(io(&format!(
                    "frame {i} at {:.2} h is not after the one before it",
                    hours(frames[1].t)
                )));
            }
            let field = SnapshotVelocity2D::between(&header, &frames[0], &frames[1], spec.depth_m)
                .expect("checked: a depth needs a 3D run's file");
            if i == i0 + 1 && now == frames[0].t {
                cloud.release_due(&field, now)?;
                writer
                    .write(&cloud.frame(&frames[0]))
                    .map_err(|e| CaseError::Io(format!("{}: {e}", file.display())))?;
            }
            cloud.advance(&field, now, frames[1].t)?;
            now = frames[1].t;
            writer
                .write(&cloud.frame(&frames[1]))
                .map_err(|e| CaseError::Io(format!("{}: {e}", file.display())))?;
            frames.swap(0, 1);
        }

        let interval = times[i0..]
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(0.0, f64::max);
        let m2 = TidalConstituent::m2(1.0, 0.0).angular_frequency();
        notes.push(format!(
            "{:.2} to {:.2} h of its {:.2} to {:.2} h, linear between frames at most {:.0} min \
             apart ({:.2} % of M2's current)",
            hours(first),
            hours(to),
            hours(from),
            hours(to),
            interval / 60.0,
            100.0 * (m2 * interval).powi(2) / 8.0
        ));
        let narrowest = zones
            .iter()
            .map(|z| equivalent_radius(&z.zone.footprint))
            .fold(f64::INFINITY, f64::min);
        if cloud.longest_step > narrowest {
            notes.push(format!(
                "a particle moved {:.0} m in one step, more than the narrowest zone's radius \
                 ({narrowest:.0} m): it may pass a zone unseen; take a smaller \
                 particles.step_seconds",
                cloud.longest_step
            ));
        }
        let Cloud {
            contacts,
            particles,
            ..
        } = cloud;
        let mut report = TrackReport {
            contacts,
            particles,
            released_s: releases.clone(),
            seeds: spec.seeds,
            end_s: to,
            wall_time_s: 0.0,
            notes,
            zones,
        };
        report.write_csv(&dir.join("connectivity.csv"))?;
        report.wall_time_s = start.elapsed().as_secs_f64();
        Ok(report)
    }

    /// The zones of the case's particles on `mesh`, each releasing one
    /// checked to have water at mean sea level: what [`Self::track`] would
    /// refuse after the run, before it.
    pub(super) fn check_particle_zones(
        &self,
        spec: &ParticlesSection,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        bathymetry: &Bathymetry2D,
        projection: Option<&LocalProjection>,
        cages: &[NetCage],
    ) -> Result<Vec<TrackedZone>, CaseError> {
        let zones = tracked_zones(spec, projection, cages)?;
        let locator = PointLocator2D::new(mesh);
        for zone in zones.iter().filter(|z| z.release) {
            let points = release_points(&zone.zone.footprint, 1, 0, |p| {
                locator.locate(p).is_some_and(|at| {
                    let mut weights = vec![0.0; ops.n_nodes];
                    ops.interpolation_weights_into(at.r, at.s, &mut weights);
                    let bed = bathymetry.element(at.element);
                    weights.iter().zip(bed).map(|(w, b)| w * b).sum::<f64>() < 0.0
                })
            });
            if points.is_none() {
                return Err(no_water(&zone.name));
            }
        }
        Ok(zones)
    }
}

impl ParticlesSection {
    /// The releases and the zones in a line, for the domain's notes.
    pub(super) fn describe(&self, zones: &[TrackedZone], spinup_hours: f64) -> String {
        let releasing = zones.iter().filter(|z| z.release).count();
        let times: Vec<String> = self
            .release_times(spinup_hours)
            .iter()
            .map(|t| format!("{:.2}", t / 3600.0))
            .collect();
        format!(
            "particles: {} from each of {releasing} zones (of {}) at {} h, in {} seeds; K = {} \
             m²/s, with the current {}",
            self.per_zone,
            zones.len(),
            times.join(", "),
            self.seeds,
            self.diffusivity_m2_s,
            match self.depth_m {
                Some(depth) => format!("{depth} m below the surface"),
                None => "of the depth mean".to_string(),
            }
        )
    }
}

fn no_water(name: &str) -> CaseError {
    CaseError::Invalid(format!(
        "particles.zone {name:?} has no water in the mesh to release particles in"
    ))
}

/// The radius of the circle with the footprint's area.
fn equivalent_radius(footprint: &Footprint) -> f64 {
    (footprint.area() / std::f64::consts::PI).sqrt()
}

/// The zones of `spec` on the mesh plane: the run's `cages`, then its own.
fn tracked_zones(
    spec: &ParticlesSection,
    projection: Option<&LocalProjection>,
    cages: &[NetCage],
) -> Result<Vec<TrackedZone>, CaseError> {
    let everywhere = [0.0, f64::INFINITY];
    let zone = |footprint: Footprint, depth: [f64; 2], back: Option<f64>| {
        let back = back.unwrap_or_else(|| equivalent_radius(&footprint));
        ContactZone::new(footprint, depth).with_return_distance(back)
    };
    let mut zones: Vec<TrackedZone> = cages
        .iter()
        .filter(|_| spec.cages)
        .filter_map(|c| c.footprint.circle().map(|circle| (circle, c.net_depth)))
        .enumerate()
        .map(|(i, ((center, radius), net_depth))| TrackedZone {
            name: format!("cage {}", i + 1),
            // Depth-mean particles have no depth: at the surface to a zone
            zone: zone(Footprint::Circle { center, radius }, [0.0, net_depth], None),
            release: true,
        })
        .collect();
    for z in &spec.zones {
        if zones.iter().any(|other| other.name == z.name) {
            return Err(CaseError::Invalid(format!(
                "particles.zone {:?} has the name of one of the farm's cages",
                z.name
            )));
        }
        zones.push(TrackedZone {
            name: z.name.clone(),
            zone: zone(z.footprint(projection), everywhere, z.return_distance_m),
            release: z.release,
        });
    }
    if !zones.iter().any(|z| z.release) {
        return Err(CaseError::Invalid(
            "particles: no zone releases any (the run has no cages)".into(),
        ));
    }
    Ok(zones)
}

impl ParticleZone {
    /// The zone's footprint on the mesh plane, a placed mesh's by its
    /// `projection`.
    fn footprint(&self, projection: Option<&LocalProjection>) -> Footprint {
        let at = |x, y, lon, lat| mesh_position(projection, x, y, lon, lat);
        if let Some(radius) = self.radius_m {
            let center = at(self.x_m, self.y_m, self.lon, self.lat);
            return Footprint::Circle { center, radius };
        }
        Footprint::Polygon(match (&self.polygon_m, &self.polygon_lonlat) {
            (Some(vertices), _) => vertices.clone(),
            (_, Some(vertices)) => vertices
                .iter()
                .map(|&[lon, lat]| at(None, None, Some(lon), Some(lat)))
                .collect(),
            _ => unreachable!("validated"),
        })
    }
}

/// The particles as they are tracked.
struct Cloud<'a> {
    spec: &'a ParticlesSection,
    header: &'a SnapshotHeader,
    ops: &'a DGOperators2D,
    zones: &'a [TrackedZone],
    tracker: ParticleTracker2D<'a>,
    /// Every seed's, in the order they were released
    particles: Vec<Particle2D>,
    contacts: ConnectivityRecorder,
    /// The releases' times (s), and how many have been
    releases: &'a [f64],
    released: usize,
    /// The positions before the step, reused
    before_step: Vec<[f64; 2]>,
    /// The farthest a particle moved in one step (m)
    longest_step: f64,
}

impl Cloud<'_> {
    /// Move the particles from `from` to `to` through `field`, releasing those
    /// due on the way and at its end.
    fn advance(
        &mut self,
        field: &impl ParticleVelocity2D,
        from: f64,
        to: f64,
    ) -> Result<(), CaseError> {
        let mut now = from;
        loop {
            self.release_due(field, now)?;
            if now >= to {
                return Ok(());
            }
            let until = self
                .releases
                .get(self.released)
                .map_or(to, |&due| due.min(to));
            let n = ((until - now) / self.spec.step_seconds).ceil().max(1.0);
            let dt = (until - now) / n;
            for s in 0..n as usize {
                self.step(field, now + s as f64 * dt, dt);
            }
            now = until;
        }
    }

    /// One tracking step, and the contacts at its end of the particles that
    /// are in the water.
    fn step(&mut self, field: &impl ParticleVelocity2D, t: f64, dt: f64) {
        self.before_step.clear();
        self.before_step
            .extend(self.particles.iter().map(Particle2D::position));
        self.tracker.step(&mut self.particles, field, t, dt);
        let depth = self.spec.depth_m.unwrap_or(0.0);
        for (i, p) in self.particles.iter().enumerate() {
            if p.status() != ParticleStatus::Active {
                continue;
            }
            let ([x, y], [x0, y0]) = (p.position(), self.before_step[i]);
            self.longest_step = self.longest_step.max((x - x0).hypot(y - y0));
            self.contacts
                .record(i, t + dt, dt, p.position(), || depth, 1.0);
        }
    }

    /// Release the batches due at `now` into the water of `field`: in every
    /// seed `per_zone` particles in each releasing zone.
    fn release_due(&mut self, field: &impl ParticleVelocity2D, now: f64) -> Result<(), CaseError> {
        let shallowest = self.spec.stranding_depth_m.max(1e-3);
        while self
            .releases
            .get(self.released)
            .is_some_and(|&due| due <= now + 1e-6)
        {
            let in_water = |p: [f64; 2]| {
                self.tracker.locator().locate(p).is_some_and(|at| {
                    let mut weights = vec![0.0; self.ops.n_nodes];
                    self.ops
                        .interpolation_weights_into(at.r, at.s, &mut weights);
                    field
                        .depth(at.element, &weights, now)
                        .is_some_and(|h| h > shallowest)
                })
            };
            for seed in 0..self.spec.seeds {
                let group = seed * self.releases.len() + self.released;
                for (j, zone) in self.zones.iter().enumerate().filter(|(_, z)| z.release) {
                    let draw = (group * self.zones.len() + j) as u64;
                    let points =
                        release_points(&zone.zone.footprint, self.spec.per_zone, draw, in_water)
                            .ok_or_else(|| no_water(&zone.name))?;
                    for p in points {
                        let id = self.contacts.add(j, group, now, p);
                        let particle = self.tracker.release(id as u64, p);
                        self.particles.push(particle.expect("located above"));
                    }
                }
            }
            self.released += 1;
        }
        Ok(())
    }

    /// The first seed's particles at `frame`, for the viewer: their height is
    /// the surface's, or their depth's below it.
    fn frame(&self, frame: &SnapshotFrame) -> ParticleFrame {
        let mut out = ParticleFrame {
            t: frame.t,
            ..Default::default()
        };
        let n = self.ops.n_nodes;
        let mut weights = vec![0.0; n];
        for (i, p) in self.particles.iter().enumerate() {
            let (source, group, born) = self.contacts.particle(i);
            if group >= self.releases.len() {
                continue;
            }
            let at = p.point();
            self.ops
                .interpolation_weights_into(at.r, at.s, &mut weights);
            let nodes = at.element.as_usize() * n..(at.element.as_usize() + 1) * n;
            let (mut eta, mut bed) = (0.0, 0.0);
            for (w, node) in weights.iter().zip(nodes) {
                eta += w * f64::from(frame.eta[node]);
                bed += w * self.header.bathymetry[node];
            }
            let z = (eta - self.spec.depth_m.unwrap_or(0.0)).max(bed.min(eta));
            let [x, y] = p.position();
            out.xy.push([x as f32, y as f32]);
            out.z.push(z as f32);
            out.status.push(status_code(p.status()));
            out.kind.push(source as u8);
            out.born.push(born as f32);
        }
        out
    }
}
