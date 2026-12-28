# DGCOM

**DGCOM, the Discontinuous Galerkin Coastal Ocean Model**, is a highly experimental coastal ocean model written in Rust. It uses nodal DG on unstructured quadrilateral meshes for the 2D shallow-water equations, and a ROMS-style 3D layer: sigma coordinates, mode splitting and GLS mixing. A coast is described by its case file. So far it is validated on the Norwegian coast (Frøya, Bodø), nested in NorKyst-800; running any coastal domain from a case file is the work in progress (`TODO.md` P8).

DGCOM is not a port of ROMS. It follows ROMS's recipe for the 3D physics and is validated against ROMS-based NorKyst-800.

## Quick start

A run is described by a case file: the mesh, the bed, the physics, the open boundaries and the output, in TOML. The example is an idealized estuary that needs no input data:

```sh
cargo build --release --bin dgcom --no-default-features --features parallel,simd   # no native NetCDF needed
./target/release/dgcom check cases/tidal_channel/case.toml   # validate it, print it with every default
./target/release/dgcom mesh  cases/tidal_channel/case.toml   # write its mesh and bed (Gmsh, VTK) to inspect
./target/release/dgcom run   cases/tidal_channel/case.toml   # 25 h of tide in a few seconds
# with [restart] interval_hours = H: dgcom run case.toml --resume <output>/<name>.restart
```

The run writes to `cases/tidal_channel/output/tidal_channel/`:
- `case.resolved.toml`: the case as run, with every default filled in;
- `stations.csv`: the surface and the current at the case's stations;
- `tidal_channel.dgsnap`: the whole state, for the viewer in `viz/`.

`output.vtk = true` adds ParaView files, and `output.netcdf = true` adds CF NetCDF (the default build, which needs HDF5/netCDF-C: see below). `--set key.path=value` overrides any key for a run, e.g. `--set numerics.cfl=0.5`. Unknown keys are errors. Every key and its default is documented in the `dgcom::case::schema` module (`cargo doc --open`).

Case files cover the 2D model:
- meshes: rectangles, Gmsh meshes, and longitude/latitude boxes clipped to the water;
- beds: uniform, sloping, or from a GeoTIFF;
- open boundaries: still water, a harmonic tide, or a tidal atlas.

`cases/froya/case.toml` and `cases/bodo/case.toml` run Frøya–Smøla–Hitra and Bodø on Kartverket's topobathy model, with NorKyst-800's tide along the open boundary from a tidal atlas. Their headers say how to fetch the inputs. `cases/froya/nested.toml` and `cases/bodo/nested.toml` nest the same domains in NorKyst-800 instead (`[boundary.nesting]`: the parent's level and current at the boundary, a relaxation band, the bed blended to the parent's). `cases/{bodo,froya}/scored_2026-06-12.toml` are the validation's scored nested runs (`notes/validation.md`), with the bed a 3D model needs (`[bathymetry.slopes_3d]`). `cases/froya/weather.toml` adds MET Nordic's wind and pressure (`[atmosphere]`). `cases/bodo/scored_3d_2026-06-12.toml` runs the 3D model (`[three_d]`: 20 σ-layers started from NorKyst-800's columns and nested in them). `cases/froya/storm_2025-10-09.toml` couples spectral waves to the tide in a storm (`[waves]`: MET Norway's WAM spectra on the boundary, MET Nordic's wind). `cases/froya/kattholmen_farm.toml` puts a salmon farm's net cages in the flow (`[farm]`, from a Fiskeridirektoratet site file).

## Windows HDF5/netCDF-C Setup

The default feature set enables NetCDF I/O, so Windows builds need native HDF5 and netCDF-C libraries available to Cargo.

(On Ubuntu 24.04 `sudo apt-get install pkg-config libhdf5-dev libnetcdf-dev` is all it takes; CI's NetCDF job builds with these.)

Use the Miniforge/conda-forge setup in [docs/windows-native-deps.md](docs/windows-native-deps.md). The important detail is to pin HDF5 to the supported 1.14 line:

```powershell
conda create -y -n roms-rs -c conda-forge "hdf5=1.14.4" "libnetcdf<4.10" pkg-config
conda env config vars set -n roms-rs HDF5_DIR="$env:USERPROFILE\miniforge3\envs\roms-rs" NETCDF_DIR="$env:USERPROFILE\miniforge3\envs\roms-rs"
conda activate roms-rs
cargo check
```

For work that does not need NetCDF I/O:

```powershell
cargo check --no-default-features --features parallel,simd
```

## Changelog

Notable changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## License

DGCOM is source-available under the [DGCOM Noncommercial License 1.0.0](LICENSE.md). You may use, change and share it for any noncommercial purpose, for example:

- research, experiment and testing for the benefit of public knowledge;
- personal study and hobby projects;
- research and teaching at universities, public research institutes and other public or charitable organizations, funded by the organization itself or by grants.

Paid work is not covered, whoever does it: commissioned or contract research, studies, assessments, consulting or services done for someone else. Research funded by a grant counts as paid work when the funder, or anyone else who pays toward it, gets rights to use the results commercially.

That work, and any other commercial use (for example a company running DGCOM in its operations, products or services), needs a commercial license from the copyright holder. To ask about one, contact Emil Tomson Lindfors through [GitHub](https://github.com/EmilLindfors).

The license text in [LICENSE.md](LICENSE.md) is what applies; this summary does not change it. Versions before 2026-12-03 (up to commit `54050b8`) were published under the MIT license, and copies received under it keep it.

Third-party files keep their own licenses: the viewer's font, Fira Mono, is under the SIL Open Font License 1.1 (`viz/assets/fonts/OFL.txt`). Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).
