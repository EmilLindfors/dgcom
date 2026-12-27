# Real-domain inputs: bathymetry, datum, atmosphere, rivers (P1.6)

### P1.6 Real-domain inputs
- [x] GeoTIFF georeferencing: the tags were looked up as `Tag::Unknown(n)`, which never matches the `tiff` crate's named variants, so every file silently used the bbox hint. `ModelTransformation` was not supported at all. Frøya's bathymetry was misplaced by up to ~20 km. Fixed, with a CRS check (projected/rotated rasters are rejected), `PixelIsPoint`, GDAL no-data and pixel-centre sampling.
- [x] GeoTIFF: L2 projection onto the element nodes instead of point sampling (2026-09-26). The Frøya GeoTIFF has 0.002° pixels (≈ 100 × 230 m), so elements coarser than that alias the bathymetry.
  - `Bathymetry2D::project`: per-element L2 projection onto Q_N (composite Gauss–Legendre quadrature on sub-cells ≤ half the data resolution). It is limited to the element's data range by Zhang–Shu scaling towards the mean, then made continuous by mass-weighted averaging of coincident nodes (`make_continuous`). Exact for Q_N, volume-preserving, bounded, N + 1 for smooth data, and it does not alias (unit tests in `bathymetry_2d.rs`).
  - Continuity is essential. The element projections alone put −18 m and +1…+5 m on one coastal vertex, and that lone deep node jetted at 8–12 m/s.
  - At 1 km it is not better than sampling at Mausund: centred RMSE 3.6 cm against 3.3 cm, with different station nodes (15.1 m and 16.4 m deep). Re-compared 2026-09-27 with interpolated stations: projected is better at 1 km, both at the gauge (4.0 against 4.4 cm centred) and for currents (point samples close sounds between skerries, see P3.1), so the example projects by default (`bed=point` to sample).
  - [x] The projection shrinks a narrow inlet to one deep node among land nodes (Frøya projected at 1 km: B = −9.7 m among +0.5…+3.8 m, η stuck at +1.2 m). `Bathymetry2D::raise_isolated_wet_nodes` raises a wet node whose grid-line neighbours are all dry to the lowest of them (14–21 nodes at Frøya 1 km). It does not help against a cliff (a wet node beside +5 m land, e.g. (−7.9, 4.5) km on the GSHHS-mask bed, 2.16 m/s): only land heights fix those.
- [x] Land/nodata no longer become B = 0: `Bathymetry2D::from_geotiff` is removed. `io::BedRaster` holds the sea bed (dry/no-data pixels at 0) and a land mask rasterised from the coastline on a finer grid (land at `land_elevation`), or a full elevation model (`BedRaster::new`, for a merged DEM). `Bathymetry2D::from_raster`/`select_elements` build the water-only bed.
  - Baking `land_elevation` into the pixels instead (tried first) ramps the bed up to it across a pixel at every coast. At 1 km that closed sounds and cut M2 at Mausund to 0.61 of the gauge's (centred RMSE 15 cm). The coastline must decide land and water point by point, with the sea bed going to 0 at the shore.
  - [ ] The land mask costs ≈ 20 s of setup at Frøya (1.8 M point-in-polygon tests against GSHHS polygons, 4 × 4 cells per pixel): the spatial index below would remove most of it.
- [x] `LandMask2D::from_coastline_and_bathymetry` counted water shallower than `min_depth` as land (the old Frøya run used 5 m, dropping every tidal flat) and used nearest sampling. Deleted 2026-11-05 (no caller). The rest of `LandMask2D` (`from_coastline`, `from_bathymetry`, the queries) has no caller either; TODO P6 has it.
- [x] The Frøya GeoTIFF stores land as 0 and has no land elevations, so there are no intertidal flats: land is a wall at mean sea level (given `LAND_ELEVATION` = 5 m in the example). Real wetting/drying needs a merged DEM for the foreshore.
  - Done 2026-09-26 with Kartverket's national topobathy model: a free WCS (hoydedata.no), fetched by `scripts/kartverket_topobathy.sh` as an EPSG:4326 GeoTIFF and read by `BedRaster::elevation_model`.
    - The service has two levels. Square cells of 42 m and coarser get the 50 m model (land and sea interpolated together); 40 m and finer get the 1 m level, where unsurveyed sea is a flat 0. The script refuses cells under 50 m, and the example rejects a raster that is more than 5 % exact zeros.
    - The 50 m model also has holes marked by an exact 0: a 30 × 30 pixel patch in 320 m of water in the north-west corner, which piled water up to +1.2 m. `BedRaster::fill_holes` interpolates them harmonically.
    - Land above the highest water only makes cliffs in shoreline elements: +30 m beside a −7 m corner drew a film up to η = +12.7 m in the `WetDry` subcells. `BedRaster::clamp_land` caps it at `land_elevation`.
    - With the DEM, a narrow fjord arm through Hitra crosses the southern boundary, 6.4 km from the nearest atlas point. The example turns open faces beyond `ATLAS_COVERAGE` into walls.
    - Frøya, 1 km, 3 days (hours 24–72 at Mausund against the gauge's prediction): centred RMSE 4.1 cm (old builder) → 3.2 cm (DEM, point) / 3.1 cm (DEM, projected). Max |u| at 24/48/72 h: 2.08/1.40/2.16 → 1.43/0.89/1.33 m/s. The cliff node at (−7.9, 4.5) km is gone.
  - [x] **The bed at the coastline mesh's walls** (2026-10-05; the viewer's "teeth under the islands", F.3). Along the walls of `data/froya_coast.msh` the bed swings node to node from +5 m (the land cap) to tens of metres deep. Measured on the 15-day run's bed against the elevation model (capped at 5 m like the model), with `uv run` scripts in the session scratchpad:
    - Mostly the elevation model's own coast. The walls are the 0 m contour opened by `min_land` (an opening lies inside the land), simplified and resampled at ≈ 100 m faces, so two thirds of the 9.8k wall nodes stand on land (model median +1.5 m, the elevation model +2 m there). 10 % are deeper than 10 m, where the elevation model has 8 %: steep coast, with land within 100 m of the deep wall nodes (median +15 m).
    - The projection adds a small deep bias at walls, where no neighbour averages its one-sided error (model − elevation model's 25 m mean: median −0.2 m, 10th percentile −2.8 m, 1st −12 m, against −1.0 / −4.4 m at interior faces). Not worth a constrained projection for now.
    - What mattered numerically: 1016 of 12,101 elements are partly dry at mean sea level only because their wall nodes stand on that strip of land. Each carries the `WetDry` subcells and, in 3D, no baroclinic pressure (the shore band).
    - **`Bathymetry2D::lower_wall_land`, `froya_real_data wall_land=lower`** (off by default). In elements that are wet off their walls below the lowest water (`WALL_LOW_WATER`, −2 m: Mausund's chart datum is MSL − 1.43 m), wall nodes on land take the bed of their inward neighbour. A node shared with a shore the mesh resolves stays. Gate: `test_lower_wall_land`.
      - First tried at 0 m: on Mausund it opened a flat 0.2–3 m deep at (10.8, 7.9) km (+3–4 m wall nodes to −0.5 m), and its current rose from 2.4 to 3.0 m/s; a lowered corner also stood as a deep node in a shore element. Both are why the rule now takes the lowest water and the shore rule.
      - Mausund, 3 days (hours 24–72, `tide_transport=3 lts=8`): 51 elements lowered (59 nodes, by up to 73 m, 0.0008 km³ added), 1149 → 1122 shoreline elements. The gauge is unchanged to the printed digits (centred 4.1 / 6.3 cm, M2 1.014×, −8.7°), and so is the largest speed (2.61 m/s). 8744 → 7376 steps (mean dt 29.6 → 35.1 s), 567 → 517 s wall.
      - Frøya, 2 model hours (`lts=8`): 603 elements lowered (745 nodes, by up to 97 m, 0.014 km³), 4655 → 4277 shoreline elements; 336 → 319 steps, 73.3 → 71.9 s. Lake at rest 4.6e-11 m/s.
      - [ ] The case for it is 3D: 378 fewer shore elements without baroclinic pressure on the coastline mesh. Measure it there (the stratified rest and a tide with `levels=20 slopes3d=on`) before making it the default; then also in `viz/src/scenario.rs`, which builds the bed as the example does.
    - [ ] The generator could put the walls in the water instead (`scripts/gmsh_coastline_mesh.py`: dilate the opened land back by the simplification tolerance, or take the coast from the projected bed's 0 contour), which would also leave the wall nodes on their real coast. The opening's "never close a sound" rule must hold.

  - [x] Vertical datum of the sea part. Land heights are NN2000, which is 8 cm above mean sea level at Mausund (tide API: chart datum 0, mean sea level +1.433 m, NN2000 +1.515 m). A seamless model should hold depths in NN2000 too, but the service does not document it. A comparison with the chart-datum `bathymetry50m` WCS failed: that layer is empty over most of the domain. If the sea part were in chart datum, depths would be 1.43 m too shallow at Mausund. Check against the chart-datum depth points (WFS `wfs.dybdedata`) in a surveyed shallow area, and add the 8 cm NN2000 → mean sea level offset if it matters.
    - **Answered 2026-11-15: the sea part is in chart datum (LAT), so the model's sea is 1.43 m too shallow at Mausund and 1.69 m at Bodø.** The chart's depth points (WFS `wfs.dybdedata`, `app:Dybdepunkt`, chart datum, 5,860 in the Frøya box and 85,523 in Bodø's) against `data/{froya,bodo}_topobathy.tif` sampled bilinearly at them, as raster elevation + chart depth (0 if the raster is in chart datum, −1.5 at Mausund and −1.8 at Bodø if in NN2000). Over all points the medians scatter from −1.4 to +1.8 m and grow with the depth: a chart's soundings are selected (least depths on shoals, spot depths in basins) where the 50 m model is a smoothed surface. Where the bed is flat (the 4 × 4 pixels around a point within 4 m of each other) the two agree to centimetres: Frøya 50–200 m +0.00 m (n 163, quartiles −0.06, +0.04), 20–50 m −0.00 (n 15); Bodø 0–5 m +0.00 (n 11 within 1 m), 20–50 m +0.07 (n 146), 50–200 m +0.02 (n 159, quartiles −0.19, +0.17). Mean sea level above chart datum (Kartverket's tide API, `locationlevels`): Mausund 1.434 m, Bodø 1.688 m (NN2000 1.515 and 1.815). Script: `uv run scripts/topobathy_datum_check.py <raster> <cache dir> <bbox>` (the WFS paged 5,000 points at a time, the raster sampled bilinearly).
    - **What it moves:** every `kind = "topobathy"` bed's water by 1.4–1.7 m: 7–14 % of the depth at 10–20 m, the wet/dry line by that much in height (land between chart datum and mean sea level is a tidal flat in the model that is under water at all but the lowest tides), and the 3D bed's shore levels, which were taken from the same chart datum (`pond_low_water_m` −1.43). The scored runs, the 15-day P3.4 runs and every Frøya/Bodø figure in these notes are on the shallow bed.
    - **The key, 2026-11-15:** `[bathymetry.raster] sea_datum_m` (default 0) lowers a topobathy raster's sea part by that offset, `b + max(b, −offset)` for `b < 0`: the full offset below `offset` m of chart depth and half over the shallower band, so the raster's 0 m line stays and the bed has no step at it (`BedRaster::lower_sea_to_mean_sea_level`; gates `the_sea_part_is_lowered_to_mean_sea_level`, `a_topobathy_sea_in_chart_datum_is_lowered_to_mean_sea_level`: the bay's deep bed 1.5 m lower, 72 elements kept against 64 since shore elements mix their pixels, the bay at rest). One constant per case; a field along the coast is the next step (below).
    - **Measured on the scored day and set in Frøya's cases (2026-12-25).** `cases/froya/scored_2026-06-12.toml` as shipped (2D, 24 h) without the offset and with `sea_datum_m = 1.434`, both on the shore fixes of the same day (`notes/2d-numerics.md`, "Films that do not run off, and nodes that do not flood"). The M2 currents are the semi-major axes over hours 4–24 at 2,441 NorKyst points (`scripts/norkyst_current_comparison.py`):

      | | as it was | `sea_datum_m = 1.434` |
      |---|---|---|
      | Mausund, observations: centred RMSE, bias | 4.24, +7.2 cm | 4.16, +7.4 cm |
      | Mausund, tidal prediction: centred RMSE | 4.75 cm | 4.53 cm |
      | M2 current, model over NorKyst, median (quartiles) | 0.97 (0.75, 1.19) | 0.98 (0.78, 1.18) |
      | ... RMS difference | 6.1 cm/s | 5.2 cm/s |
      | ... 3–30 m deep in NorKyst (115 points): median, RMS | 0.83, 7.7 cm/s | 0.95, 7.4 cm/s |
      | ... 30–60 m (650) | 1.03, 10.2 cm/s | 1.07, 8.5 cm/s |
      | ... 60–120 m (622) | 1.03, 4.3 cm/s | 1.03, 3.7 cm/s |
      | ... 120–400 m (1056) | 0.93, 2.0 cm/s | 0.93, 2.0 cm/s |
      | ... within 3 km of Mausund (30): median | 1.06 | 1.23 |
      | M2 transport over NorKyst's, 3–30 m | 0.54 | 0.78 |

      The sounds between the islands open: the shallow water carries half as much again. Mausund's own surroundings go the other way (30 points in water of which the model has 0.88 of NorKyst's depth); the farms there have measured currents (P3.1), an 800 m model is no judge of a sound. All eight Frøya cases that lacked it have it now, the pen box's and its parents' had it, and Kattholmen's 2D farm case was missed (below). A restart or a patch's `whole_run` from before is of another bed (`restart.changes = ["bathymetry"]`).
    - **Measured on Bodø's scored day and set in its cases (2026-12-26).** `cases/bodo/scored_2026-06-12.toml` (2D, 24 h) as it was scored in November, its sea in chart datum, with Frøya's tidal range for the 3D bed (−1.43 to +2 m) and Frøya's f-plane (1.31e-4); and with its own (`sea_datum` 1.688 m, −1.69 to +2 m, the beta plane at 67.3°N, f = 1.345e-4). The first on the kernel of 2026-12-25, the second on that of 2026-12-26 (`notes/2d-numerics.md`, "A pit on an element's face", which its deeper bed brought out):

      | | as scored | its own |
      |---|---|---|
      | Bodø, observations: centred RMSE, bias | 3.0, +6.0 cm | 3.0, +6.1 cm |
      | Bodø, tidal prediction: centred RMSE | 3.4 cm | 3.4 cm |
      | the run against the parent as forced | 0.5 cm | 0.5 cm |
      | M2 current, model over NorKyst, median (quartiles), 1,786 points | 0.94 (0.80, 1.13) | 0.94 (0.79, 1.12) |
      | ... RMS difference | 1.98 cm/s | 1.96 cm/s |
      | ... 30–60 m deep in NorKyst (50): median, RMS; transport over NorKyst's | 0.95, 3.8 cm/s; 0.66 | 0.93, 3.6 cm/s; 0.70 |
      | ... 60–120 m (460) | 1.00, 2.8 cm/s; 0.94 | 0.99, 2.7 cm/s; 0.93 |
      | ... 120–400 m (1271) | 0.94, 1.5 cm/s; 0.98 | 0.93, 1.5 cm/s; 0.98 |
      | largest current of the hourly frames, over 0.1 m deep | 0.61 m/s | 0.55 m/s |

      Little moves: Bodø's water is deep where NorKyst has points to compare (1,731 of 1,786 over 60 m), and the gauge takes the boundary's tide. All five Bodø cases have the datum since 2026-12-25 (`case.toml` and `nested.toml` the beta plane before). The 3D scored day and the fifteen days have not been run with these settings.
    - **The key must be stated (2026-12-25).** `sea_datum` replaces `sea_datum_m`, which was 0 where a case left it out. A `"topobathy"` raster is refused without it: `"mean_sea_level"` (GEBCO, Chiloé's), `"lowest_water"` (the case's `water_levels_m`, else the tide's at its boundaries, the amplitudes summed: 1.41 m at Frøya and 1.81 m at Bodø for benchmarks of 1.434 and 1.688) or `{ below_mean_m = … }`. The first thing it refused was `cases/froya/kattholmen_farm.toml`, which every farm wake and drag in `notes/farm.md` before December came from: on the raster's bed in chart datum, and on a mesh with open water in place of the island 100 m west of the frame. It has the pen box's parent's mesh, soundings and lidar coast now. Gate: `a_topobathy_sea_in_chart_datum_is_lowered_to_mean_sea_level`.
    - **One offset per case is enough (2026-12-26; was TODO P1.6's field along the coast, dropped).** The lowest water in 18.7 years of half-hourly tide from each point of the cases' NorKyst atlases (17 constituents, nodal factors, no seasonal terms), below its mean level: 1.18–1.36 m over the 187 points round Frøya's box (the open sea in the north-west to Trondheimsleia in the south-east), 1.51–1.56 m over Bodø's 131. A field would move the bed by 9 and 3 cm at most from one offset in the middle, where the elevation model is metres off (median 6 m at Frøya's farms). The amplitudes summed (`"lowest_water"`) are 0.10–0.11 m more than that lowest water, and the benchmarks (1.43, 1.69 m) 0.1–0.2 m more, most likely for the year's cycle in them: so a coast without a benchmark is within some 0.1 m by `sea_datum = "lowest_water"`. A domain hundreds of kilometres long would need the field.
    - **The first fix, not needed for a box (was TODO P1.6):** lower the sea part by mean sea level − chart datum. Chart datum is LAT in Norway, which a case's tidal atlas gives as `TidalAtlas::largest_amplitude_sum` (1.40 m at Mausund against Kartverket's 1.434), so the offset can vary along the coast without a separation grid and holds on any coast whose chart datum is LAT. For Norway Kartverket publishes the field itself: "NN2000 over sjøkartnull" (data.norge.no, made from HREF2025A and the chart-datum model over the ellipsoid, the coast as far out as HREF reaches; marked work in progress, its uncertainty not yet estimated) and "Middelvann over NN2000"; their difference is mean sea level above chart datum (Mausund 1.515 − 0.081 = 1.434 m). A case could take that grid where it has it and the atlas's LAT elsewhere. Open: the intertidal band, where the raster's sea and land parts meet (drying heights above chart datum against land heights in NN2000), which a constant shift below 0 m gets wrong; how Kartverket merges the two is not documented.
  - [ ] Farm scale: the 1 m level (land lidar plus surveyed depth projects) over the 50 m model where it has data, telling the flat-0 fill apart from real 0 m land (e.g. by the surveyed-project coverage layer, "Dybdedata - dekning"). One request is at most 3840 × 2160 pixels, so tile it. The viewer layers it already (F.3, `--terrain coarse.tif,fine.tif`, 2026-10-05), and `scripts/kartverket_topobathy.sh` fetches it for cells ≤ 40 m. Around Kattholmen it has no sea data to speak of (0.04 % surveyed, all shallower than 0.75 m): the farm-scale bed has to come from elsewhere there (the chart-datum depth points, WFS `wfs.dybdedata`, or a site survey).
    - **A source at every farm (2026-11-15):** the MOM-B environmental surveys in Fiskeridirektoratet's report register (`api.fiskeridir.no/envreportreg-public/api/v2/report/search?siteNumber=…`, then `/api/v2/report/{id}`: `measurements[]` with `longitudeDecimal`, `latitudeDecimal`, `depthMeters`). Kattholmen's 14 stations of 2026-04-21 read 24–65 m against 8.5–45 m on the 50 m topobathy (with the chart-datum offset), 10–35 m deeper at every one (`notes/farm.md`, the cage check). The chart's soundings are 340–460 m from the frame, so the raster's sea there is an interpolation. The depths are as sounded at the station, the tide not taken off (±1.4 m at Mausund, small beside these errors). TODO P1.6.
    - **Every farm in both boxes (2026-11-15, `uv run scripts/farm_survey_depths.py`):** the register's sites by municipality, each one's latest MOM-B survey, its stations against the raster with the chart-datum offset (1.434 m Frøya, 1.688 m Bodø). Measured minus raster:

      | box | sites | stations | median | quartiles | 10–90 % | raster > 5 m too shallow |
      |---|---|---|---|---|---|---|
      | Frøya | 41 of 62 | 659 | +5.1 m | −3.5, +15.9 | −13.6, +24.9 | 50 % of stations |
      | Bodø | 15 of 22 | 199 | −1.2 m | −6.3, +2.3 | −18.0, +13.3 | 20 % |

      Frøya's farms sit on a bed biased shallow by 5 m and wrong by ±10–20 m, Bodø's on a fair one: the chart has 5,860 soundings in the Frøya box and 85,523 in Bodø's, so Frøya's sea is mostly interpolated. The worst Frøya sites are Langskjæra (20559, +39.6 m median), Rauodden (12406, +28.0) and Kattholmen (14042, +24.2); some are deeper in the raster (Espnestaren −24.3, Tennøya −17.6). Part of any one station's difference is a 50 m grid on a steep slope and the station's position, so the per-site medians, not single stations, are the measure. Stations are placed under and around the cages, where the farms chose deep water.
    - **Into the bed: `[bathymetry.raster.soundings]` (2026-11-16).** The stations correct the raster's sea near them by simple kriging of their residuals (measured bed less the raster's), a zero-mean field, so the raster stands beyond their reach (`io::soundings`, `BedRaster::correct_to_soundings`). How far a residual reaches was measured first, on the empirical semivariogram of the stations' residuals (m², Frøya's 654 and Bodø's 198, the typos below dropped):

      | lag (m) | 0–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 | > 3200 |
      |---|---|---|---|---|---|---|---|---|
      | Frøya | 10.5 | 23 | 42 | 96 | 181 | 322 | 258 | 371 |
      | Bodø | 49 (2 pairs) | 27 | 48 | 96 | 137 | 122 | 54 | 210 |

      Nearly linear from a small nugget to the sill, levelled off by about 800 m at Frøya (400–800 at Bodø): the spherical covariance, whose range `range_m` (800) is where a residual stops mattering, its correction exactly 0 beyond it with no taper to choose. *(Too long; 250 m since 2026-12-26, below.)* The nugget, 10.5 m² at Frøya's stations under 25 m apart, is a station's own error (position, the tide when sounded, the slope inside a pixel): `noise_m` 3. The field's variance is the stations' mean square residual less the noise's. The system split until 2026-12-26 into one Cholesky solve per cluster of stations within the range of each other (a farm's stations); conjugate gradients on the sparse matrix since. A sea pixel never rises above 1 m below mean sea level (or its own depth if shallower), so a correction never moves the coast; the log counts the pixels it holds. Log-ratios (measured/raster depth) were weighed and rejected: they keep the coast by themselves but blow up where the raster has 1.4–3 m at a station measured at 26–55 m (Rauodden, Svellungen, Langholmen).
      - **Typos in the register.** Six stations lie 5.7–49 km from their site's others (Rataren 28636 at 8.05918° E for 8.5…, 40 m where the raster has 240; two of Ruggstein 37197 at 63.718° N for 63.768, 38–42 m on 132–134; Aursøysva, Lille Torsøy on land, Hestholmen N at Bodø), where the farms' stations lie within 875 m of their site's median position: `scripts/farm_survey_depths.py` drops a station more than 2 km from it and names it. With Rataren's in, one pixel was lifted 190 m. It writes `soundings.csv`, the case's file (`data/froya_farm_soundings.csv`, `data/bodo_farm_soundings.csv`).
      - **Frøya's rebuilt (2026-12-15).** `data/froya_farm_soundings.csv` was gone from the laptop; `uv run scripts/farm_survey_depths.py data/froya_topobathy.tif output/farm_depths_froya 8.0,63.6,9.2,64.0 1.434 5014 5056 1573 5055 5057` now gives 670 stations at 42 sites (the register has more surveys than on 2026-11-15, Olausskjæret's of 2025-12-17 among them), measured less raster a median +5.6 m (quartiles −3.3, +16.6), the raster more than 5 m too shallow at 51 %. `data/froya_farm_soundings_moorings.csv` adds Olausskjæret's three current moorings (61, 66, 64 m; `notes/validation.md` P3.1), where the raster has 46, 12 and 34 m.
      - **What it does** (`dgcom check`/`mesh` with `sea_datum_m` and `range_m = 800`, `noise_m = 3`): the measured less the raster's depth at the stations, median (quartiles), before → after: Frøya box +5.5 m (−3.4, +16.1) → +0.1 (−0.9, +1.3), 39,658 pixels moved, 772 held; Bodø −1.2 (−5.3, +2.6) → 0.0 (−1.1, +1.4), 12,863 moved; Mausund box (Kattholmen's crop, 292 stations of 14 farms) +9.4 (+2.9, +19.7) → +0.2 (−0.8, +1.4). At the mesh's nodes under Kattholmen's frame (after the projection and the 3D bed's smoothing), the 14 stations' depth against the nearest node: 26.6 m RMS too shallow (median +24.0) as shipped, 25.3 with the datum, **2.0 m RMS (median +0.4, −5.6 to +3.5)** with the soundings; the model's depths there go from 8.7–45 m to 27–64.5 m. The deeper bed costs 8 % more element evaluations at rest (coarse step 14.36 → 14.17 s). (Until 2026-12-26 only the Kattholmen cases stated it.)
      - **The reach was too long, and the mooring lines measure the slopes (2026-12-26; was Parked, 2026-12-03).** The installation certificates (NYTEK's current format) give the depth at the bottom end of each mooring line, an anchor or a bolt in the rock. That is 1,026 depths in the Frøya box and 456 in Bodø's (median 23 and 32 m, on the slopes round the farms), beside 683 and 198 survey stations (52 and 72 m, under and beside the cages). They are not quality controlled, but independent: within 25 m of a station the two kinds' residuals differ by 2–3 m, within 50 m by 6 m.
        - **What they showed.** With the surveys alone and `range_m = 800` the bed at the lines was worse than the raster's own. A survey's residual is right for the deep water it was taken in and wrong for the slope beside it. The 800 m came from the surveys' semivariogram, all of one kind of place; between surveys and lines it is at its sill by 100 m (Frøya, m²: 4 at 0–25 m, 20 at 25–50, 260 at 50–100, 222 at 100–150, 160 at 150–200). `scripts/farm_survey_depths.py` prints that table for any coast.
        - **Each kind predicted from the other alone**, Frøya, median error's size and RMS (m, clipped at 60):

          | | raster | 250 m | 800 m |
          |---|---|---|---|
          | lines under 100 m from a survey (122) | 9.4, 17.0 | 7.5, 14.9 | 11.7, 16.8 |
          | lines 100–200 m (439) | 7.0, 15.0 | 6.5, 14.7 | 10.3, 17.6 |
          | lines 200–400 m (337) | 9.9, 17.9 | 9.9, 17.9 | 8.6, 16.9 |
          | surveys under 50 m from a line (25) | 8.1, 11.1 | 3.7, 8.2 | 3.3, 8.6 |
          | surveys 50–100 m (106) | 10.3, 15.4 | 10.7, 14.0 | 12.1, 15.0 |
          | surveys 100–200 m (206) | 10.8, 19.2 | 10.9, 19.0 | 12.6, 19.5 |

        - **Both kinds together, 250 m, held out by 50 m cells in eight parts** (median error's size, RMS): Frøya's surveys 10.1, 16.9 → 2.8, 6.5 m, bolts 7.8, 13.9 → 4.0, 8.8, anchors 8.7, 18.8 → 4.1, 11.8; Bodø's 3.9, 14.3 → 3.1, 8.0, 4.5, 13.7 → 2.8, 10.1 and 3.8, 9.6 → 3.1, 5.5. With the surveys alone at 800 m, as the cases had it for a day, Frøya's bolts were at 10.1, 16.3 and its anchors at 9.4, 17.9. A cell's neighbours come from the same certificate, so an error common to one does not show here.
        - **Now:** `farm_survey_depths.py` writes both (a column `kind`; certificates with the lines' ends swapped are turned, as `fiskeridir_site.sh` does), all Frøya cases have `range_m = 250`, and Bodø's five have the soundings too. Kattholmen's own certificate has no depths. Its bed under the frame moves by 1–2 m at the stations (quartiles 40, 54, 60 → 38, 52, 59 m), and within 300 m of the site's position, by the island, it is 6–11 m shallower in the median, back to the raster's.
      - **The sea chart's contours, along the whole coast (2026-12-26).** Beyond 250 m of a farm the bed was still the elevation model's, 8–10 m off in the median at Frøya's farms. The public chart (WFS `wfs.dybdedata`) has more than the soundings the datum was found with: 12,310 depth contours in the Frøya box and 8,453 in Bodø's, and 10,577 and 6,794 shoals with their least depth.
        - **Frøya's elevation model does not follow the chart's contours.** Chart depth less the model's, both in chart datum, within 2 km of a farm (median, median size, RMS):

          | | Frøya | Bodø |
          |---|---|---|
          | soundings | +1.3, 1.5, 2.6 m | +0.1, 1.7, 3.6 m |
          | shoals | −0.8, 1.0, 2.3 | −4.4, 4.4, 6.5 |
          | 10 m contour | +3.8, 6.4, 11.7 | −1.5, 2.0, 5.8 |
          | 20 m contour | +7.3, 10.2, 13.8 | −0.5, 2.0, 4.9 |
          | 50 m contour | +12.4, 15.4, 21.1 | +0.5, 2.2, 5.0 |
          | 100 m contour | +13.7, 16.5, 26.9 | +1.8, 3.9, 9.2 |

          It holds the soundings and shoals and is something else between them, too shallow where they are far apart. Bodø's box has fifteen times the soundings, and its model follows the contours.
        - **The farms' own depths side with the contours.** The model corrected by the chart alone, at the farms' depths, none of which it was given (250 m, noise 3 m, one point of a kind per 50 m; median size of the error, RMS clipped at 60 m):

          | | surveys | anchors | bolts |
          |---|---|---|---|
          | Frøya (682, 435, 577): elevation model | 10.1, 16.9 | 8.7, 19.2 | 8.6, 15.2 |
          | ... with the contours | 5.2, 8.9 | 5.0, 11.4 | 3.7, 7.7 |
          | ... with the soundings, or the shoals, alone | 10.1, 16.9 | 8.9, 19.2 | 8.9, 15.3 |
          | ... with all three | 4.6, 8.5 | 4.6, 11.0 | 3.6, 7.5 |
          | Bodø (198, 226, 215): elevation model | 3.9, 14.2 | 3.8, 10.5 | 4.9, 18.1 |
          | ... with all three | 3.3, 12.3 | 3.3, 10.2 | 3.9, 18.1 |
          | the farms' depths alone, held out in eight parts: Frøya | 3.0, 6.4 | 3.9, 11.7 | 4.5, 9.2 |
          | ... with the chart's: Frøya | 2.9, 5.6 | 2.9, 8.6 | 3.2, 6.9 |
          | ... alone: Bodø | 2.8, 8.9 | 2.9, 7.2 | 3.4, 13.4 |
          | ... with the chart's: Bodø | 2.6, 8.8 | 2.8, 6.8 | 3.2, 14.4 |

          The reach hardly matters where the points lie this close (150 to 600 m: 5.0–5.8, 4.6–5.2, 3.6–3.7 m with the contours), nor does the noise (1 to 6 m), so the farms' 250 m and 3 m serve both. One point per 100 m instead of 50 costs a metre (5.2, 5.8, 4.7).
        - **What it took.** `scripts/chart_soundings.py` writes the chart as a soundings file (193,683 points at Frøya, 240,711 at Bodø), and `[bathymetry.raster.soundings] files` takes a list. The points are one connected net, where the kriging's dense Cholesky factor per cluster would have had 200,000 rows: `SimpleKriging` now solves the sparse system by conjugate gradients (gates `a_net_of_contours_is_solved`, `the_correlations_are_symmetric_and_reach_the_next_cell`).
          `dgcom check` of Frøya's scored case takes 9.3 s with 195,392 points and 9.5 with the farms' 1,709 (four other runs on the machine).
        - **What moves.** Frøya: 586,812 pixels, at the points +5.1 m deeper in the median (quartiles −1.1, +11.7) before and +0.2 (−0.9, +1.3) after, field σ 16.7 m; 877 points on the raster's land dropped, 5,913 pixels held 1 m below mean sea level. Bodø: 552,197 pixels, +0.3 m (−2.2, +3.3) before and +0.1 (−1.0, +1.2) after, σ 9.7 m. The largest changes (to 192 m) are walls, where the chart's 100 and 200 m contours run side by side and the model slopes gently between soundings; 1 % of Frøya's points are more than 60 m off the model, and their neighbours agree with them.
        - **A third witness: NorKyst's own bed.** The mesh's mean depth within 400 m of a NorKyst point over NorKyst's depth there, median (quartiles):

          | NorKyst's depth | Frøya, farms' depths only | Frøya, chart too | Bodø, neither | Bodø, both |
          |---|---|---|---|---|
          | 3–30 m (115, 5) | 0.83 (0.63, 1.06) | 0.94 (0.77, 1.13) | 0.82 (0.77, 0.93) | 0.78 (0.75, 0.93) |
          | 30–60 m (650, 50) | 0.86 (0.72, 1.06) | 0.93 (0.80, 1.15) | 0.80 (0.58, 0.96) | 0.81 (0.59, 0.97) |
          | 60–120 m (622, 461) | 0.93 (0.81, 1.07) | 0.97 (0.86, 1.12) | 0.96 (0.77, 1.10) | 0.96 (0.78, 1.12) |
          | 120–400 m (1056, 1271) | 1.00 (0.94, 1.04) | 1.00 (0.94, 1.04) | 1.04 (0.96, 1.19) | 1.05 (0.97, 1.20) |

          Its bed is an 800 m smoothing, and what it was made from is not known here (it may hold the same chart), so this is agreement, not proof.
        - **The scored 2D days on it (2026-12-26).** `scored_2026-06-12.toml`, 24 h; Frøya against the farms' depths alone (250 m), Bodø against the raster on its datum:

          | | Frøya, before | Frøya, chart | Bodø, before | Bodø, chart |
          |---|---|---|---|---|
          | gauge, observations: centred RMSE, bias | 4.15, +7.4 cm | 4.02, +7.4 cm | 2.97, +6.1 cm | 2.89, +6.0 cm |
          | gauge, tidal prediction: centred RMSE | 4.53 cm | 4.54 cm | 3.44 cm | 3.37 cm |
          | M2 current over NorKyst's, median (quartiles) | 0.98 (0.78, 1.18) | 0.97 (0.77, 1.16) | 0.94 (0.79, 1.12) | 0.94 (0.79, 1.10) |
          | ... RMS from it | 5.19 cm/s | 5.12 cm/s | 1.96 cm/s | 1.95 cm/s |
          | ... 3–30 m deep in NorKyst: RMS, transport over NorKyst's | 7.35 cm/s, 0.78 | 7.07 cm/s, 0.90 | (5 points) | |
          | ... 30–60 m | 8.51 cm/s, 0.95 | 8.36 cm/s, 0.95 | 3.62 cm/s, 0.70 | 3.61 cm/s, 0.70 |

          The currents' scores move by less than their chance (paired at the 2,443 common points, resampled in 5 km blocks: Frøya's mean square −0.74 cm²/s², 95 % −4.3 to +3.0). Only the transport in under 30 m is nearer NorKyst's beyond it (mean |ln ratio| −0.19, −0.35 to −0.08), and that is mostly the depth.
        - **A farm's current is another one on it, and that is the bed (2026-12-26).** The day's mean speed (hours 4–24) at Frøya's 43 farms, the farms' depths alone → the chart too: 20 % apart in the median, over 10 % at 27 and over 25 % at 19; the vectors 0.72 of the mean speed apart (RMS). The mean over the farms does not move (ln ratio 0.01 ± 0.09), and a farm's change does not follow its own depth's (r = −0.1): eddies and jets lie elsewhere. Bodø's 15: 5 % in the median.
          It is not chance. The same day at another Courant number (`numerics.cfl = 1.25`, so other elements on other time levels) stays 0.1–2 µm/s away in the median and 0.05 mm/s in the RMS for all 24 h and never grows, so at 380 m the flow does not forget its start; and the change is the same in the day's two halves (r = 0.85 between the farms' log ratios of hours 4–14 and 14–24). On Kattholmen's 18 m elements runs do part (`notes/farm.md`). So one day compares two beds at 380 m, and what limits a farm's current there is the bed, until a measured one says more (P3.1).
        - **The mesh's bed at the farms is not the raster's (2026-12-26).** Measured less the bed the run steps on (the element's polynomial at the point; median, median size, RMS clipped at 60 m), both beds from the same corrected raster:

          | | surveys | anchors | bolts |
          |---|---|---|---|
          | Frøya (682, 433, 582), as run | +13.3, 16.4, 24.9 | −1.1, 13.9, 25.4 | −11.1, 12.2, 17.5 |
          | ... without `slopes_3d` | +5.2, 6.8, 13.8 | −1.2, 6.0, 19.1 | −2.9, 5.1, 9.6 |
          | Bodø (198, 223, 218), as run | +3.4, 13.7, 23.0 | −0.9, 13.1, 23.3 | −43.4, 43.4, 44.2 |
          | ... without `slopes_3d` | −0.6, 3.4, 7.9 | +1.3, 2.7, 6.5 | −3.8, 4.8, 14.4 |

          The 3D model's slope bound (r_x0 ≤ 0.15, volume kept) does most of it: farms stand on slopes, in 57 m of water in the mean over Frøya's 43, where the smoothed bed has 45 (53 without it). The rest is the mesh (elements of 380 m there, 250 at Bodø). The scored 2D cases, and Kattholmen's, carry that bed to share it with their 3D runs. Under Kattholmen, on 18 m elements, the smoothed bed is 1.9 m off (14 stations), so its own runs stand; over all 19 farms of its box (290 stations) it is 13.7.
          A run logs both since (`io::BedAtSoundings`): `the raster on the mesh at <file>` and `the run's bed at <file>`, so a bed that has left its soundings says so at the start. At the chart's points (median size): Frøya 5.1 m as the raster lies on the mesh and 17.3 as run (the bed 11.1 too deep in the median), Bodø 5.6 and 34.4 (21.2 too deep).
        - **The slope bound costs the farms' currents more than any depth we corrected (2D, 2026-12-26).** The scored 2D days on the chart's raster again, with the bound (as the cases have it) and without (`slopes_3d.r_max = 0.99`: no node smoothed, cliffs and ponds treated; `slopes_3d = false` is the same within 0.6 cm²/s² and 3 % at the farms). The judge is dgcom itself on Frøya's mesh with every element split in four (46,630 elements of about 190 m, the same shores, forcing and raster, no bound, 17 h, 1.5 h on 4 cores), over hours 4 to 16:

          | against the finer run, Frøya | with the bound | without |
          |---|---|---|
          | currents off, 1.5 km blocks (723) | 36 % | 19 % |
          | ... 0–30, 30–60, 60–120, 120–500 m deep | 70, 48, 39, 12 % | 37, 25, 21, 7 % |
          | transports off | 26 % | 21 % |
          | ... 0–30, 30–60, 60–120, 120–500 m deep | 171, 71, 44, 21 % | 39, 30, 33, 20 % |
          | 43 farms: mean speed over the finer run's, median (quartiles) | 1.42 (0.97, 2.26) | 0.95 (0.62, 1.09) |
          | ... transport over the finer run's | 1.28 (0.82, 1.65) | 0.87 (0.63, 1.15) |
          | ... depth over the finer run's | 0.75 (0.64, 0.96) | 0.99 (0.86, 1.01) |
          | ... speed off by a factor of (median, RMS of ln) | 1.6, 2.1 | 1.2, 1.6 |

          So the farms' excess on the bound's bed is half depth and half transport. Without the bound a single farm is still off by a factor of 1.6 (RMS) at 380 m: that is the mesh's. The bound's effect is the same way at Bodø's farms, less of it: without it the 15 farms' median speed falls from 0.023 to 0.015 m/s (ratio 0.87, over 10 % at 10), Frøya's from 0.093 to 0.065 (ratio 0.63, over 10 % at 38 of 43).
          Neither judge we scored by until now sees this. The gauges do not (centred RMSE against the observations, with and without: Mausund 4.02 and 3.99 cm, Bodø 2.89 and 2.96). NorKyst's M2 current prefers the bound (RMS 5.1 cm/s with, 7.7 without; Bodø 1.95 and 3.66), but it prefers it to the finer run too (hours 4 to 17, 2,430 points: 6.7 with, 10.0 without, 10.3 the finer run): its own bed is smooth, on 800 m cells, and carries more water over 30–60 m than the raster's does (depth over NorKyst's 0.95 with, 0.76 without, 0.75 finer). **So a score against NorKyst cannot choose a bed, nor a mesh, where it is under about 100 m deep.** September's verdict on the unsmoothed bed (`notes/validation.md`, P3.1: 0.02 for 0.19 m/s at the NorKyst point) was that judge's, on the raster in chart datum.
          **The same day in 3D (2026-12-27; `shallow_lines`, 20 levels, 17 h, the same judge over the same hours).** On the bound's bed, and with the flow on the bed as it is and the bound for the layers alone (#335's `slopes_3d.layers_only`, merged in a local copy):

          | against the finer 2D run, Frøya | one bed, with the bound | two beds, the layers' speeds | two beds, the flow's transport over its own bed |
          |---|---|---|---|
          | currents off, 1.5 km blocks | 45 % | 36 % | 34 % |
          | transports off; in 0–30 m | 35 %; 190 % | 30 %; 49 % | the same |
          | 43 farms: mean speed over the finer run's, median (quartiles) | 1.19 (0.76, 1.86) | 0.92 (0.61, 1.33) | 0.74 (0.54, 1.09) |
          | ... correlation of ln speed over the farms | 0.69 | 0.74 | 0.76 |
          | Mausund's η against the tidal prediction, centred RMSE | 4.6 cm | 4.3 cm | |

          Two beds take the bound's false transport out of the shallow water in 3D as they do in 2D. The layers still lie in the bound's column (37 m for 53 m at the median farm), so their speed is the transport over a shallower water: 0.92 is 0.74 with that error on top, not a better current.
          What a finer run cannot say is whether the raster is right; its depths at the farms are measured, and the currents need P3.1.
          What follows: a 2D run should not carry the bound. `slopes_3d.r_max = 0.99` does it today; `slopes_3d.layers_only` (PR #335, merged 2026-12-27) is the clean way, one key for a 2D run and the 3D run that shares its case (the flow on the bed as projected, the σ-layers on the bounded one). The cases are left as they are for now (`TODO.md`, P1.6). On Frøya's 500 m box a 2D run of such a case is 6.6 m off the farms' depths in the median, the bounded bed 15.0 (`notes/geometry-mesh.md`, "Two beds").
        - **What is not known:** the chart's own error away from the farms, whose depths are mostly under 100 m.
      - **Stated in Frøya's cases (2026-12-26).** `cases/froya/scored_2026-06-12.toml` on 12 June 2026 (2D, 24 h, the kernel of 2026-12-25) with the 682 stations and without, both on the datum:

        | | datum | datum and soundings |
        |---|---|---|
        | Mausund, observations: centred RMSE, bias | 4.16, +7.4 cm | 4.14, +7.4 cm |
        | Mausund, tidal prediction: centred RMSE | 4.53 cm | 4.54 cm |
        | M2 current, model over NorKyst, median (quartiles), 2,443 points | 0.98 (0.78, 1.18) | 0.98 (0.78, 1.19) |
        | ... RMS difference | 5.2 cm/s | 5.3 cm/s |
        | ... 3–30 m deep in NorKyst (115): median, RMS | 0.95, 7.4 cm/s | 0.93, 7.5 cm/s |
        | ... within 3 km of Mausund (30): median | 1.23 | 1.18 |
        | element evaluations per model second | 54,495 | 54,566 |

        Neither judge can see them: the gauge takes the boundary's tide, and NorKyst's 800 m bed knows no farm site. The M2 current itself moves by 1.8 cm/s RMS over the map's points and by up to 22 cm/s at one, so a farm's current is another one on its measured bed; what says that it is the better one is the bed (+5.9 m, quartiles −3.3 and +17.3, → +0.1, −0.9 and +1.4 at the stations), until a measured current does (P3.1). All eight Frøya cases without them have them now. A restart, or a patch's `whole_run`, from before is of another bed (`restart.changes = ["bathymetry"]`).
  - [ ] η statistics in the example count mm films on the foreshore as wet (h > 1 mm), so "η max" is often a film left by high tide. Use h > 1 cm for the range.
  - Measured cost (P1.4 Frøya run, before the DEM): a wet node whose element neighbours are land at +5 m (a 5–10 m step within one P2 element) carries an η discontinuity of 0.8–1.0 m against the adjacent element at the same vertex, and 1–2.8 m/s, through the whole tide. These nodes set the run's η maximum and fastest current.
- [x] `OceanModelReader` had public mutable fields, and `is_wet` read every snapshot of SSH, u and v at each call (219 reads per point on the 73-snapshot Frøya file; `stencil` calls it for each cell corner), so `OceanModelColumns` and `OceanModelState` each kept their own copy of `wet_mask()`. Done 2026-10-17: the fields are private behind the `with_*` builders, with accessors (`grid()`, `times()`, `ssh()`, `u()`, `v()`, `depth()`, `temperature()`, `salinity()`, `velocity_source()`, `velocity_profiles()`, `temperature_profile()`, `salinity_profile()`); the reader keeps the wet mask, refreshed by the builders that set what it reads, so `is_wet` is a lookup and `wet_mask()` returns `&[bool]`. `OceanModelColumns` lost its copy. Gate: `the_wet_mask_follows_the_builders`. `AtmosphereReader` the same day: private fields, accessors `grid()`, `times()`, `wind()`, `pressure()`, `source()` (callers in `source::swe_2d::gridded_atmosphere` and `io::netcdf_read` ported).
- [ ] GSHHS inner rings (holes) and a spatial index for point-in-polygon (`coastline.rs:81-95`).
- [x] f(latitude) and β helpers; fix `norwegian_coast_beta()` (β = 1.6e-11 was the 45°N value; 60°N ≈ 1.14e-11). Done 2026-10-15: `source::coriolis_parameter(φ)` (2Ω sin φ) and `coriolis_beta(φ)` (2Ω cos φ / R), `CoriolisSource2D::beta_plane_at_latitude(φ, y0)`; `norwegian_coast_beta()` is the tangent plane at 60°N (f₀ 1.263e-4, β 1.145e-11; it had f₀ 1.2e-4, β 1.6e-11). Nothing in the crate called it. Gate `the_coriolis_parameter_and_beta_follow_the_latitude`.
- [ ] UTM33 / Lambert for coast-scale domains.
- [x] Atmospheric forcing reader for MET Nordic / MEPS / AROME-Arctic (Lambert grid, 2D lat/lon, grid-relative winds, CF time) (2026-09-27): `io::AtmosphereReader::from_file(s)` reads `x_wind_10m`/`y_wind_10m` (rotated with the local grid angle), `u10`/`v10`, NorKyst's `Uwind_eastward`, or MET Nordic's `wind_speed_10m` + `wind_direction_10m`, and sea-level pressure in Pa or hPa; singleton dimensions dropped, consecutive forecast files joined (later wins). `source::GriddedAtmosphere2D` applies wind stress (Large & Pond) and −(h/ρ)∇p with per-node stencils, the exact gradient of the bilinear interpolant, rotation into the mesh axes and a ramp; it is a `BoundaryLevel` for `InverseBarometer`. `examples/met_forcing_subset.rs` fetches MET Nordic analysis windows. Gates (`tests/nesting_test.rs`): inverse-barometer equilibrium held to 2e-10 m/s in a closed and an open basin (1.9e-3 m/s at the open boundaries without the level), wind set-up slope within 0.6 % of τ/(ρgH), on a mesh rotated 30° from east.
  - [x] Cost: each weather snapshot is regridded once onto the nodes (a shared cache of 4, looked up through a per-thread cache; a shared `RwLock` per element cost 4× the RHS at 24 threads). Frøya 1 km: +1–3 % per step at 24 threads, +20 % RHS single-threaded.
  - [ ] Memory: 128 B per mesh node for the stencils plus 20 B per node and cached snapshot; a farm mesh of 10⁶ nodes needs ≈ 210 MB. Share stencils per element, or drop them after regridding when the snapshots are few.
  - [ ] Wind stress from the wind relative to the surface current (τ ∝ |U₁₀ − u|(U₁₀ − u)) and a stability-dependent drag (COARE), if the wind-driven residual matters at farm sites.
- [x] Rivers as volume sources (2026-10-01, `source::river`): `River` + `RiverSources`, the discharge spread uniformly over the mouth's element (mouths on land snap to the nearest boundary element within `max_snap`; since 2026-11-09 an element under water, shared by depth, below), no momentum (ROMS `LwSrc`). 2D: a `SourceTerm2D`; 3D: `Hydrostatic3D::with_rivers`, through the mode splitter (`DU_avg2`, Ω per level by a `RiverProfile`, the river water's T/S in the inventories). Gates: `tests/river_test.rs` (volume grows by `∫Q dt` to round-off, `Standard` and `WetDry`, a river onto a dry beach), `a_river_of_the_ambient_water_keeps_the_tracers_uniform`, `river_water_adds_exactly_its_tracer_inventory` (see CHANGELOG).
  - [x] NVE / ROMS river-file reader (`river_transport`, `river_temp`, `river_salt`, positions on the ROMS grid → lon/lat → mesh): done 2026-10-21, PR #164 (`io::RiverForcing`, `examples/norkyst_river_subset.rs`, `froya_real_data rivers=`; see P5.1 in `operational.md`).
  - [x] River water on land (2026-11-09, `fix/river-wet-mouths`). `cases/froya/rivers_3d.toml` reached η 5.001 m in 1 h, against 1.807 m without rivers. The rate was the same at every node of a river's element, and two river elements held a wet node at the land's 5 m: element 59 (river 837, snapped 1.5 km) and element 1912 (`notes/case-files.md`, rivers).
    - **Placement:** a river enters an element with every node under water at rest (`B < 0`). A mouth outside the mesh, or in an element with a node on land, moves to the nearest such element within `max_snap`. FVCOM and SCHISM need their sources in the water too. The search runs over the elements under water, skipping any whose bounding box is farther than the nearest so far.
    - **Shares:** each node takes the discharge in proportion to its still-water depth, `s_j = Q·d_j/∫_k d dA`. In the lumped GLL quadrature it integrates to `Q` exactly, the dilution rate `s/d` is the same at every node, and a shallow node (one the low tide may dry) takes little. The shares are fixed in time, so the barotropic stages (both loops), the volume check, Ω (`add_layer_rates`), the tracers and the w-point sources add the same water at the same nodes.
    - **Dead end:** sharing by depth with any element holding water accepted. In `tests/river_test.rs` the beach river (3 m³/s) then went to the 1400–1600 m element, whose only water is a row of 0.1 m-deep nodes. That is ≈ 0.45 mm/s, or 27 cm in the 600 s, into that row, and the water spilled up the beach. Requiring every node under water fixed it.
    - **Gates:**
      - `a_rivers_water_enters_the_water_not_the_land` (unit): the coast, land and off-mesh mouths, the same dilution rate at every node, ∫ share = 1, and `set_levels` refusing another bed.
      - `a_mouth_on_the_beach_enters_the_nearest_water`.
      - `rivers_add_exactly_their_discharge_to_the_volume` now also asks that the beach (nodes > 0.5 m above the sea) stay under 1 mm with `WetDry`. On main it held 7.0 mm.
      - `Standard` leaks 5.8 mm onto the beach in the same 600 s with no rivers at all, so it is not checked there (P1.2: to be retired).
    - **Frøya, 1 h:**
      - η max 1.807 m, the same as without rivers.
      - 12 of 13 rivers placed, as before. River 837 moved to element 60 (1625 m) and river 843 to element 973 (1162 m, from its own coastal element 781).
      - The case and `froya_real_data rivers=` agree bit for bit (`snapshot_compare_3d`: 0 values differ in 7 frames).
      - The log lines give each river element's depth range, so a shallow mouth shows.
  - [x] Mouths beyond an open boundary (2026-11-09, `fix/river-open-boundary`). Measured against the DEM (`data/froya_topobathy.tif`, the case's box exactly): four of Frøya's 13 mouths lie south of the box. They are 845 (1.03 m³/s, 4.1 km out), 837 (0.91, 1.5 km), 844 (0.79, 1.6 km) and 836 (0.55, 1.9 km). The first three were the largest rivers placed, snapped in across the open boundary into the 3 km nesting band. There the parent's T and S already carry their fresh water and relax theirs away, so their water counted twice. The nine mouths inside the box all lie within 250 m of the DEM's water.
    - **Rule:** a mouth outside the mesh whose nearest boundary face is open (`BoundaryTag::is_open`: open, tidal, river) is left out as `RiverError::BeyondOpenBoundary`, however close. Beyond a wall it still snaps to the nearest element under water.
    - **Gate:** `a_mouth_beyond_an_open_boundary_is_left_out`. On a basin open to the east: 50 m east is left out, even 0.5 m east with a 10 km snap; 30 m north of a wall still snaps.
    - **Frøya, 1 h:**
      - 9 of 13 rivers are placed, 0.9 of the file's 2.1 m³/s (run means, now exact: `RiverSeries::mean_over`). The four outside the box are listed as beyond the open boundary.
      - η max 1.807 m. The case equals `froya_real_data rivers=` bit for bit (7 frames).
      - Inside, the snaps are 843 1162 m, 851 616 m, 849 499 m and 850 212 m: the 500 m geographic grid's coastal elements all touch land. That is the mesh-refinement item in `TODO.md`.
  - [x] Only a parent's boundary takes rivers in (2026-11-09, `feat/mesh-river-mouths`).
    - **Why:** #211 left out any mouth outside the mesh whose nearest boundary face was open. Beyond a tide-only or radiation boundary, though, nothing brings the river in.
    - **Inputs:** `RiverSources::new`/`on_mesh` now take the parent's boundary tags. A case gives those of its `[boundary.nesting]` sections, and `froya_real_data` gives `open` with `norkyst=`.
    - **Test:** a mouth outside the mesh is left out if it lies on the far side of the nearest nested face's line from that face's element. The old test, "the nearest face is open", depended on where the coast runs. On the plain Frøya coastline mesh a coastal wall is nearer than the open faces to rivers 836 and 837, south of the box, so they were snapped 1.7–1.9 km in. Now the geographic grid, the coastline mesh and the refined mesh all leave out the same four (836, 837, 844, 845).
    - **Gate:** `a_mouth_beyond_a_parents_boundary_is_left_out`:
      - beyond the nested face, 0.5 m out with a 10 km snap allowed: left out;
      - with no parent: snapped in;
      - beyond the line of a nested south side, though as near the east wall: left out;
      - short of that line, beside the east wall: snapped in.
  - [x] Meshes refined at the mouths (2026-11-09, `feat/mesh-river-mouths`): `scripts/gmsh_coastline_mesh.py rivers=<file>` (`docs/gmsh-meshes.md`).
    - **Why:** measured against the DEM, the nine Frøya mouths inside the box all lie within 250 m of its water. On the 500 m `[mesh.geographic]` grid they still moved up to 1.4 km (843 by 1,162 m, 852 by 1,376 m), because every grid element near them touches land.
    - **The mesh:** a `Ball` field per mouth, at 50 m within 1 km, growing as the coast's size does. Near the mouths, `min_water` is `river_min_water`, so estuaries stay open, and the coastline is resampled at the local size.
    - **Placement, farthest move** (all three meshes leave out the same four mouths south of the box):

      | mesh | farthest move | 853 | 843 | 851 | 849 | 850 |
      |---|---|---|---|---|---|---|
      | 500 m grid | 1,376 m (852) | 0 | 1,162 | 616 | 499 | 212 |
      | 200 m coastline | 565 m (847) | 88 | 0 | 54 | 116 | 121 |
      | refined at mouths | 195 m (848) | 0 | 0 | 0 | 74 | 129 |

      The residual is the data's: 848's NorKyst mouth is 34.5 m up a hill, 250 m from the DEM's water (an 800 m grid's position).
    - **1 h in 3D** (20 levels, `cases/froya/rivers_coast_3d.toml`):
      - **Refined:** 23,821 elements in water, 718 steps in 1,337 s; η max 2.165 m, |u| max 1.97 m/s.
      - **Unrefined:** 12,101 elements, 486 steps in 456 s; η max 2.176 m, |u| max 1.24 m/s.
      - **Located (2026-11-09):** the larger |u| was the cliffs' σ-level currents, below; with `[bathymetry.slopes_3d]` the case has the 3D bed.
    - **Remaining:**
      - NVE's own outlet coordinates would beat NorKyst's 800 m-grid positions on a 50 m mesh.
      - The refined elements are shallow (843's 0.6–4.6 m), so they dry at low water. Their shares of the river are small, by depth.
  - [x] Rivers from a parent enter from land (2026-11-09, `feat/viz-river-mixing`). In the viewer, river 853's plume started in the middle of its bay (asked about that day).
    - **Why:** NorKyst's mouth is a face of its 800 m grid, the parent's coastline. On the 50 m refined mesh the face is open water about 330 m off the shore.
    - **The land side:** `RiverForcing` keeps each face's land cell, the ρ-point the transport flows from (positive transport along +ξ/+η: the lower index). `norkyst_river_subset` writes it as `river_inland_lon/lat`. The refetched `data/froya_rivers.nc` is otherwise identical to the old one. The land cells lie ≈ 400 m from the faces, at 8.6–8.9°E.
    - **Dead end:** following the line from the land cell through the face to the first water.
      - 853 moved 386 m, into 6–18 m of water, because NorKyst's land cell there is water: the bay goes on past it.
      - 851 moved 406 m into 70–80 m of open sea, where NorKyst's 800 m mask counts sea as land.
      - The parent's land mask is too coarse to follow.
    - **The rule:** a river with a land cell enters at the *shore element* nearest the segment from its face to that cell. A shore element is under water at every node and has a neighbour that is not, or a wall face; an open boundary is not a shore. The element must lie within `max_snap` of the face, or the old rule applies. Rivers without a land cell, such as idealised point sources, keep their element.
    - **Frøya** (`rivers_coast_3d.toml`): 853 moves 332 m to the shore (2.4–17.9 m deep), 851 26 m, 843 46 m, 849 74 m and 850 129 m; the farthest is 846 at 359 m.
    - **Gate:** `a_river_enters_where_it_meets_the_water_from_its_land`. The mouth sits 150 m out in an open-sided basin with its land cell behind the coast. It enters the shore column, 50 m from the mouth; within 40 m it falls back to its own element, as without a land cell.
    - **Still open:** NVE's own outlet coordinates. NorKyst's file has no names or NVE numbers to match them by.
  - [x] The refined Frøya mesh's 3D blow-ups were its bed (2026-11-09, `fix/river-cases-3d-bed`). `rivers_coast_3d.toml` stopped at 555 s, 744 s or 5.12 h depending on the output intervals, and the viewer's run fell back to `three_d.cfl = 2`.
    - **The trace** (each step's dt, n_bt, the bound and the element setting it, and the binding column of the suspect elements; a temporary `DGCOM_TRACE_AFTER` build):
      - **"555 s" was no global failure.** At t = 555.17 s the run was taking steps of ≈ 1e-11 s with |u| ≈ 1e11 m/s in element 22853, for millions of steps, until a NaN reached η everywhere. The TODO's "η in every element in one step" was the end of that, not its start.
      - **The growth began at rest.** Elements 22853 and 14975, at (18.4, −19.4) km, grew from 0.03 m/s to 3–8 m/s by 400 s and 21 m/s at 422 s, at a node 1.2–1.3 m deep. The step followed their speed, jumping between 1.3 and 9.9 s.
      - **Both are cliffs.** 14975 is 44–50 m across with nodes from 0 to 75.6 m deep; 22853 is 28 m across with nodes from 1.24 to 81.2 m deep. Its r_x0 is ≈ 0.97 against ROMS's ≲ 0.2. The 200 m coastline mesh averaged these slopes away; the 50 m refinement resolves them.
      - **Ruled out on the way:** the barotropic filter (`BarotropicFilter::new` is finite, sums to one and has its centroid at `n_bt` for every `n_bt` from 4 to 20,000) and a sliver step at a landing time (`Simulation3D` makes the steps up to a landing equal).
    - **The cause:** `rivers_3d.toml` and `rivers_coast_3d.toml` (#211, #223) left out `[bathymetry.slopes_3d]`, the 3D bed every other 3D raster case has. The same failure was found before (the coastline mesh at `cfl_3d=1.5` blew up in a cliff element, 1.2 m beside 82 m; `CHANGELOG.md`) and led to `slopes3d=on`, but nothing in the case path said so.
    - **The fix:** both cases take `[bathymetry.slopes_3d]` (defaults). The same 600 s: max |u| 21.0 → 0.44 m/s, 89 → 62 steps (mean 6.7 → 9.7 s). The bed moves a lot: 9,193 elements over the bound (the largest 339 m too deep), nodes changed by up to 245 m, cliff shores raised in 1,830 elements (14.4 km² of water at mean sea level), 380 ponds filled. Rivers 851 and 850 now enter 17–23 m and 41–55 m deep water (the cliff shores they entered are land).
    - **The guard:** every 3D case run reports its bed against `slopes_3d`'s bound ("3D bed: N elements over the σ-levels' slope bound … the largest X m too deep, at (x, y) km", or "every element within"), and warns when the bed is over it without `[bathymetry.slopes_3d]` (`CaseDomain::report_3d_slopes`, gate `a_3d_run_on_a_steep_bed_is_warned_of_its_slopes`).
      - **Why not r_x0:** plain r_x0 cannot tell the two beds apart. It is 0.97 untreated (1.1 m beside 83.6 m) and 0.90 treated (1.0 m beside 19.0 m, above the free depth, which `slopes_3d` leaves to the σ-levels by design). The element bound is what was calibrated against growth (`ElementSlopeBound::for_pycnocline`).
    - **Judged at the default `cfl_3d = 4`** in the three configurations that failed, each runs to its end with no negative-depth clip:
      - **6 h, output every 15 min, stations every 5 min** (stopped at 555 s): 2,903 steps of 2.17–10.03 s, |u| ≤ 2.14 m/s.
      - **4.5 h, output every 10 min** (the viewer's run, stopped at 744 s): 2,358 steps of 2.09–10.0 s, |u| ≤ 2.21 m/s.
      - **6 h, output every 10 min, stations every 5 min** (stopped at 5.12 h): 3,049 steps, |u| ≤ 2.21 m/s.
      - **The 2.2 m/s peak is the tide, not a cliff:** the untreated bed at `three_d.cfl = 2` reached the same 2.20 m/s over 4.5 h, in 4,387 steps of 1.40–5.22 s. The treated bed takes the default CFL in about half the steps.
    - **Since 2026-11-10 the 3D bed is the default** for a 3D run on a raster bed (`slopes_3d = false` to keep the bed as it is; `notes/case-files.md`, P8.1 sixth part), so a case can no longer leave it out by accident.
  - [ ] A river spreads over one element. On a farm mesh of tens of metres a large river (Orkla, ~70 m³/s) into one small element is a strong local source (the 3D gate's 20 m³/s into 6250 m² raises that element by ≈ 3 mm/s): spread it over the elements within a radius, weighted by area, if mouths on fine meshes show jets or plumes one element wide.
  - [ ] River momentum: the water enters at rest (dilutes the local velocity). A discharge direction and speed (`Q/(width·depth)`) as a momentum source matter for jets at narrow mouths.
  - [x] A fixed-depth profile (the top `d` metres, whatever the local depth) for rivers into deep fjords; `TopFraction` is a σ-fraction, so in 400 m of water its top 20 % is 80 m. NorKyst's rivers enter over the top ≈ 3 m, the weight per metre falling about linearly to zero there (measured 2026-10-21, P5.1 in `operational.md`). Done 2026-10-21, PR #165: `RiverProfile::TopMetres(d)` and `TaperedTopMetres(d)` (NorKyst's; `River::new`'s default is now `TaperedTopMetres(3.0)`, was `TopFraction(0.2)`).
    - The weights are per node of the river's element (`RiverSources::level_weights(i, node)`, `[river][node][level]`), from each node's still-water depth `−B`, once (`set_levels(sigma, bathymetry)`): the elements at fjord heads are steep, so one set per element would put the water deeper at one node than at the next. Fixed in time, Ω, the tracer sources and the w-point (turbulence) sources use the same weights at every stage by construction; the free surface stretches the profile with the column by `(h + η)/h` (at 10 m depth a 1.5 m tide makes the 3 m 2.6–3.5 m). Per-stage weights from the actual column would follow η but need the three consumers fed the same `H` per stage; not worth it until a tidal-flat river shows it.
    - Gates: `profiles_in_metres_keep_their_depth_in_any_column` (the 3 m in 10 m and 300 m; a 1 m column takes its share; nothing below 3 m on a 40-level stretched grid at 10–800 m); `a_river_of_the_ambient_water_keeps_the_tracers_uniform`, `river_water_adds_exactly_its_tracer_inventory` and `turbulence_is_advected_with_constancy_and_conservation` now also run the tapered 3 m over `SlopingTide`'s bed (7.6–9.6 m at the river's nodes, so the weights differ per node). Using node 0's weights for the tracer sources at every node drifts the uniform tracers by 0.12 there (round-off when they match).
    - Frøya, the first 0.5 h of the 72 h 3D configuration with `rivers=`: 80 s against 79 with `TopFraction(0.2)`; the lowest S near the sources 7.8 at 0.5 h against 10.0 (the fresh water stays in the top 3 m).
  - [x] ~~The 2D tracer path (`coupled_swe_tracer`, legacy) gets no river T/S~~: the 2D tracer path is deleted (2026-10-15, `notes/tech-debt.md`).
  - [ ] `Hydrostatic3D::update_vertical_velocity` (the `w` output) closes Ω with the state's own transports and no rivers: in river elements the output Ω has the river volume spread linearly over the column instead of entering at the river's levels. Pass the last step's `RiverInflow` (or the stages' Ω) to it.
- [ ] Fix the tidal-potential sign vs its docs (`source/swe_2d/tidal.rs:299-305`) and the diurnal Love factor (low priority, < 5 mm effect).

## Out of TODO.md (2026-11-15)

The triage of 2026-11-15 (`notes/overview.md`) kept in `TODO.md` what is on the path to farm-site currents with a measured error on any coast, and the known defects of the runs made at farm depths. The lines below left it, verbatim. A folded line is part of a line there now (its context). A parked line comes back when a run, a measurement or a user asks for it. A dropped line is not to be done, for the reason after it. New opportunities in this area go under Parked.

### Folded

- **P1.6** Check a nested 3D case's tide against the default 3D bed's levels (−1.43 to +2 m) from the parent's own ζ at the boundary over the run, as `default_3d_bed_tide_warning` does for a `[[boundary]]` atlas; the shipped 3D cases are nested and unchecked (`notes/case-files.md`, P8.1 sixth part). *(Done 2026-12-24 with P8.12, `notes/tech-debt.md`: the levels are the case's own tide, its parent's atlas included, and the finished run is held against them.)*

### Parked

- **P1.6** What a farm's current is worth on a bed that is not known exactly (2026-12-26): at 380 m two beds of one coast put 20 % between a farm's mean speeds (over 25 % at 19 of 43) and a day repeats to 0.05 mm/s, so a handful of days on conditional draws of the soundings' field (`SimpleKriging` gives the residual's mean; a draw is an unconditional field plus the kriging of its own error at the stations) would give each farm a spread to print beside its current, and say where a sounding is worth taking. About 2 h on one core each.
- **P1.6** The 3D bed smoothing is not continuous in its input (2026-11-29, `notes/gpu.md` "R4"): when the GLL nodes' middle node moved by 6.1e-17 in the reference element (≈ 1e-14 m on Frøya's mesh), `Bathymetry2D::smooth_element_slopes` changed 20,660 nodes instead of 20,662, its largest change 247.7 m instead of 248.5, and the runs' T differed by up to 0.47 °C at a node from t = 0. Its sweeps' threshold decisions amplify any change of the sampled bed (another raster resampling, a mesh nudge, platform maths). Worth knowing before comparing two runs whose beds were built apart; a smoothing that is a projection (each element's excess removed in one solve, not by sweeps in an order) would be continuous.

- **P1.6** `BedRaster::correct_to_soundings` corrects pixel centres, so an isolated station keeps only `ρ(d)` of its residual at a pixel centre `d` from it (1 − 1.5 d/R: 7 % lost at 35 m with R = 800), and the bilinear sampling between them loses more on coarse rasters (the case test's 165 × 371 m pixels kept 11.5 of 14.5 m). Within a farm's cluster the field is flat and this does not show (Kattholmen 2.0 m RMS at the nodes). If single stations matter, correct the bed at the mesh's nodes instead (the same field, sampled where the projection reads it), 2026-11-16.
- **P1.6** The soundings field's variance is pooled over every station in the raster's cut (Frøya σ 16.5 m, Bodø 14.3): a cluster's own would weigh a well-matched farm's stations less against the noise. And a station's tide could come off with the case's atlas if the register gave the sounding's time (it gives the date only), cutting `noise_m` from 3 m towards the 1–2 m of position and slope, 2026-11-16.
- **P1.6** A filled topobathy bed depends on where the raster is cut: `BedRaster::fill_holes` fills the zero pixels from their surroundings within the cut, so the Mausund box cut to the box (444 × 380 pixels, 1404 filled) and to the mesh's extent (461 × 395, 1540 filled) differ at 25 nodes and one tidal pond (2026-11-08, the Kattholmen case). Fill on a margin wider than the fill's reach, or once on the whole file, so the bed is the cut's own; then drop `[bathymetry.raster] crop`.
- **P1.6** Measure `lower_wall_land` in 3D (stratified rest, and a tide with `levels=20 slopes3d=on`) before making it the default, then in `viz/src/scenario.rs`.
- **P1.6** Put the coastline mesh's walls in the water in `scripts/gmsh_coastline_mesh.py` (dilate the opened land back, or the projected bed's 0 contour), never closing a sound.
- **P1.6** `scripts/gmsh_coastline_mesh.py` leaves non-convex quads at coarse sizes when `min_water` is under 2 × `coast` (Chiloé `coast=833 min_water=1500`: 24; Mausund `coast=333`: 3; `smooth=` and `recombine_quality=` do not help), and only reports them: fix them in the script (split or move the node), or refuse with the size that works (`notes/2d-numerics.md`, mixed order).
- **P1.6** A farm-scale bed. The land and the coast are done (`[bathymetry.raster.fine_land]`, 2026-12-02, `notes/farm.md` "The headland in the finer model"); the sea is the 50 m model's. Depths finer than that are restricted in Norway: an operator's survey of its site, or Kartverket's release on application, would come in as a third layer of `BedRaster` (its own datum, its extent as the fine land's window). Ask the user before asking anyone for data.
- **P1.6** Pass the last step's `RiverInflow` to `Hydrostatic3D::update_vertical_velocity` (output Ω spreads river volume over the column).
- **P1.6** UTM33/Lambert projections for coast-scale domains (the local projection's error grows with the domain).
- **P1.6** A spatial index for point-in-polygon and GSHHS inner rings in `coastline.rs:81-95` (the land mask costs ≈ 20 s of setup at Frøya).
- **P1.6** Cut the atmosphere forcing's memory (≈ 210 MB at 10⁶ nodes): share stencils per element, or drop them after regridding.
- **P1.6** River mouths for fine meshes: NorKyst's mouths sit on its 800 m grid (Frøya's river 848 34.5 m up a hill, 250 m from the DEM's water), so on a 50 m mesh refined at them (`gmsh_coastline_mesh.py rivers=`) a river still moves up to 195 m. Read NVE's own outlet coordinates for the rivers (`notes/inputs-forcing.md`, rivers).
- **P1.6** River details: river momentum `Q/(width·depth)` for jets at narrow mouths; spreading over elements within a radius if one-element plumes show.
- **P1.6** If the wind-driven residual matters at farms: stress from the wind relative to the current, with a stability-dependent COARE drag.

### Dropped

- **P1.6** Count wet as h > 1 cm in the example's η statistics, so mm films don't set "η max". *(Dropped 2026-11-15: the example retires; case runs report the water at least 1 m deep since 2026-11-13.)*
- **P1.6** Low priority (< 5 mm): the tidal-potential sign against its docs (`source/swe_2d/tidal.rs:299-305`) and the diurnal Love factor. *(Dropped 2026-11-15: `TidalPotential` has no caller and goes (P6).)*
- **P1.6** Not worth it now: a constrained bed projection at walls (median −0.2 m, 1st percentile −12 m). *(Dropped 2026-11-15: as the line says.)*
