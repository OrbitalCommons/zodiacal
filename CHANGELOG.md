# Changelog

## 3.0.0

### Changed
- Upgrade Starfield from 0.20 to 0.21 in the library and index-building tools.
  Starfield types cross Zodiacal's public API (`Equatorial`, `Time`, and nonlinear
  astrometry types), so this is a major release. Downstream code exchanging those
  types must align its Starfield dependency to 0.21.
- Upgrade fitsio-pure from 0.31.3 to 0.32. Its header cards cross Zodiacal's
  public API, so downstream code exchanging them must align to 0.32 too.
- Native HTTP dependencies now use rustls: the resolved workspace tree contains
  neither `openssl-sys` nor `native-tls`. The existing `datastore` feature enables
  Starfield's new `download` feature transitively, preserving CLI/acquisition
  behavior. Library builds with default features disabled remain download-free.
  Direct Starfield users needing native downloads without its defaults must
  explicitly enable `download`.

## 2.0.0

### Added
- Motion-padded regional DR4 index builds with configurable PM bounds, selective
  partition acquisition, post-propagation clipping and region provenance.
- Target-epoch Gaia index construction (`--epoch`), including full linear
  catalog-state transport, retained NSS predictions, explicit missing-motion
  uncertainty, epoch provenance and stale-index solve diagnostics. See
  [epoch conventions and measured comparison](docs/index-epochs.md).
- Opt-in native Gaia DR4 Parquet ingestion and Datastore acquisition, preserving
  per-source catalog epochs and selected nonlinear astrometry models.
- Disk-backed native partition-to-bundle building and explicit model-aware
  resident/regional solving. See [DR4 inputs](docs/gaia-dr4.md).

### Changed
- Public `IndexMetadata`, `BuildSource` and `SolveStats` gain epoch fields;
  downstream struct literals need migration.
- Upgrade Starfield from 0.18 to 0.20 and fitsio-pure from 0.29 to 0.31.3.
  These dependencies expose types in Zodiacal's public API.

### Upgrading from 1.2
- Align direct dependencies to `starfield = "0.20"` when passing coordinates
  (for example `Equatorial` into `SkyRegion`) and `fitsio-pure = "0.31.3"`
  when exchanging FITS cards. Types from the older pre-1.0 releases are distinct.
- Exhaustive `IndexMetadata` and `BuildSource` literals need `astrometry: None`
  for existing catalog-epoch inputs. Exhaustive `SolveStats` literals need
  `index_epochs: Vec::new()`; prefer `Default` where supported. New provenance
  uses `IndexAstrometry::gaia`; its optional `region` records regional selection.
- Existing DR3 commands and binary record layouts remain supported. Old resident
  indexes without epoch metadata retain the historical J2016.0 interpretation;
  old bundles preserve per-source catalog epochs. New headers/manifests carry
  provenance without changing the 104-byte Gaia or 88-byte refinement records.
- DR4 is opt-in (`--release dr4`). Preserve `.nss.json` companions with their
  indexes and use model-aware APIs for nonlinear sources. Bare `Index::load`
  does not load those companions. Missing/unsupported model rows are errors;
  individual target-epoch prediction failures use a flagged, counted linear
  fallback. Runtime VIM prediction requires calibrated G-band flux ratios.
- `--epoch` accepts a Julian TCB year or a date at 00:00 TCB, **not UTC**.
  It moves stars before cell assignment and quads; native staging requires an
  empty work directory. Observation-epoch diagnostics report indexes older than
  five years without rejecting them or promising a particular accuracy.
- Regional DR4 selection assumes a configurable angular-motion bound (default
  10.4 arcsec/year), pads catalog acquisition, then clips at the requested epoch.
  Increase the bound when necessary; missing catalog partitions cannot be
  recovered by propagation. See [DR4 inputs](docs/gaia-dr4.md) and
  [epoch conventions, uncertainty and measured results](docs/index-epochs.md).
- `default-features = false` remains available for applications that do not need
  FITS/Datastore and for WebAssembly. Enabling `fits` uses fitsio-pure 0.31 types.

## 1.2.0

### Added
- FITS TAN/SIP header import/export via fitsio-pure 0.29, checked CD orientation,
  and `solve --output` to copy a FITS image and update only its WCS header.
  See [FITS WCS conventions](docs/fits-wcs.md).

### Corrected
- Apply all SIP terms of total degree at most the declared order, including
  constant and linear terms. Refine inverse polynomials numerically; forward-only
  SIP headers now invert too. Existing zero-low-order forward models are unchanged.

### Fixed
- Benchmark pointing comparisons can select a calibrated boresight with
  `--boresight-offset-x/y`. Frozen set1 fixtures require Y = -1; set2/set3 use
  zero. WCS `field_center()` behavior is unchanged; see
  [the residual investigation](docs/field-center-residuals.md).
- Add thread-count and full-field reprojection regression coverage for #98;
  its original failure was resolved by the quad-radius correction in #133.

## 1.1.0

### Changed
- Remove the unused public `ExtractionConfig::psf_sigma` field. This is a source-breaking
  cleanup: remove that field from struct literals and assignments. Extraction behavior
  is unchanged; the field never affected detection.
- Upgrade ZIP support to zip 9.4.1 with stored/deflated entries and use a hash set
  for entry-name lookup. Other compression codecs remain unsupported.
- Specify sorted, file-only `list_prefix` results, including empty and partial prefixes.

### Fixed
- Recover filesystem, ZIP, and bundle cell-cache locks after a reader panic.
- Allocate ZIP read buffers from actual decoded bytes instead of trusting the
  uncompressed size in the archive header. This does not impose a total size limit.

## 1.0.1

### Changed
- Remove unused stats bindings and assert explicit solver outcomes directly in tests.
  No solver behavior or public API changes.
- Remove the standalone 1.0 migration guide and consolidate the useful hints below.

## 1.0.0

### Breaking changes
- Remove the tuple-returning `solver::solve`, `solve_with_callback`, and `solve_image`
  APIs. Use `solve_checked`, `solve_checked_with_callback`, and `solve_image_checked`.
  They return `Result<SolveReport, SolveInputError>` with explicit `Solved`, `TimedOut`,
  and `NoMatch` outcomes. `SolveStats` no longer carries `timed_out`, `invalid_input`,
  or `invalid_config` status fields.
- `DetectedSource` fields are private. Use checked `DetectedSource::new` and
  `x()`/`y()`/`flux()` accessors. JSON keeps its object shape but rejects invalid values;
  `sources_from_points` now returns `Result`. Solving rejects out-of-image sources.
- `RealtimeOutput::solution` is replaced by `solve: SolveReport`. Realtime solving
  returns invalid input as `io::ErrorKind::InvalidInput` before refreshing indexes.

### Migration hints
- Match `report.outcome` on `SolveOutcome::{Solved, TimedOut, NoMatch}`; `Solved`
  owns a boxed `Solution`. Read diagnostics from `report.stats` only when needed.
  Invalid inputs return `SolveInputError::{Sources, Config}` before search/callbacks.
- Source construction requires finite coordinates and finite, positive flux. Bounds
  are inclusive zero-based pixel centers through `(width - 1, height - 1)`. Applications
  that discard bad detections should drop failed constructions, filter with
  `validate_in_image(image_size)`, then apply their source cap. The solver rejects
  the whole input rather than silently dropping sources.
- Finish config construction with `.validated()?`; use
  `SkyRegion::try_from_radians`/`try_from_degrees`. Public config fields and old region
  constructors remain, but solve entry points validate again after mutation.
- `solve_region`'s region controls which cells load; set `config.within` separately
  to constrain accepted centers. Its profile separates loading, index construction,
  and solving. Timeout covers sorting/search setup and search, not loading, and is
  checked at outer search phases rather than enforced as a hard deadline.
- Use `geometric_center_axes()` for the geometric pixel midpoint and measured row/
  column directions. Quaternion conventions and row-parity encoding stay downstream.
  Index formats/manual loading and the JSON source field layout are unchanged.

### Added
- Checked SolverConfig/VerifyConfig validation and SkyRegion constructors with typed errors.
- Profiled `ZdclBundle::solve_region`, retaining indexes for matched-star diagnostics.
- Checked geometric pixel center and analytic local camera tangents preserving row parity.
  Legacy `field_center`/`field_radius` coordinate conventions remain unchanged pending #67.

### Fixed
- Timeout comparisons use elapsed time, avoiding deadline-addition overflow.

### Changed
- The `fits` feature uses fitsio-pure 0.14 (was 0.9). Its compat image shapes are now row-major,
  as in `fitsio`, so the FITS loader reads width and height from the last two axes. Output is
  unchanged: extracting from a 480×300 image gives byte-identical results before and after.

## 0.5.1

### Added
- `refit` module: robust TAN refit from verified correspondences.
  - `refit_tan`: least-squares projective fit (eight homography coefficients from normalised
    pixels to the solution's tangent plane), re-expressed as a TAN WCS centred on the image.
    Rejects rank-deficient geometry, out-of-range pairs and non-finite inputs.
  - `robust_refit_tan`: deterministic RANSAC over that fit (all pairs, then seeded four-pair
    samples), counting each star once through its closest source.
  - `refine_solution`: re-verifies a solver solution exhaustively, then keeps up to
    `RefitConfig::rounds` refits that pass the caller's acceptance config.
  - All three take an optional observation epoch, applied to star positions exactly as
    `verify_solution` does. With the defaults this matches the refinement the OrbitalCommons
    browser demo shipped with.
- `VerifyConfig::exhaustive`: a copy with infinite accept/bail thresholds, for gathering every
  correspondence; judge acceptance with the original config.

## 0.5.0

Breaking: public types and signatures changed since 0.4.1 (proper-motion fields on `IndexStar`,
`verify_solution` takes an observation epoch, and other changes listed below).

### Added
- Builds and runs on `wasm32-unknown-unknown`. Depend on zodiacal with
  `default-features = false`; solving, verification, fitting and in-memory indexes work in the
  browser, while file and memory-mapped index loading stay native-only (see the README). CI
  checks the wasm32 build and runs solver tests under Node with a timeout, so clock reads happen
  in the JS environment.
- `datastore` feature (on by default, and enabled by `cli`), forwarding starfield's local data
  cache. Native users get the same behaviour as before; browser builds turn it off.
- Publish workflow: a version that is not yet on crates.io is published when it merges to main.

### Changed
- starfield is now a `default-features = false` dependency (requires starfield 0.18.2, whose
  downloaders are native-only).
- Timing (`Instant`, and `SystemTime` in the multiband cell builder) uses `web-time`, which is
  `std::time` on native targets and the browser clock on wasm32. Writing index files and
  sidecars still uses process ids and the filesystem, so those paths remain native-only.

### Fixed
- `extract`: background/noise estimation and the Otsu threshold now ignore
  non-finite pixels and sort with `total_cmp`. NaN padding (the
  off-footprint area of drizzled HST products) used to break the
  `partial_cmp` sort, yielding a NaN or wildly wrong median/MAD and
  therefore zero detections on ~29% of the `hubble-f606w` corpus
  (47% of ACS/WFC), and skewed thresholds on the rest.

### Changed
- Bump starfield 0.12 → 0.18. `zodiacal-tools` drops the
  `starfield-datasources` git dependency (`starfield-gaia`) in favour of
  starfield's `gaia` feature (`starfield::catalogs::gaia`). Gaia shard
  downloads now resolve through the starfield datastore
  (`local → STARFIELD_MIRROR → upstream only with STARFIELD_ALLOW_UPSTREAM=1`).
- Move `test_cases/` (1000 JSON solver fixtures) out of the repo into the new
  data repo [OrbitalCommons/zodiacal-test-cases](https://github.com/OrbitalCommons/zodiacal-test-cases)
  under `set1-legacy/` (#102). Keeps ~13 MB of JSON out of the source checkout
  and lets the corpus version independently of the solver. The
  `zodiacal-tools bench-bundle` and `scripts/{plot,analyze}_failures.py`
  defaults now point at a sibling `../zodiacal-test-cases/set1-legacy/`
  checkout. New helper `scripts/fetch_test_cases.sh` clones/updates the
  data repo. The retired `scripts/generate_test_cases.{py,sh}` (meter-sim
  toolchain, no longer functional) are removed; the data repo's
  `set2-dr3-mag19/` README documents the modern reproduction path via
  focalplane.
- Drop `test_cases/` from the published-crate `exclude` list (no longer
  applicable now that the directory lives elsewhere).

## 0.4.1

### Changed
- Exclude `test_cases/` from the published crate (#58). The 0.4.0 package
  shipped 1036 files / 10.3 MiB uncompressed; ~1000 of those were
  `test_cases/*.json` solver fixtures with no value to downstream library
  users. 0.4.1 drops the same surface to ~36 files / a few hundred KB.
  No code or API change.

## 0.4.0

Five-step deployment-mode roadmap: the index now supports sparse loading,
HEALPix-grouped on-disk layout, runtime add/drop of cells, pluggable pointing
sources for ground stations and spacecraft, and a realtime orchestrator that
ties it all together. Server, ground-telescope, and star-tracker deployment
profiles can all be assembled from the new pieces.

### Added
- **Plan 1 — Sparse load (#52)**: `Index::load_in_region(path, &SkyRegion)` and
  `Index::load_in_region_padded(path, &SkyRegion, padding_rad)` read the existing
  v2 file format sequentially but only retain stars within the region (and quads
  referencing those stars). Same disk I/O, dramatically lower memory.
- **Plan 2 — HEALPix file format v3 (#53)**: stars are sorted by HEALPix cell
  and the file header carries a sorted `(cell_id, star_offset, star_count)`
  table. New `IndexSource` trait abstracts cell-based access; `ZdclFile`
  implements it via mmap. v1/v2 files are accepted transparently as a single
  virtual cell. `Index::save_v3(path, cell_depth)` emits the new format;
  `From<IndexFragment> for Index` bridges sparse loads back into the existing
  solver path.
- **Plan 3 — `LiveIndex` with `KdForest` (#54)**: stateful in-memory index
  whose loaded cell set can be grown via `ensure_region(&SkyRegion)` and
  shrunk via `drop_outside(&SkyRegion)` / `set_region(&SkyRegion)`. New
  `KdQueryable` trait + `KdForest<DIM>` container hold per-cell sub-trees so
  cell add/drop is O(1) for tree maintenance — no full rebuild on every
  membership change. `as_index()` flattens to the flat-`Index` solver API on
  demand.
- **Plan 4 — `PointingSource` (#55)**: `PointingSource` trait with two
  concrete implementations:
  - `GroundStation { latitude, longitude, min_altitude }` — zenith RA from
    Local Sidereal Time, Dec from latitude, region radius =
    `90° - min_altitude`.
  - `SpacecraftBoresight<E: EphemerisSource, A: AttitudeSource>` — pure
    quaternion math; rotates a body-frame boresight (default `+Z`) into the
    inertial frame and returns the FOV cap. Caller-supplied `EphemerisSource`
    and `AttitudeSource` traits keep the implementation library-agnostic.
- **Plan 5 — `RealtimeSolver` orchestrator (#56)**: `RealtimeSolver<S, P>`
  ties `LiveIndex` + `PointingSource` + the existing solver into one
  realtime-friendly `tick()` / `solve()` interface. Three refresh policies
  (`EveryTick`, `OnPointingDelta`, `OnInterval`) control when the loaded set
  is re-synced. The internal flat-`Index` snapshot is cached by
  `LiveIndex::build_generation`, so the steady-state solve cost is a pointer
  dereference rather than an O(N log N) tree rebuild.

### Internal
- `KdQueryable` trait + `KdForest::range_search_tagged` /
  `TaggedSearchResult` for callers that need to know which sub-tree a hit
  came from.
- `IndexSource::scale_range()` accessor so consumers can pre-filter by quad
  scale band without first loading a fragment.
- v3 reader hardening: validates `cell_depth <= 29`, bounds `n_cells` against
  both `12 × 4^cell_depth` and remaining file size before allocating, and
  validates every `(star_offset, star_count)` range against `n_stars` at
  open time. Uses checked arithmetic on file offsets to prevent panics on
  adversarial input.

## 0.3.0

### Added
- `refinement` module: high-precision astrometric refinement using starfield's
  apparent-place pipeline (proper motion, parallax, light-time, stellar
  aberration). Targets ~10 mas absolute astrometry on noise-free synthetic data.
- `RefinementCatalog` + `GaiaAstrometry` + `ObservationContext` types for
  feeding full Gaia astrometry through to the refinement step.
- Flat sorted-by-source_id binary catalog sidecar (`SidecarRecord`,
  `SidecarReader`, `write_sidecar`) with mmap + in-memory pivot table +
  galloping-search batch lookup. Designed for the `.zdcl.gaia` companion
  to existing index files (#45).
- `RefinementCatalog::load_sidecar_filtered()` for loading only the rows
  needed for a given FOV from a sidecar file.

### Changed
- Bumped `starfield` dependency from `0.9.1` to `0.11` to pick up the
  apparent-place pipeline (`Position::observe`, `Position::apparent`,
  `Star::observe_from`).
- `solver::try_quad`: `SolverConfig::scale_range` and `SolverConfig::within`
  are now applied **before** `fit_tan_wcs` rather than after. Eliminates a
  ~12× pessimization observed when a wide scale_range hint causes every
  index band to enter the inner fit loop (#48). The `within` filter pads
  by `index.scale_upper` to keep boundary candidates intact.

### Dependencies
- Added `nalgebra = "0.32"` (matches starfield's pin) for sidecar interop.
- Added `memmap2 = "0.9"` for the sidecar reader.

## 0.2.0

### Added
- `solve_with_callback()` for live solve progress visibility — calls a user-provided
  `FnMut(&SolveStats)` after each quad attempt with zero overhead when unused (#40)
- `SkyRegion` type and `SolverConfig::within` to constrain solves to a known sky area
- `SolverConfig::with_scale_range()` builder with ordering validation
- Feature-gated dependencies for lean library use:
  - `image-processing`: gates ndarray, extraction functions, `solve_image()`
  - `cli`: gates clap, glob, image, indicatif
  - `fits`: gates fitsio-pure (default)
- Replaced custom HEALPix implementation with `cdshealpix` crate (#36)
- Made `indicatif` optional behind `cli` feature with no-op progress shim (#34)
- CI feature matrix testing 5 feature combinations

### Changed
- Default features are now just `["fits"]` — library consumers no longer pull in
  CLI, image processing, or progress bar dependencies
- Binary requires `--features cli` to build
- HEALPix operations now delegate to `cdshealpix` crate (CDS Strasbourg)

## 0.0.2

Initial tagged release with blind plate solving, quad-based index building,
TAN WCS fitting, Bayesian verification, and SIP distortion refinement.
