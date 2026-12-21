# Gaia DR4 inputs and nonlinear astrometry

DR4 is an explicit opt-in; existing DR3 commands and caches remain unchanged.
The datasource implementation lives in Starfield, not the archived
starfield-datasources repository.

## Verified archive differences

Gaia DR4 was released on 2026-12-02. Its consolidated gaia_source table has
epoch J2017.5 TCB and combines several processing pipelines. Source IDs are
release-specific; join the selected astrometry_origin table using
winning_source_id_astro, not an arbitrary NSS row with the same source ID.

The verified bulk root is
https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/ .
Its _MD5SUM.txt lists nested data/region=.../sector_.../*.parquet objects.
This is not DR3's flat CSV.gz layout. The official _thumbnail.parquet is a
sample for testing, not a regional catalog. The four NSS input directories
are under Non-single_stars: NssAccelerationAstro, NssTwoBodyOrbit,
NssMultipleOrbits and NssVimFl.

## Build and solve

Build a resident index and its companions from downloaded native partitions:

```sh
zodiacal-tools build-from-shards --release dr4 \
  --shards-dir /data/GaiaSource/data \
  --nss-dir /data/Non-single_stars \
  --output-prefix /indexes/dr4 --mag-limit 16 --max-quads 100000
```

Outputs include dr4.zdcl, dr4.zdcl.gaia and dr4.zdcl.nss.json.
Keep all three together. The NSS JSON is versioned, declares Dr4, and
retains the full nonlinear parameters and model-row provenance, rather than
freezing a prediction into the catalog.

```sh
zodiacal solve frame.fits --index /indexes/dr4.zdcl \
  --obs-epoch 2019.25 --flux-ratios flux-ratios.json
```

Epochs are Julian TCB years. The optional JSON maps consolidated source IDs
to calibrated G-band flux/reference-flux ratios, for example
{"123456789": 1.08}. Raw detector counts are not those ratios.
The model-aware solve API returns an error for VIM without its flux ratio,
including at the reference epoch. Target-epoch construction instead records a
flagged, counted linear fallback for an individual model-evaluation failure. Some published DR4 VIM reference fluxes are absent; the
code does not invent them.

For bundle building, native ESA partitions can be assigned to HEALPix cells
without a separate preprocessing pipeline:

```sh
zodiacal-tools build-from-excerpt-series --release dr4 --native-partitions \
  --excerpt-dir /data/GaiaSource/data --nss-dir /data/Non-single_stars \
  --work-dir /scratch/dr4-build --output-prefix /indexes/dr4 \
  --cell-depth 5 --mag-limit 16
```

The native path stages one partition at a time into disk-backed cell chunks;
bright-star selection and quad construction happen after cell assignment.
It also accepts DR3 CSV inputs with `--release dr3`. Already partitioned
`shard_CELL.parquet` files use `--source-depth N` without `--native-partitions`.
A companion `PREFIX.zdcl.bundle.nss.json` is written for directory and ZIP
bundles. DR4 and native-partition builds require an empty work directory;
resuming model retention and native staging is not yet supported.
For native/DR4 bundles, `gaia_get(id, None)` scans populated cells because
source-ID bits cannot safely locate a position-assigned cell. Supply a known
cell hint for direct lookup; regional solving already reads cells directly.

`zodiacal-tools fetch-dr4 --table gaia-source --path RELATIVE_PATH
--output-dir /data` resolves a checked official ESA path through Starfield
Datastore's configured cache, mirror and upstream policy. NSS table selectors
are `acceleration`, `two-body-orbit`, `multiple-orbits`, and `vim`. Output
preserves ESA's table/region/sector hierarchy. Artifact validation checks the
path and content magic; it does not verify the archive's MD5 manifest.

Library consumers can use astrometry::load_index_at for resident files,
or ZdclBundle::solve_region_with_astrometry with AstrometryInputs and
SolverConfig::obs_epoch. AstrometryModels::prepare_fragment is the lower-level
entry point. It evaluates linear and nonlinear positions, regenerates quad
codes and clears proper motion in the prepared fragment, preventing a second
propagation in solving or refitting. Keep the original catalog/model inputs
for another epoch. Region selection happens before propagation; allow enough
loading-region padding for the expected motion.

For target-epoch index construction, uncertainty assumptions, epoch metadata,
and the independent high-PM solve comparison, see [index epochs](index-epochs.md).

## Model coverage and limits

Supported: centered acceleration/jerk; photocentre Keplerian orbits;
single-orbit plus acceleration/jerk; two-orbit solutions; VIMF/VIML,
VIMA2/VIMA4 and VIMO. Missing model rows and unknown solution types fail
explicitly. Purely spectroscopic/eclipsing solutions without a sky-plane
orbit are not interpreted as astrometric orbits.

The acceleration basis is (dt²-1.5²)/2; jerk is dt*(dt²-2²)/6.
The correction at dt=0 is not subtracted: the published mean/barycentre
position need not equal the instantaneous photocentre. Orbits use
east=B*X+G*Y and north=A*X+F*Y with periastron days relative to J2017.5.
The eccentric anomaly is solved with bracketed Newton iteration.

Predictions implement the barycentric tangent-plane model. They do not
propagate covariance or add observer parallax, aberration, perspective
acceleration, or light-time corrections. They are not a replacement for a
complete apparent-place calculation. Polynomial extrapolation well outside
the observing span can be poor; a successful calculation is not a guarantee
of astrophysical validity. Reliability flags and model quality remain
available upstream; no new blanket quality cut is imposed here.

## References and validation

- [ESA gaia_source data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html):
  release, epoch, consolidation and source-ID semantics.
- [ESA astrometric models](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html):
  equations 11.5–11.23, including centered acceleration and VIM flux dependence.
- [Sahlmann et al., DR4 astrometric orbit determination](https://arxiv.org/html/2612.02820v1):
  sections 3.1.2–3.1.3 confirm the centered basis and Thiele–Innes conventions
  for alternative and multiple-orbit solutions.

Tests use small real ESA Parquet excerpts, analytic phase/centering/flux
checks, sidecar round trips and rebuilt index geometry. They do not claim
independent observational validation of every DR4 solution.

The CLI `batch-solve` command rejects indexes with nonlinear companions; use
`solve --obs-epoch` per observation or the model-aware library API. Keep the
model companion with its index: the legacy `Index::load` API does not load it.

## Regional index construction

Both builders accept `--region-cone RA,DEC,RADIUS` in degrees with `--release dr4`.
The requested cone describes positions at `--epoch` (J2017.5 if omitted).
Without an input directory, only selected GaiaSource partitions are resolved
through Datastore's configured cache/mirror/upstream policy:

```sh
zodiacal-tools build-from-shards --release dr4 --region-cone 44,10,1 \
  --epoch 2030 --max-expected-pm 10.4 --output-prefix /indexes/region
zodiacal-tools build-from-excerpt-series --release dr4 --region-cone 44,10,1 \
  --epoch 2030 --work-dir /scratch/region --output-prefix /indexes/region
```

For local data, pass `--shards-dir /data/GaiaSource` or
`--excerpt-dir /data/GaiaSource`. This is the table root containing `data/`,
`_data_file_sizes.txt` and `_MD5SUM.txt`, unlike the recursive nonregional examples.
`--dr4-index-dir` can supply the two metadata files separately. A complete ESA
partition index is required, but only selected data files need to exist locally.
Selected files are verified against the manifest's byte counts and MD5 sums.

Catalog selection uses radius
`min(180°, requested_radius + max_expected_pm * abs(epoch - 2017.5) / 3600 + 1/60)`.
The PM bound defaults to 10.4 arcsec/year. Starfield additionally applies its
1′ source-ID/position margin to partition and row-group selection. Rows retain
the padded catalog cone until propagation; clipping to the original cone happens
**after propagation and before cell assignment, brightness caps and quads**.
The bound is an assumption, not a universal completeness guarantee: increase it
for faster sources or larger nonlinear/perspective displacement. With no target
epoch, the motion contribution is zero. NSS model files must cover the padded
selection and still need `--nss-dir`; this does not fetch NSS tables automatically.

Headers/manifests record the requested cone, padded catalog radius and PM bound
in `astrometry.region`. Propagation counters include padded candidate rows,
including stars subsequently clipped. Regional bundles use native staging and
require an empty work directory. The synthetic ingress regression verifies both
builders retain a star moving into the cone by 2030, remove outgoing stars, and
apply the cap only afterward; an offline test checks selective acquisition.

This draft currently pins Starfield main for its partition API. It must switch
to published Starfield 0.20 before merging or releasing.
