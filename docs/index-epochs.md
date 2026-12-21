# Building Gaia indexes for an epoch

Both `zodiacal-tools build-from-shards` and `build-from-excerpt-series` accept
`--epoch 2030.0` or `--epoch 2030-01-01`. Numeric epochs are Julian years of
TCB; dates denote **00:00 TCB**, not UTC. Without the option, catalog positions
and each source's reference epoch are preserved (DR3 J2016.0, DR4 J2017.5).

```sh
zodiacal-tools build-from-excerpt-series --release dr4 \
  --excerpt-dir /data/GaiaSource/data --nss-dir /data/Non-single_stars \
  --epoch 2030.0 --work-dir /scratch/dr4-2030 --output-prefix /indexes/dr4-2030 \
  --cell-depth 5 --mag-limit 16
```

An epoch request automatically enables native repartitioning, including for
already partitioned excerpts. Every source moves **before** HEALPix assignment,
bright-star selection and quad construction. The scratch directory must be
empty. Region padding is still needed when only a subset of catalog partitions
has been downloaded: propagation cannot recover omitted sources.

The library primitive `epoch::propagate_record(&GaiaRecord, EpochOptions)`
returns an updated record suitable for a `CellStarSource`. Call it before
assigning cells; moving an already built index does not redo cell selection.

## Motion and uncertainty

Finite proper motions and usable positive parallax use SOFA catalog-state
transport through `sofars`, including radial velocity, perspective effects,
and the light-time terms in `starpm`. Unknown RV is assumed zero for that
calculation and remains missing in the output. Parallax below 0.0001 mas
(SOFA's floor), absent/negative parallax, or an exact pole use angular-only
rectilinear tangent motion with a unit-vector normalization. Those records
retain their original distance information and set `FLAG_ANGULAR_ONLY`.
SOFA warnings/errors about substituted or unphysical states fall back to
angular-only transport, marked with `FLAG_SPACE_MOTION_FALLBACK` as well as
`FLAG_ANGULAR_ONLY`. One unreliable distance does not abort a catalog build.
Non-finite positions or reference epochs remain hard input errors. This is barycentric catalog propagation, not observer parallax,
aberration, or a full apparent-place calculation.

A missing component of proper motion means the position stays fixed. The
record gets `FLAG_MISSING_MOTION`, and each positional sigma grows by
`hypot(initial_sigma, abs(delta_years) * missing_pm_sigma)`. The explicit
`--missing-pm-sigma` assumption defaults to **100 mas/year**; it is not a Gaia
measurement. If the initial sigma is also missing, this is only a motion
uncertainty floor, not a complete error estimate. For measured PM, growth
uses the published component PM error when available. These estimates omit
position/PM covariance, covariance rotation and perspective uncertainty;
unknown uncertainties remain unknown. This change does not change solver
verification tolerances automatically.

Selected DR4 NSS models are evaluated with `NonlinearAstrometry` instead of
linear state transport. VIM needs `--flux-ratios` with calibrated G-band
ratios for a nonlinear prediction. An individual model-evaluation failure
(including missing VIM calibration) keeps a linear catalog prediction, sets
`FLAG_NSS_FALLBACK`, and omits that unusable model from the output companion.
Retain successfully evaluated original models for other epochs. Stored NSS
snapshots have zero PM and `FLAG_NONLINEAR_POSITION`; their propagated errors
are NaN because full model covariance is unavailable. Verification uses a
configured pixel radius rather than catalog sigmas; TAN refitting is unweighted.
Refinement preserves unknown sigmas and reports zero **statistical weight**,
not zero error or unit weight, for them; a regression covers this distinction. Use the model-aware
solve API at a different epoch; do not linearly extrapolate the snapshot.

Starfield currently lacks a pure checked catalog-state transport primitive
([upstream request #244](https://github.com/OrbitalCommons/starfield/issues/244));
its observer-based API has different time/frame semantics. The local wrapper
uses the maintained SOFA port rather than duplicating those equations.

## Metadata and compatibility

`IndexMetadata.astrometry` and `BuildSource.astrometry` record catalog, release,
catalog epoch, stored-position epoch, and the missing-PM assumption.
Incoming per-source epochs are checked against the selected release; unknown
release labels are rejected instead of defaulting silently to J2016.0. The JSON
metadata stays inside existing v2/v3 `.zdcl` headers and bundle manifests;
the 104-byte Gaia and 88-byte refinement records retain their layout. Flags
8–13 describe propagated, missing-motion, nonlinear, angular-only, space-motion
fallback and NSS fallback states. Target-epoch builds print and persist
`astrometry.propagation` counts for magnitude-selected input rows before
per-cell brightness caps (sources, missing_motion, angular_only,
space_motion_fallback, nonlinear, nonlinear_fallback).
Readers preserve the stored epoch in `IndexStar.ref_epoch`. Old `.zdcl` files
without epoch metadata retain the historical J2016.0 interpretation; old
bundles retain their per-source catalog epochs. Unknown external catalogs
without provenance cannot have their epoch recovered automatically.

With `SolverConfig.obs_epoch`, `SolveStats.index_epochs` reports the separation
from each index's stored epoch. More than five Julian years is marked `stale`,
and the CLI prints a warning. This is a diagnostic, not a rejection or an
astrophysical accuracy guarantee. Metadata and statistics fields are additions
to public structs: downstream struct literals need migration. Together with
Starfield 0.19's public coordinate types, this requires a **major release**
(proposed Zodiacal 2.0.0), not a 1.x minor update. No release is made by this PR.

## Independent validation and measured solve comparison

`tests/fixtures/epoch/erfa-starpm.json` is generated by PyERFA's independent
SOFA C implementation. It includes a stationary control, Barnard-like motion,
RA wraparound, near-pole motion and backward propagation. Tests compare
positions within 1e-10 degrees and the transported PM/parallax/RV components
within 1e-7 of their stated units. The generator also pins date parsing to
Astropy's TCB Julian-year conversion.

### Uniform-motion stress test (not typical Gaia pointing errors)

Three noiseless 512×512 synthetic fields use 25 stars, 10 arcsec/pixel, coherent
PM of (+10000, -3000) mas/year, 100 mas parallax, and -50 km/s RV. ERFA generates
the 2030 states and Astropy generates image pixels. Both arms use frozen
position-only indexes and tell the solver the image epoch is 2030. This isolates
the stored-index epoch; a PM-hydrated, observation-aware solver is a separate
alternative and is not claimed to fail here. No all-match refit is applied.

| Field center (deg) | 2016 index offset (arcsec) | 2030 index offset (arcsec) |
|---|---:|---:|
| 57, 23 | 146.148120 | 0.028237 |
| 180, -35 | 146.148466 | 0.028269 |
| 310, 65 | 146.152713 | 0.028191 |

Both arms report solves in **3/3 fields**. Correct pointing within one arcsecond
improves from **0/3 to 3/3**. The remaining ~0.028 arcsec is the first accepted
quad fit, not a propagation-oracle discrepancy. These synthetic measurements
are regression evidence, not a survey-wide completeness benchmark.

The real ESA eight-row DR4 excerpt builds an eight-star, 34-quad bundle at
both J2017.5 and J2030.0. A cell-boundary regression verifies that a moved
source is assigned to its new cell, and v2/v3 round trips retain epoch metadata.

### Real Gaia proper motions, synthetic 2030 images

Two additional fields use the 40 brightest Gaia DR3 stars with G<16 and
published PM in a 0.35-degree cone. One contains Barnard's star; the other is
an ordinary field centered on (180°, 30°). The PM magnitudes have medians
7.9256 and 21.7703 mas/year, and maxima 10393.3487 and 257.2787 mas/year,
respectively. No PM threshold was applied. Exact TAP queries and CSV rows
are committed with the fixtures. ERFA/Astropy render the **real catalog
motions** into noiseless 512×512 images at 6 arcsec/pixel; these are not
observed images. Missing RV is zero in both arms.

Both arms use the same 0.25-pixel (1.5-arcsec) verification radius and require
30 matches. This is a controlled, noiseless benchmark setting, tighter than
the default five-pixel radius; default acceptance can admit biased candidate
fits in the presence of extreme motion. The quad budget exceeds the complete
40-star combination count so scheduling-dependent truncation does not change
the comparison. Scores below exhaustively verify the first accepted WCS
without refitting it.

| Field / index epoch | Center error (arcsec) | Matches / 40 | Log odds | Verified candidates |
|---|---:|---:|---:|---:|
| Barnard / 2016 | 0.644049 | 38 | 392.736379 | 238 |
| Barnard / 2030 | 0.001645 | 40 | 432.843609 | 12 |
| Ordinary / 2016 | 0.154247 | 33 | 336.737631 | 94 |
| Ordinary / 2030 | 0.018413 | 40 | 432.809379 | 9 |

For **each field**, both epoch arms solve 1/1 and meet the one-arcsecond
criterion 1/1 (combined: 2/2 versus 2/2 for both rates). The improvement here
is better pointing, recovered correspondences, and fewer verified candidates,
not a claim that ordinary Gaia fields shift by 146 arcseconds. One ordinary
field and one extreme-star field do not establish population-wide solve rates.
