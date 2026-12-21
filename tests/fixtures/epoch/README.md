# Epoch oracle fixtures

Regenerate offline with `~/.venvs/fink/bin/python scripts/generate_epoch_oracle.py`.
PyERFA calls the independently maintained SOFA C implementation; production uses
the Rust `sofars` port. Dates and projected pixels use Astropy.

- `erfa-starpm.json`: numerical controls and Barnard-like, wraparound, polar,
  and backwards state propagation.
- `high-pm-fields.json`: explicitly artificial uniform-motion stress test;
  every star has PM (+10000, -3000) mas/year.
- `gaia-dr3-{barnard,ordinary}-field.csv`: actual Gaia DR3 TAP rows, retrieved
  2026-12-21 from https://gea.esac.esa.int/tap-server/tap/sync (`FORMAT=csv`).
- `real-gaia-fields.json`: those real catalog states rendered as noiseless
  2030 centroids with ERFA/Astropy. These are **not real telescope images**.
  Missing radial velocities are assumed zero for both implementations. All
  returned parallaxes are positive; none were filtered out on parallax.

ADQL (use center 269.45,4.69 for Barnard and 180.0,30.0 for ordinary):

```sql
SELECT TOP 40 source_id,ref_epoch,ra,dec,pmra,pmdec,parallax,
              radial_velocity,phot_g_mean_mag
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',269.45,4.69,0.35))
  AND phot_g_mean_mag < 16
  AND pmra IS NOT NULL AND pmdec IS NOT NULL
ORDER BY phot_g_mean_mag ASC
```

The Barnard field contains Gaia DR3 4472832130942575872. Its 40 stars have
median PM magnitude 7.9256 mas/year and maximum 10393.3487 mas/year. The
ordinary field has median 21.7703 and maximum 257.2787 mas/year; it was not
selected to exclude a particular measured proper-motion range.

Gaia credit: ESA Gaia mission (https://www.cosmos.esa.int/gaia), processed by
the Gaia Data Processing and Analysis Consortium (DPAC). Funding for DPAC
has been provided by national institutions, particularly the institutions
participating in the Gaia Multilateral Agreement.
