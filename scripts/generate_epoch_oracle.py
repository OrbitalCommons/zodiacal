#!/usr/bin/env python3
"""Independent ERFA (SOFA C) starpm oracle; epochs use Julian TCB years.
Run with ~/.venvs/fink/bin/python scripts/generate_epoch_oracle.py.
"""
import json
import math
from pathlib import Path
import erfa
from astropy.time import Time

cases = [
    ("stationary_control", [45, 20, 0, 0, 10, 0], 2016, 2030),
    ("barnard_like", [269.452075, 4.693391, -798.71, 10337.77, 545.4, -110.6], 2016, 2030),
    ("ra_wrap", [359.9999, -30, 20000, -1000, 150, 40], 2017.5, 2030),
    ("near_pole", [80, 89.999, 3000, 4000, 100, -20], 2017.5, 2030),
    ("backward", [15, -75, -900, 1400, 80, 120], 2017.5, 2000),
]
masrad = math.pi / (180 * 3600000)
result = []
for name, state, start, end in cases:
    ra, dec, pmra, pmdec, parallax, rv = state
    out = erfa.starpm(math.radians(ra), math.radians(dec), pmra * masrad / math.cos(math.radians(dec)),
                      pmdec * masrad, parallax / 1000, rv,
                      2451545., (start - 2000) * 365.25, 2451545., (end - 2000) * 365.25)
    r, d, pr, pd, px, vr = map(float, out)
    result.append(dict(name=name, state=state, start=start, end=end,
                       expected=[math.degrees(r), math.degrees(d), pr * math.cos(d) / masrad,
                                 pd / masrad, px * 1000, vr]))
payload = dict(oracle=f"PyERFA {erfa.__version__}, SOFA starpm (independent C implementation)",
               units=["deg", "deg", "mas/year (RA*cos(dec))", "mas/year", "mas", "km/s"],
               epoch_scale="Julian TCB year (same coordinate-time scale as Gaia PM)", cases=result,
               date_control=dict(date="2027-01-01", jyear=float(Time("2027-01-01", scale="tcb").jyear)))
Path("tests/fixtures/epoch/erfa-starpm.json").write_text(json.dumps(payload, indent=2) + "\n")

# A deterministic noiseless high-PM solve comparison. Positions at 2030 are
# generated independently by ERFA, with pixel geometry defined by Astropy WCS.
import numpy as np
from astropy.wcs import WCS
fields = []
for n, center in enumerate([(57.0, 23.0), (180.0, -35.0), (310.0, 65.0)]):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = center
    wcs.wcs.crpix = [256.5, 256.5]
    wcs.wcs.cd = [[-10.0 / 3600, 0], [0, 10.0 / 3600]]
    pixels = np.array([[60 + (i * 71 + 17) % 380, 60 + (i*i*31 + 11) % 380] for i in range(25)])
    positions = wcs.all_pix2world(pixels, 0)
    stars = []
    for i, (ra, dec) in enumerate(positions):
        state = [float(ra), float(dec), 10000., -3000., 100., -50.]
        out = erfa.starpm(math.radians(ra), math.radians(dec), 10000 * masrad / math.cos(math.radians(dec)),
                          -3000 * masrad, 0.1, -50., 2451545., 16 * 365.25, 2451545., 30 * 365.25)
        observed = [math.degrees(out[0]), math.degrees(out[1])]
        xy = wcs.all_world2pix([observed], 0)[0].tolist()
        stars.append(dict(id=i, state=state, observed=observed, pixel=xy))
    fields.append(dict(center=center, stars=stars))
Path("tests/fixtures/epoch/high-pm-fields.json").write_text(json.dumps(dict(oracle="ERFA starpm + Astropy WCS", fields=fields), indent=2) + "\n")

# Real Gaia DR3 motions; only image rendering and observation epoch are synthetic.
import csv
real_fields = []
for name, center in [("barnard", [269.45, 4.69]), ("ordinary", [180., 30.])]:
    rows = list(csv.DictReader(Path(f"tests/fixtures/epoch/gaia-dr3-{name}-field.csv").open()))
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = center
    wcs.wcs.crpix = [256.5, 256.5]
    wcs.wcs.cd = [[-6. / 3600, 0], [0, 6. / 3600]]
    stars = []
    for row in rows:
        state = [float(row[key]) if row[key] else 0. for key in
                 ["ra", "dec", "pmra", "pmdec", "parallax", "radial_velocity"]]
        ra, dec, pmra, pmdec, parallax, rv = state
        assert parallax > 0  # All 80 selected real rows satisfy this; no filtering.
        out = erfa.starpm(math.radians(ra), math.radians(dec), pmra * masrad / math.cos(math.radians(dec)),
                          pmdec * masrad, parallax / 1000, rv, 2451545., 16 * 365.25, 2451545., 30 * 365.25)
        observed = [math.degrees(out[0]), math.degrees(out[1])]
        pixel = wcs.all_world2pix([observed], 0)[0].tolist()
        assert all(0 <= x <= 511 for x in pixel)
        stars.append(dict(id=int(row["source_id"]), state=state, observed=observed, pixel=pixel,
                          magnitude=float(row["phot_g_mean_mag"]), missing_rv=not bool(row["radial_velocity"])))
    pm = np.array([math.hypot(s["state"][2], s["state"][3]) for s in stars])
    real_fields.append(dict(name=name, center=center, stars=stars,
                            median_pm_masyr=float(np.median(pm)), max_pm_masyr=float(np.max(pm))))
Path("tests/fixtures/epoch/real-gaia-fields.json").write_text(json.dumps(dict(oracle="Gaia DR3 TAP states; ERFA starpm + Astropy WCS pixels", fields=real_fields), indent=2) + "\n")
