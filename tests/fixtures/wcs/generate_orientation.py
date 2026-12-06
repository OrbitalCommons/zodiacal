"""Regenerate the CD orientation oracle with astropy 8.0.1."""
import json
import math
from pathlib import Path
import astropy
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

root = Path(__file__).parent
cases = {}
for name in ("wcs_pc_cdelt", "wcs_crota2", "wcs_tan_sip", "wcs_proj_tan",
             "wcs_proj_tan_sip_forward", "wcs_proj_tan_sip_inverse"):
    wcs = WCS(fits.getheader(root / (name + ".fits")))
    cd = wcs.pixel_scale_matrix
    det = cd[0, 0] * cd[1, 1] - cd[0, 1] * cd[1, 0]
    cases[name] = dict(rotation_deg=math.degrees(math.atan2(cd[0, 1], cd[1, 1])),
                       parity=1 if det > 0 else -1,
                       pixel_scales_deg=proj_plane_pixel_scales(wcs).tolist())
(root / "orientation.json").write_text(json.dumps(dict(astropy=astropy.__version__, cases=cases), indent=2) + "\n")
