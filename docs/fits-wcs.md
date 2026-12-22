# FITS WCS headers

With the `fits` feature (enabled by default), `TanWcs` and `SipWcs` provide:

```rust
use zodiacal::geom::sip::SipWcs;

fn example(cards: &[fitsio_pure::header::Card]) -> Result<(), Box<dyn std::error::Error>> {
let sip = SipWcs::from_header(cards)?;
let keys = sip.to_wcs_keys()?;
let wcs_cards = keys.to_cards()?; // WCS cards only; for an existing image HDU
let image_cards = sip.to_header_cards()?; // also NAXIS, NAXIS1, NAXIS2
let recovered = SipWcs::from_header(&image_cards)?;
let _ = (wcs_cards, recovered);
Ok(())
}
```

`from_header` also normalizes tiled-compression image dimensions via fitsio-pure.
`TryFrom<&WcsKeys>` supports either WCS type, including keys parsed from an HDU
or an alternate WCS. Image dimensions must be present in `WcsKeys.naxes`.
`TanWcs` rejects SIP rather than discarding distortion; `SipWcs` also accepts
plain TAN as zero distortion. Errors are `geom::fits::WcsHeaderError`.
`to_header_cards()` is not a complete FITS HDU: it omits SIMPLE/BITPIX and data.
Remove previous WCS cards before inserting a new solution into an existing HDU.

## Conventions and limits

- Zodiacal pixel centers start at zero. FITS CRPIX starts at one. Conversion
  adds/subtracts one and **does not flip rows**. Dimensions remain pixel counts.
- CRVAL/CD are radians internally and degrees on export. CD, PC/CDELT and CROTA
  inputs are normalized by fitsio-pure. Degrees, radians, arcminutes and arcseconds
  are accepted for input celestial units.
- Two-axis RA/Dec TAN (optionally SIP) is supported, including swapped celestial
  axes and both CD determinant signs. Other projections, cubes, non-equatorial
  axes, lookup distortion and PV parameters are rejected explicitly.
- ICRS and FK5/J2000 are accepted, including Paper II's missing-key defaults.
  FK5/J2000 is treated as ICRS, a roughly 20 mas frame approximation, **not** a
  reference-frame transformation. Other frames or non-J2000 equinoxes are rejected.
  Export writes RADESYS=ICRS. Precision tests compare coordinates within the
  input frame; their numerical tolerance does not remove this frame approximation.
- LONPOLE must be 180 or absent with that default. At CRVAL2=90, require explicit
  LONPOLE=180. TAN fixes its celestial pole through CRVAL; finite LATPOLE values
  within [-90,90] are accepted. Export writes LONPOLE=180.
- SIP orders through nine retain every term with p+q ≤ order, including constants
  and linear terms. AP/BP supply an inverse starting estimate; Newton iteration
  solves the forward A/B equations. With no AP/BP, iteration starts from the
  undistorted offsets. Failure to converge returns None. This matches
  fitsio-pure 0.31.3's Newton-refined world_to_pixel; its separate
  world_to_pixel_sip_inverse method returns the raw AP/BP approximation.
- WCS names, alternate labels, original linear-keyword spelling, and frame metadata
  are not stored in TanWcs/SipWcs. Keep the original WcsKeys if those are needed.
  Dimensions and SIP coefficients round-trip exactly; angular conversion and
  FITS decimal serialization are subject to floating-point rounding.

## Orientation

`wcs.orientation()?` returns `FieldOrientation`:

- `rotation_deg`: position angle of increasing pixel Y, east of north,
  `atan2(CD1_2, CD2_2)` in degrees ([-180,180]).
- `parity`: +1 for a positive determinant, -1 for a reflected CD matrix.
- `pixel_scales_deg`: norms of the X and Y columns, in degrees/pixel, matching
  astropy's `proj_plane_pixel_scales`.

This describes the linear projection plane. For SIP it excludes distortion;
for shear the two axes need not be perpendicular. The existing `pixel_scale()`
is the area-equivalent scale, which need not equal either column norm.

## CLI output

```sh
zodiacal solve input.fits --index catalog.zdcl --output solved.fits
```

The CLI copies the input FITS file and replaces the first solved image HDU's
primary WCS with the TAN solution. It reverses its input row flip in CRPIX/CD,
so the header describes the original stored pixels. Existing destinations are
refused. PNG/JPEG output conversion is not supported by this option.

Pixels, scaling, compression and unrelated HDUs remain byte-identical. Headers
can grow, shifting byte offsets without changing the subsequent bytes. Old
primary CD/PC/CDELT/CROTA/SIP/PV/frame cards are removed; alternate WCSs are
preserved. The edited HDU's old CHECKSUM is removed because the header changed;
DATASUM remains valid. Other header metadata are retained.

## Validation

Vendored astropy 8.0.1 fixtures cover CD, PC/CDELT, CROTA and SIP with/without
inverse polynomials. All 258 forward points agree within 1e-9 degrees; inverse
grids agree within 1e-6 pixels. Solve-to-header tests exercise both parities.
On wcs_tan_sip.fits, including low-order terms reduces the maximum forward
component error from 3.958425668849e-5 degrees (142.5 mas) to
2.842170943040e-14 degrees. These are numerical transformation tests, not a
claim about measured sky-position accuracy.
