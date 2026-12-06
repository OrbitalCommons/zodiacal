//! Checked FITS TAN/SIP header conversion (`fits` feature).
//!
//! Only the pixel origin changes: FITS CRPIX = Zodiacal CRPIX + 1. No row
//! flip is implicit. Angular values are normalized to radians internally.
//! ICRS and FK5/J2000 headers are accepted; FK5/J2000 is treated as ICRS
//! (a frame approximation at roughly the 20 mas level), and exports say ICRS.
//! Other frames, projections, pole conventions and lookup distortions are
//! rejected. Names/alternate labels and the original CD/PC/CROTA spelling
//! are not retained; keep the original WcsKeys if those metadata matter.
use super::{
    sip::{SipWcs, zero_coeffs},
    tan::{TanWcs, WcsGeometryError},
};
use fitsio_pure::{
    header::Card,
    value::Value,
    wcs::{Celestial, LinearForm, Sip, SipPolynomial, WcsKeys},
};

#[derive(Debug)]
pub enum WcsHeaderError {
    Fits(fitsio_pure::Error),
    MissingWcs,
    Invalid(&'static str),
    Unsupported(&'static str),
    Geometry(WcsGeometryError),
}
impl std::fmt::Display for WcsHeaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fits(e) => write!(f, "FITS header: {e}"),
            Self::MissingWcs => write!(f, "header has no WCS"),
            Self::Invalid(s) => write!(f, "invalid WCS: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported WCS: {s}"),
            Self::Geometry(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for WcsHeaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fits(e) => Some(e),
            Self::Geometry(e) => Some(e),
            _ => None,
        }
    }
}
impl From<fitsio_pure::Error> for WcsHeaderError {
    fn from(e: fitsio_pure::Error) -> Self {
        Self::Fits(e)
    }
}
impl From<WcsGeometryError> for WcsHeaderError {
    fn from(e: WcsGeometryError) -> Self {
        Self::Geometry(e)
    }
}
type Result<T> = std::result::Result<T, WcsHeaderError>;

// A compressed image's NAXIS describes its storage table. Normalize ZNAXIS
// through fitsio-pure before using the image dimensions.
fn header_keys(cards: &[Card]) -> Result<WcsKeys> {
    let keys = if cards
        .iter()
        .any(|c| c.keyword_str() == "ZIMAGE" && c.value == Some(Value::Logical(true)))
    {
        let hdu = fitsio_pure::hdu::Hdu::from_cards(cards.to_vec(), 0, 0)?;
        WcsKeys::from_hdu(&hdu, None)?
    } else {
        WcsKeys::from_cards(cards, None)?
    };
    keys.ok_or(WcsHeaderError::MissingWcs)
}

fn unit(unit: &str) -> Result<f64> {
    match unit.trim() {
        "" | "deg" => Ok(std::f64::consts::PI / 180.0),
        "rad" => Ok(1.0),
        "arcsec" => Ok(std::f64::consts::PI / (180.0 * 3600.0)),
        "arcmin" => Ok(std::f64::consts::PI / (180.0 * 60.0)),
        _ => Err(WcsHeaderError::Unsupported("angular unit")),
    }
}
fn read_tan(k: &WcsKeys) -> Result<TanWcs> {
    if k.naxis() != 2
        || k.naxes.len() != 2
        || k.crpix.len() != 2
        || k.crval.len() != 2
        || k.cd.len() != 4
        || k.cunit.len() != 2
    {
        return Err(WcsHeaderError::Invalid(
            "exactly two image and WCS axes required",
        ));
    }
    if k.naxes.iter().any(|&v| v as u128 > (1u128 << 53)) {
        return Err(WcsHeaderError::Invalid(
            "image dimensions cannot be represented",
        ));
    }
    let c = k
        .celestial
        .as_ref()
        .ok_or(WcsHeaderError::Unsupported("non-celestial axes"))?;
    if c.projection != "TAN"
        || c.lon >= 2
        || c.lat >= 2
        || c.lon == c.lat
        || !matches!(k.ctype[c.lon].as_str(), "RA---TAN" | "RA---TAN-SIP")
        || !matches!(k.ctype[c.lat].as_str(), "DEC--TAN" | "DEC--TAN-SIP")
    {
        return Err(WcsHeaderError::Unsupported(
            "only two-axis RA/Dec TAN is supported",
        ));
    }
    match k.radesys_or_default() {
        Some("ICRS") if k.equinox.is_none_or(|e| e == 2000.0) => {}
        Some("FK5") if k.equinox_or_default() == Some(2000.0) => {}
        _ => {
            return Err(WcsHeaderError::Unsupported(
                "reference frame (ICRS or FK5/J2000 required)",
            ));
        }
    }
    if !k.pv.is_empty() || !k.distortion.is_empty() {
        return Err(WcsHeaderError::Unsupported(
            "PV parameters or lookup distortion",
        ));
    }
    if k.lonpole.is_some_and(|p| p != 180.0)
        || k.latpole
            .is_some_and(|p| !p.is_finite() || !(-90.0..=90.0).contains(&p))
    {
        return Err(WcsHeaderError::Unsupported("celestial pole convention"));
    }
    let factors = [unit(&k.cunit[c.lon])?, unit(&k.cunit[c.lat])?];
    let wcs = TanWcs {
        crval: [k.crval[c.lon] * factors[0], k.crval[c.lat] * factors[1]],
        crpix: [k.crpix[0] - 1.0, k.crpix[1] - 1.0],
        cd: [
            [
                k.cd[c.lon * 2] * factors[0],
                k.cd[c.lon * 2 + 1] * factors[0],
            ],
            [
                k.cd[c.lat * 2] * factors[1],
                k.cd[c.lat * 2 + 1] * factors[1],
            ],
        ],
        image_size: [k.naxes[0] as f64, k.naxes[1] as f64],
    };
    wcs.geometric_center_axes()?;
    // At the north pole the FITS default LONPOLE is 0, whereas our east/north
    // basis uses 180. Require the explicit value in that special case.
    if wcs.crval[1] == std::f64::consts::FRAC_PI_2 && k.lonpole.is_none() {
        return Err(WcsHeaderError::Unsupported(
            "north-pole TAN requires explicit LONPOLE=180",
        ));
    }
    Ok(wcs)
}

impl TryFrom<&WcsKeys> for TanWcs {
    type Error = WcsHeaderError;
    fn try_from(k: &WcsKeys) -> Result<Self> {
        if k.sip.is_some() || k.ctype.iter().any(|s| s.ends_with("-SIP")) {
            return Err(WcsHeaderError::Unsupported(
                "SIP distortion requires SipWcs",
            ));
        }
        read_tan(k)
    }
}
impl TanWcs {
    pub fn from_header(cards: &[Card]) -> Result<Self> {
        Self::try_from(&header_keys(cards)?)
    }
    pub fn to_wcs_keys(&self) -> Result<WcsKeys> {
        self.geometric_center_axes()?;
        if self
            .image_size
            .iter()
            .any(|v| *v > (1u64 << 53) as f64 || *v >= usize::MAX as f64)
        {
            return Err(WcsHeaderError::Invalid(
                "image dimensions cannot be represented",
            ));
        }
        Ok(WcsKeys {
            alt: None,
            wcsname: None,
            naxes: self.image_size.map(|v| v as usize).to_vec(),
            ctype: vec!["RA---TAN".into(), "DEC--TAN".into()],
            cunit: vec!["deg".into(), "deg".into()],
            crpix: self.crpix.map(|v| v + 1.0).to_vec(),
            crval: self.crval.map(f64::to_degrees).to_vec(),
            cd: self.cd.iter().flatten().map(|v| v.to_degrees()).collect(),
            form: LinearForm::Cd,
            cdelt: vec![1.0; 2],
            pc: self.cd.iter().flatten().map(|v| v.to_degrees()).collect(),
            crota: None,
            celestial: Some(Celestial {
                lon: 0,
                lat: 1,
                projection: "TAN".into(),
            }),
            lonpole: Some(180.0),
            latpole: None,
            pv: vec![],
            radesys: Some("ICRS".into()),
            equinox: None,
            sip: None,
            distortion: vec![],
            ignored: vec![],
        })
    }
    /// WCS and NAXIS/NAXIS1/NAXIS2 cards for a round-trippable image header.
    /// These are not a complete primary HDU: supply SIMPLE/BITPIX and image data.
    /// When editing an existing image, use `to_wcs_keys()?.to_cards()` instead
    /// to leave structural cards untouched. Remove the old WCS before inserting.
    pub fn to_header_cards(&self) -> Result<Vec<Card>> {
        image_cards(&self.to_wcs_keys()?)
    }
}
fn image_cards(k: &WcsKeys) -> Result<Vec<Card>> {
    let mut cards = vec![
        Card::new("NAXIS", Value::Integer(2))?,
        Card::new("NAXIS1", Value::Integer(k.naxes[0] as i64))?,
        Card::new("NAXIS2", Value::Integer(k.naxes[1] as i64))?,
    ];
    cards.extend(k.to_cards()?);
    Ok(cards)
}
fn read_poly(p: &SipPolynomial) -> Result<Vec<Vec<f64>>> {
    if p.order > 9 {
        return Err(WcsHeaderError::Unsupported("SIP order greater than 9"));
    }
    let mut out = zero_coeffs(p.order);
    for &(i, j, v) in &p.coefficients {
        if i > p.order || j > p.order - i || !v.is_finite() {
            return Err(WcsHeaderError::Invalid("SIP coefficient"));
        }
        out[i][j] = v;
    }
    Ok(out)
}
fn write_poly(coeffs: &[Vec<f64>], order: usize) -> Result<SipPolynomial> {
    if order > 9 {
        return Err(WcsHeaderError::Unsupported("SIP order greater than 9"));
    }
    let mut coefficients = vec![];
    for (p, row) in coeffs.iter().enumerate() {
        for (q, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(WcsHeaderError::Invalid("non-finite SIP coefficient"));
            }
            if v != 0.0 {
                if p > order || q > order - p {
                    return Err(WcsHeaderError::Invalid(
                        "nonzero coefficient outside SIP order",
                    ));
                }
                coefficients.push((p, q, v));
            }
        }
    }
    Ok(SipPolynomial {
        order,
        coefficients,
    })
}
impl TryFrom<&WcsKeys> for SipWcs {
    type Error = WcsHeaderError;
    fn try_from(k: &WcsKeys) -> Result<Self> {
        let tan = read_tan(k)?;
        let Some(s) = &k.sip else {
            if k.ctype.iter().any(|s| s.ends_with("-SIP")) {
                return Err(WcsHeaderError::Invalid("missing SIP polynomials"));
            }
            return Ok(Self::from_tan(tan, 0));
        };
        Ok(Self {
            tan,
            a: read_poly(&s.a)?,
            b: read_poly(&s.b)?,
            a_order: s.a.order,
            b_order: s.b.order,
            ap: s
                .ap
                .as_ref()
                .map(read_poly)
                .transpose()?
                .unwrap_or_default(),
            bp: s
                .bp
                .as_ref()
                .map(read_poly)
                .transpose()?
                .unwrap_or_default(),
            ap_order: s.ap.as_ref().map_or(0, |p| p.order),
            bp_order: s.bp.as_ref().map_or(0, |p| p.order),
        })
    }
}
impl SipWcs {
    pub fn from_header(cards: &[Card]) -> Result<Self> {
        Self::try_from(&header_keys(cards)?)
    }
    pub fn to_wcs_keys(&self) -> Result<WcsKeys> {
        let mut k = self.tan.to_wcs_keys()?;
        k.sip = Some(Sip {
            a: write_poly(&self.a, self.a_order)?,
            b: write_poly(&self.b, self.b_order)?,
            ap: if self.ap.is_empty() {
                None
            } else {
                Some(write_poly(&self.ap, self.ap_order)?)
            },
            bp: if self.bp.is_empty() {
                None
            } else {
                Some(write_poly(&self.bp, self.bp_order)?)
            },
        });
        k.ctype = vec!["RA---TAN-SIP".into(), "DEC--TAN-SIP".into()];
        Ok(k)
    }
    /// WCS plus image-dimension cards; see [`TanWcs::to_header_cards`].
    pub fn to_header_cards(&self) -> Result<Vec<Card>> {
        image_cards(&self.to_wcs_keys()?)
    }
}
