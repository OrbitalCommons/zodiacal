//! Catalog-state propagation before spatial partitioning and quad construction.
//!
//! Epochs and proper motions use Julian years of TCB. This is a barycentric
//! catalog update, not an observer-dependent apparent-place calculation.
use crate::bundle::gaia_shard::GaiaRecord;
use serde::{Deserialize, Serialize};
use std::io;

const MAS_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3_600_000.0);
/// Position was explicitly propagated during index construction.
pub const FLAG_EPOCH_PROPAGATED: u32 = 1 << 8;
/// No complete proper motion: position held fixed, uncertainty floor applied.
pub const FLAG_MISSING_MOTION: u32 = 1 << 9;
/// Position is a nonlinear prediction; retain its model companion.
pub const FLAG_NONLINEAR_POSITION: u32 = 1 << 10;
/// Distance is unavailable/unreliable, or full space-motion transport failed.
pub const FLAG_ANGULAR_ONLY: u32 = 1 << 11;
/// SOFA could not transport a physically plausible full space-motion state.
pub const FLAG_SPACE_MOTION_FALLBACK: u32 = 1 << 12;
/// A retained NSS model failed; this is a linear catalog prediction instead.
pub const FLAG_NSS_FALLBACK: u32 = 1 << 13;

/// Counts over magnitude-selected input rows, before spatial brightness caps.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PropagationCounts {
    pub sources: u64,
    pub missing_motion: u64,
    pub angular_only: u64,
    pub space_motion_fallback: u64,
    pub nonlinear: u64,
    pub nonlinear_fallback: u64,
}
impl PropagationCounts {
    pub fn observe(&mut self, record: &GaiaRecord) {
        self.sources += 1;
        for (count, flag) in [
            (&mut self.missing_motion, FLAG_MISSING_MOTION),
            (&mut self.angular_only, FLAG_ANGULAR_ONLY),
            (&mut self.space_motion_fallback, FLAG_SPACE_MOTION_FALLBACK),
            (&mut self.nonlinear, FLAG_NONLINEAR_POSITION),
            (&mut self.nonlinear_fallback, FLAG_NSS_FALLBACK),
        ] {
            *count += u64::from(record.flags & flag != 0);
        }
    }
}

/// Requested target-epoch cone and conservative catalog-selection budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexRegion {
    pub ra_deg: f64,
    pub dec_deg: f64,
    pub radius_deg: f64,
    pub catalog_radius_deg: f64,
    pub max_expected_pm_arcsec_per_year: f64,
    pub catalog_margin_arcsec: f64,
}

/// Provenance stored in index JSON headers and bundle manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexAstrometry {
    pub catalog: String,
    pub release: String,
    /// Catalog reference epoch, Julian TCB years.
    pub catalog_epoch: f64,
    /// Epoch of the stored positions, Julian TCB years.
    pub position_epoch: f64,
    /// Assumed missing-PM dispersion (mas/year), not a Gaia measurement.
    pub missing_pm_sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub propagation: Option<PropagationCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<IndexRegion>,
}
impl IndexAstrometry {
    pub fn gaia(release: &str, options: Option<EpochOptions>) -> io::Result<Self> {
        let catalog_epoch = match release {
            "Dr3" => 2016.0,
            "Dr4" => 2017.5,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unsupported Gaia release; supply explicit catalog epoch metadata",
                ));
            }
        };
        if let Some(options) = options {
            EpochOptions::new(options.epoch, options.missing_pm_sigma)?;
        }
        Ok(Self {
            catalog: "Gaia".into(),
            release: release.into(),
            catalog_epoch,
            position_epoch: options.map_or(catalog_epoch, |o| o.epoch),
            missing_pm_sigma: options.map(|o| o.missing_pm_sigma),
            propagation: None,
            region: None,
        })
    }
    pub fn validate(&self) -> io::Result<()> {
        if !self.catalog_epoch.is_finite()
            || !self.position_epoch.is_finite()
            || self
                .missing_pm_sigma
                .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid index astrometry metadata",
            ));
        }
        if let Some(region) = &self.region {
            let values = [
                region.ra_deg,
                region.dec_deg,
                region.radius_deg,
                region.catalog_radius_deg,
                region.max_expected_pm_arcsec_per_year,
                region.catalog_margin_arcsec,
            ];
            if values.iter().any(|v| !v.is_finite())
                || !(0.0..360.0).contains(&region.ra_deg)
                || region.dec_deg.abs() > 90.0
                || region.radius_deg <= 0.0
                || region.catalog_radius_deg < region.radius_deg
                || region.catalog_radius_deg > 180.0
                || region.max_expected_pm_arcsec_per_year < 0.0
                || region.catalog_margin_arcsec < 0.0
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid index region metadata",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EpochOptions {
    pub epoch: f64,
    pub missing_pm_sigma: f64,
}
impl EpochOptions {
    pub fn new(epoch: f64, missing_pm_sigma: f64) -> io::Result<Self> {
        if !epoch.is_finite() || !missing_pm_sigma.is_finite() || missing_pm_sigma < 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "epoch must be finite; missing-PM sigma must be finite and nonnegative",
            ));
        }
        Ok(Self {
            epoch,
            missing_pm_sigma,
        })
    }
}

/// Parse a Julian TCB year or an ISO date at 00:00 TCB (explicitly not UTC).
pub fn parse_epoch(value: &str) -> Result<f64, String> {
    if let Ok(year) = value.parse::<f64>() {
        return year
            .is_finite()
            .then_some(year)
            .ok_or_else(|| "epoch must be finite".into());
    }
    let date = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d").map_err(|e| e.to_string())?;
    let origin = chrono::NaiveDate::from_ymd_opt(2000, 1, 1).unwrap();
    Ok(2000.0 + (date.signed_duration_since(origin).num_days() as f64 - 0.5) / 365.25)
}

/// Transport a Gaia state to a target epoch. Finite positive parallax uses
/// SOFA's relativistic catalog-state transport, including RV/perspective terms.
/// Unknown/unreliable distance uses rectilinear unit-sphere tangent motion with no invented
/// distance. Unknown RV is assumed zero for transport and remains missing.
/// Position sigmas grow using independent PM errors; full covariance is absent.
/// Missing PM stays fixed, with the configured uncertainty floor and flag.
pub fn propagate_record(record: &GaiaRecord, options: EpochOptions) -> io::Result<GaiaRecord> {
    EpochOptions::new(options.epoch, options.missing_pm_sigma)?;
    if !record.ref_epoch.is_finite()
        || !record.ra.is_finite()
        || !record.dec.is_finite()
        || !(0.0..360.0).contains(&record.ra)
        || record.dec.abs() > 90.0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid catalog position or epoch",
        ));
    }
    let mut out = *record;
    let dt = options.epoch - record.ref_epoch;
    if !dt.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "epoch interval overflow",
        ));
    }
    let has_pm = record.pmra.is_finite() && record.pmdec.is_finite();
    if has_pm && dt != 0.0 {
        let ra = record.ra.to_radians();
        let dec = record.dec.to_radians();
        let mut transported = false;
        if record.parallax.is_finite() && record.parallax >= 0.0001 && dec.cos().abs() > 1e-15 {
            let result = sofars::astro::starpm(
                ra,
                dec,
                record.pmra * MAS_TO_RAD / dec.cos(),
                record.pmdec * MAS_TO_RAD,
                record.parallax / 1000.0,
                if record.radial_velocity.is_finite() {
                    record.radial_velocity
                } else {
                    0.0
                },
                2451545.0,
                (record.ref_epoch - 2000.0) * 365.25,
                2451545.0,
                (options.epoch - 2000.0) * 365.25,
            );
            if let Ok((state, 0)) = result
                && state.iter().all(|value| value.is_finite())
            {
                transported = true;
                out.ra = state[0].to_degrees();
                out.dec = state[1].to_degrees();
                out.pmra = state[2] * state[1].cos() / MAS_TO_RAD;
                out.pmdec = state[3] / MAS_TO_RAD;
                out.parallax = state[4] * 1000.0;
                if record.radial_velocity.is_finite() {
                    out.radial_velocity = state[5];
                }
            } else {
                out.flags |= FLAG_SPACE_MOTION_FALLBACK;
            }
        }
        if !transported {
            out.flags |= FLAG_ANGULAR_ONLY;
            let r = [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
            let east = [-ra.sin(), ra.cos(), 0.0];
            let north = [-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos()];
            let v: [f64; 3] = std::array::from_fn(|i| {
                MAS_TO_RAD * (record.pmra * east[i] + record.pmdec * north[i])
            });
            let p: [f64; 3] = std::array::from_fn(|i| r[i] + dt * v[i]);
            let norm = p[0].hypot(p[1]).hypot(p[2]);
            let q = p.map(|x| x / norm);
            let ra2 = q[1].atan2(q[0]).rem_euclid(std::f64::consts::TAU);
            let dec2 = q[2].atan2(q[0].hypot(q[1]));
            let e2 = [-ra2.sin(), ra2.cos(), 0.0];
            let n2 = [-dec2.sin() * ra2.cos(), -dec2.sin() * ra2.sin(), dec2.cos()];
            out.ra = ra2.to_degrees();
            out.dec = dec2.to_degrees();
            out.pmra = (0..3).map(|i| v[i] * e2[i]).sum::<f64>() / norm / MAS_TO_RAD;
            out.pmdec = (0..3).map(|i| v[i] * n2[i]).sum::<f64>() / norm / MAS_TO_RAD;
        }
    }
    if !has_pm {
        out.flags |= FLAG_MISSING_MOTION;
        out.flags &= !GaiaRecord::FLAG_HAS_PM;
    }
    for (sigma, motion_sigma) in [
        (&mut out.sigma_ra, record.sigma_pmra),
        (&mut out.sigma_dec, record.sigma_pmdec),
    ] {
        let prior = if has_pm {
            motion_sigma as f64
        } else {
            options.missing_pm_sigma
        };
        if prior.is_finite() && prior >= 0.0 {
            let initial = if sigma.is_finite() && *sigma >= 0.0 {
                *sigma as f64
            } else if !has_pm {
                0.0
            } else {
                f64::NAN
            };
            let grown = initial.hypot(dt * prior);
            if grown.is_infinite() || grown > f32::MAX as f64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "positional uncertainty overflow",
                ));
            }
            *sigma = grown as f32;
        } else if has_pm && dt != 0.0 {
            *sigma = f32::NAN;
        }
    }
    out.ref_epoch = options.epoch;
    out.flags |= FLAG_EPOCH_PROPAGATED;
    if !out.ra.is_finite()
        || !out.dec.is_finite()
        || !out.pmra.is_finite() && has_pm
        || !out.pmdec.is_finite() && has_pm
    {
        return Err(io::Error::other("non-finite propagated catalog state"));
    }
    Ok(out)
}
