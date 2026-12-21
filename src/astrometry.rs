//! Retained nonlinear astrometry, evaluated for an observation before solving.
//!
//! Load a fragment and its DR4 model sidecar, then call prepare_fragment at
//! the observation epoch before constructing an Index. The returned fragment
//! has epoch-specific positions, regenerated quad codes and zero PM, so
//! solve/refit do not apply the catalog motion a second time.
//! Region selection still uses catalog positions: expand loading regions to
//! cover expected motion. VIM ratios are calibrated G-band F(t)/reference F.

use crate::geom::sphere::{propagate_pm, radec_to_xyz, star_coords, star_midpoint};
use crate::index::IndexFragment;
use serde::{Deserialize, Serialize};
pub use starfield::coordinates::nonlinear::{
    MotionError, NonlinearAstrometry, NonlinearMotion, PhotocentreOrbit,
};
use std::collections::BTreeMap;
use std::{io, path::Path};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceModel {
    pub origin: String,
    pub model_source_id: u64,
    pub solution_type: String,
    pub reference_flux_g: Option<f64>,
    pub astrometry: NonlinearAstrometry,
}

/// Versioned DR4-only model sidecar. Keys are consolidated gaia_source IDs;
/// model_source_id preserves the winning_source_id_astro join.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstrometryModels {
    pub schema_version: u32,
    pub release: String,
    pub sources: BTreeMap<u64, SourceModel>,
}
/// Retained catalog models and per-observation calibrated VIM flux ratios.
#[derive(Clone, Copy)]
pub struct AstrometryInputs<'a> {
    pub models: &'a AstrometryModels,
    pub flux_ratios: &'a BTreeMap<u64, f64>,
}

impl Default for AstrometryModels {
    fn default() -> Self {
        Self {
            schema_version: 1,
            release: "Dr4".into(),
            sources: BTreeMap::new(),
        }
    }
}
impl AstrometryModels {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let models: Self =
            serde_json::from_reader(std::fs::File::open(path)?).map_err(io::Error::other)?;
        models.validate()?;
        Ok(models)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(io::Error::other)?;
        std::fs::write(path, bytes)
    }
    fn validate(&self) -> io::Result<()> {
        if self.schema_version != 1 || self.release != "Dr4" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected DR4 astrometry sidecar schema 1",
            ));
        }
        for model in self.sources.values() {
            model
                .astrometry
                .position_at(model.astrometry.ref_epoch, Some(1.0))
                .map_err(io::Error::other)?;
        }
        Ok(())
    }
    /// Evaluate retained models and linear sources; regenerate quad geometry.
    /// Missing/invalid VIM flux fails explicitly, including at the reference epoch.
    /// The input is consumed so an error cannot leave a partly mutated caller index.
    pub fn prepare_fragment(
        &self,
        mut fragment: IndexFragment,
        epoch: f64,
        flux_ratios: &BTreeMap<u64, f64>,
    ) -> io::Result<IndexFragment> {
        self.validate()?;
        if !epoch.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "non-finite observation epoch",
            ));
        }
        for star in &mut fragment.stars {
            let (ra, dec) = if let Some(model) = self.sources.get(&star.catalog_id) {
                let p = model
                    .astrometry
                    .position_at(epoch, flux_ratios.get(&star.catalog_id).copied())
                    .map_err(|e| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("source {}: {e}", star.catalog_id),
                        )
                    })?;
                (p.ra, p.dec)
            } else {
                propagate_pm(
                    star.ra,
                    star.dec,
                    star.pmra,
                    star.pmdec,
                    star.ref_epoch,
                    epoch,
                )
            };
            if !ra.is_finite() || !dec.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid propagated position",
                ));
            }
            star.ra = ra;
            star.dec = dec;
            star.pmra = 0.0;
            star.pmdec = 0.0;
            star.ref_epoch = epoch;
        }
        if let Some(astrometry) = fragment
            .metadata
            .as_mut()
            .and_then(|m| m.astrometry.as_mut())
        {
            astrometry.position_epoch = epoch;
        }
        fragment.codes.clear();
        for quad in &mut fragment.quads {
            if quad.star_ids.iter().any(|&i| i >= fragment.stars.len()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid quad star index",
                ));
            }
            let xyz = quad
                .star_ids
                .map(|i| radec_to_xyz(fragment.stars[i].ra, fragment.stars[i].dec));
            let mid = star_midpoint(xyz[0], xyz[1]);
            if xyz.iter().any(|&p| star_coords(p, mid).is_none())
                || xyz[0]
                    .iter()
                    .zip(xyz[1])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    < 1e-30
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "degenerate propagated quad",
                ));
            }
            let (code, ids, _) = crate::quads::compute_canonical_code(&xyz, quad.star_ids);
            if code.iter().any(|x| !x.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite propagated quad",
                ));
            }
            quad.star_ids = ids;
            fragment.codes.push(code);
        }
        Ok(fragment)
    }
}

/// Load a legacy/v3 index plus its .gaia and .nss.json companions at an epoch.
/// The Gaia sidecar supplies linear proper motions; the NSS sidecar overrides
/// them only where a complete nonlinear model is retained.
pub fn load_index_at(
    path: &Path,
    epoch: f64,
    flux_ratios: &BTreeMap<u64, f64>,
) -> io::Result<crate::index::Index> {
    let mut fragment = crate::index::source::ZdclFile::open(path)?.load_full()?;
    let gaia_path = path.with_extension("zdcl.gaia");
    if gaia_path.exists() {
        let sidecar = crate::refinement::SidecarReader::open(&gaia_path)?;
        for star in &mut fragment.stars {
            if let Some(record) = sidecar.get(star.catalog_id) {
                star.pmra = record.pmra;
                star.pmdec = record.pmdec;
                star.ref_epoch = record.ref_epoch;
            }
        }
    }
    let model_path = path.with_extension("zdcl.nss.json");
    let models = if model_path.exists() {
        AstrometryModels::load(model_path)?
    } else {
        AstrometryModels::default()
    };
    Ok(models
        .prepare_fragment(fragment, epoch, flux_ratios)?
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{Index, IndexStar};
    use crate::quads::Quad;
    fn fragment() -> IndexFragment {
        IndexFragment {
            stars: vec![
                IndexStar::without_pm(1, 1.0, 0.4, 10.0),
                IndexStar::without_pm(2, 1.001, 0.401, 11.0),
                IndexStar::without_pm(3, 1.0002, 0.4005, 12.0),
                IndexStar::without_pm(4, 1.0007, 0.4002, 13.0),
            ],
            quads: vec![Quad {
                star_ids: [0, 1, 2, 3],
            }],
            codes: vec![[0.0; 4]],
            scale_lower: 1e-5,
            scale_upper: 0.01,
            metadata: None,
        }
    }
    fn models() -> AstrometryModels {
        let mut models = AstrometryModels::default();
        models.sources.insert(
            1,
            SourceModel {
                origin: "nss_acceleration_astro".into(),
                model_source_id: 1,
                solution_type: "JerkColour".into(),
                reference_flux_g: None,
                astrometry: NonlinearAstrometry {
                    ra_rad: 1.0,
                    dec_rad: 0.4,
                    ref_epoch: 2017.5,
                    proper_motion: [20.0, 10.0],
                    motion: NonlinearMotion::Acceleration {
                        acceleration: [100.0, -20.0],
                        jerk: [0.0; 2],
                    },
                },
            },
        );
        models
    }
    #[test]
    fn models_round_trip_and_refresh_geometry_without_double_motion() {
        let models = models();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");
        models.save(&path).unwrap();
        let models = AstrometryModels::load(&path).unwrap();
        let prepared = models
            .prepare_fragment(fragment(), 2020.0, &BTreeMap::new())
            .unwrap();
        let expected = models.sources[&1]
            .astrometry
            .position_at(2020.0, None)
            .unwrap();
        assert_eq!(prepared.stars[0].ra, expected.ra);
        assert_eq!(prepared.stars[0].dec, expected.dec);
        assert_eq!(prepared.stars[0].ref_epoch, 2020.0);
        assert_eq!(prepared.stars[0].pmra, 0.0);
        assert_ne!(prepared.codes[0], [0.0; 4]);
        let index = Index::from(prepared);
        let p = radec_to_xyz(expected.ra, expected.dec);
        assert_eq!(index.star_tree.nearest(&p).unwrap().index, 0);
    }
    #[test]
    fn vim_missing_flux_is_an_error_not_linear_fallback() {
        let mut models = models();
        models.sources.get_mut(&1).unwrap().astrometry.motion = NonlinearMotion::Vim {
            offset: [100.0, 0.0],
            derivative: [0.0; 2],
        };
        assert!(
            models
                .prepare_fragment(fragment(), 2017.5, &BTreeMap::new())
                .is_err()
        );
        let flux = BTreeMap::from([(1, 2.0)]);
        let result = models.prepare_fragment(fragment(), 2017.5, &flux).unwrap();
        assert!(result.stars[0].ra < 1.0);
    }
}
