//! Repartition native catalog partitions into disk-backed HEALPix cells.
use crate::build_from_excerpt_series::core_to_cell_star;
use crate::gaia_release::{self, GaiaRelease, Models};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use zodiacal::astrometry::{AstrometryModels, SourceModel};
use zodiacal::bundle::gaia_shard::{GaiaRecord, GaiaShard, write_gaia_shard};
use zodiacal::index::cell_builder::{CellStar, CellStarSource};

pub struct NativeCatalog {
    chunks: BTreeMap<u32, Vec<PathBuf>>,
    pub retained: Arc<Mutex<AstrometryModels>>,
}
impl NativeCatalog {
    pub fn prepare(
        input: &Path,
        scratch: &Path,
        release: GaiaRelease,
        depth: u8,
        mag_limit: f64,
        models: &Models,
    ) -> Result<Self, String> {
        if depth > 14 {
            return Err("native catalog cell depth must be <= 14 (u32 cell ids)".into());
        }
        std::fs::create_dir_all(scratch).map_err(|e| e.to_string())?;
        let files = gaia_release::files(input, release)?;
        if files.is_empty() {
            return Err("no catalog partitions found".into());
        }
        let mut chunks: BTreeMap<u32, Vec<PathBuf>> = BTreeMap::new();
        let mut retained = AstrometryModels::default();
        for (partition, file) in files.iter().enumerate() {
            let mut cells: BTreeMap<u32, Vec<GaiaRecord>> = BTreeMap::new();
            for row in gaia_release::read(file, release, mag_limit, models)? {
                let star = core_to_cell_star(&row.core, row.radial_velocity, row.ruwe);
                if !star.ra_rad.is_finite()
                    || !star.dec_rad.is_finite()
                    || !(0.0..std::f64::consts::TAU).contains(&star.ra_rad)
                    || star.dec_rad.abs() > std::f64::consts::FRAC_PI_2
                {
                    return Err(format!(
                        "invalid coordinates for source {}",
                        star.catalog_id
                    ));
                }
                if let Some((origin, model)) = row.model {
                    retained.sources.insert(
                        star.catalog_id,
                        SourceModel {
                            origin,
                            model_source_id: model.source_id,
                            solution_type: model.solution_type,
                            reference_flux_g: model.reference_flux_g,
                            astrometry: model.astrometry,
                        },
                    );
                }
                let cell = cdshealpix::nested::hash(depth, star.ra_rad, star.dec_rad) as u32;
                cells.entry(cell).or_default().push(star.gaia);
            }
            for (cell, mut records) in cells {
                let path = scratch.join(format!("{partition}-{cell}.zga"));
                let mut output = std::fs::File::create(&path).map_err(|e| e.to_string())?;
                write_gaia_shard(&mut output, cell as u64, &mut records)
                    .map_err(|e| e.to_string())?;
                chunks.entry(cell).or_default().push(path);
            }
        }
        Ok(Self {
            chunks,
            retained: Arc::new(Mutex::new(retained)),
        })
    }
}
impl CellStarSource for NativeCatalog {
    fn cell_count(&self) -> u32 {
        self.chunks
            .last_key_value()
            .map_or(0, |(&cell, _)| cell + 1)
    }
    fn stars_in_cell(&self, cell: u32) -> std::io::Result<Vec<CellStar>> {
        let mut stars = Vec::new();
        for path in self.chunks.get(&cell).into_iter().flatten() {
            let bytes = std::fs::read(path)?;
            let shard = GaiaShard::parse(&bytes)?;
            stars.extend(shard.records().iter().map(|&gaia| CellStar {
                catalog_id: gaia.source_id,
                ra_rad: gaia.ra.to_radians(),
                dec_rad: gaia.dec.to_radians(),
                mag: gaia.phot_g_mean_mag,
                gaia,
            }));
        }
        stars.sort_by_key(|star| star.catalog_id);
        if stars
            .windows(2)
            .any(|pair| pair[0].catalog_id == pair[1].catalog_id)
        {
            return Err(std::io::Error::other(
                "duplicate source id across catalog partitions",
            ));
        }
        Ok(stars)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_from_excerpt_series::{BuildFromExcerptSeriesConfig, OutputFormat, run};
    use starfield::Equatorial;
    use zodiacal::bundle::ZdclBundle;
    use zodiacal::solver::SkyRegion;

    #[test]
    fn real_dr4_native_partitions_build_a_readable_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("data/region=000/sector_000");
        std::fs::create_dir_all(&input).unwrap();
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet"),
            input.join("GaiaSource_000_001.parquet"),
        )
        .unwrap();
        let output = tmp.path().join("dr4");
        run(&BuildFromExcerptSeriesConfig {
            native_partitions: true,
            source_depth: None,
            release: GaiaRelease::Dr4,
            nss_dir: None,
            excerpt_dir: Some(tmp.path().join("data")),
            work_dir: tmp.path().join("work"),
            output_prefix: output,
            output_format: OutputFormat::Dir,
            mag_limit: 22.0,
            max_stars_per_cell: 100,
            cell_depth: 0,
            bands: 1,
            scale_lower_arcsec: 1.0,
            scale_upper_arcsec: 100000.0,
            quads_per_cell: 1000,
            max_reuse: 100,
            experiment: "real DR4 excerpt".into(),
            threads: None,
            prune_work_dir: false,
            manifest_save_interval_secs: 0,
        })
        .unwrap();
        let bundle = ZdclBundle::open(tmp.path().join("dr4.zdcl.bundle")).unwrap();
        let region = SkyRegion::from_degrees(
            Equatorial::new(44.0_f64.to_radians(), 10.0_f64.to_radians()),
            30.0,
        );
        let loaded = bundle.load_region(&region).unwrap();
        assert_eq!(loaded.gaia_records.len(), 8);
        assert!(loaded.gaia_records.iter().all(|r| r.ref_epoch == 2017.5));
        assert!(!loaded.fragments[0].quads.is_empty());
        assert_eq!(bundle.manifest().build_metadata.source.release, "Dr4");
        assert!(tmp.path().join("dr4.zdcl.bundle.nss.json").exists());
        for record in &loaded.gaia_records {
            assert_eq!(
                bundle
                    .gaia_get(record.source_id, None)
                    .unwrap()
                    .unwrap()
                    .source_id,
                record.source_id
            );
        }
    }

    #[test]
    fn duplicate_native_partitions_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("input");
        std::fs::create_dir(&input).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet");
        for name in ["one.parquet", "two.parquet"] {
            std::fs::copy(&fixture, input.join(name)).unwrap();
        }
        let source = NativeCatalog::prepare(
            &input,
            &tmp.path().join("scratch"),
            GaiaRelease::Dr4,
            0,
            22.0,
            &Models::new(),
        )
        .unwrap();
        assert!(
            source
                .chunks
                .keys()
                .any(|&cell| source.stars_in_cell(cell).is_err())
        );
    }
}
