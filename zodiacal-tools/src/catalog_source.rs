//! Repartition native catalog partitions into disk-backed HEALPix cells.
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
    pub counts: zodiacal::epoch::PropagationCounts,
}
impl NativeCatalog {
    pub fn prepare(
        input: Option<&Path>,
        scratch: &Path,
        release: GaiaRelease,
        depth: u8,
        mag_limit: f64,
        models: &Models,
        astrometry: &gaia_release::BuildAstrometry,
    ) -> Result<Self, String> {
        if depth > 14 {
            return Err("native catalog cell depth must be <= 14 (u32 cell ids)".into());
        }
        std::fs::create_dir_all(scratch).map_err(|e| e.to_string())?;
        astrometry.metadata(release)?;
        let files = if let Some(region) = &astrometry.region {
            region.files(input)?
        } else {
            gaia_release::files(input.ok_or("native catalog directory required")?, release)?
        };
        if files.is_empty() {
            return Err("no catalog partitions found".into());
        }
        let mut chunks: BTreeMap<u32, Vec<PathBuf>> = BTreeMap::new();
        let mut retained = AstrometryModels::default();
        let mut counts = zodiacal::epoch::PropagationCounts::default();
        for (partition, file) in files.iter().enumerate() {
            let mut cells: BTreeMap<u32, Vec<GaiaRecord>> = BTreeMap::new();
            for row in gaia_release::read_selection(
                file,
                release,
                mag_limit,
                models,
                astrometry.region.as_ref().map(|r| r.catalog_selection()),
            )? {
                let star = gaia_release::prepare_row(&row, astrometry)?;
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
                counts.observe(&star.gaia);
                if !astrometry.contains(&star) {
                    continue;
                }
                if star.gaia.flags & zodiacal::epoch::FLAG_NSS_FALLBACK == 0
                    && let Some((origin, model)) = row.model
                {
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
        if astrometry.region.is_some() && chunks.is_empty() {
            return Err("no stars in requested region after propagation".into());
        }
        Ok(Self {
            chunks,
            retained: Arc::new(Mutex::new(retained)),
            counts,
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
        let cfg = BuildFromExcerptSeriesConfig {
            astrometry: Default::default(),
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
        };
        run(&cfg).unwrap();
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

        let mut evolved = cfg;
        evolved.work_dir = tmp.path().join("work-2030");
        evolved.output_prefix = tmp.path().join("dr4-2030");
        evolved.astrometry.epoch = Some(zodiacal::epoch::EpochOptions::new(2030.0, 100.0).unwrap());
        run(&evolved).unwrap();
        let future = ZdclBundle::open(tmp.path().join("dr4-2030.zdcl.bundle")).unwrap();
        let data = future.load_region(&region).unwrap();
        assert_eq!(data.gaia_records.len(), 8);
        assert!(data.gaia_records.iter().all(|r| r.ref_epoch == 2030.0));
        let provenance = future
            .manifest()
            .build_metadata
            .source
            .astrometry
            .as_ref()
            .unwrap();
        assert_eq!(
            (provenance.catalog_epoch, provenance.position_epoch),
            (2017.5, 2030.0)
        );
        assert_eq!(
            data.fragments[0]
                .metadata
                .as_ref()
                .unwrap()
                .position_epoch(),
            2030.0
        );
    }

    #[test]
    fn epoch_propagation_precedes_cell_assignment() {
        use starfield::catalogs::gaia::{Dr3, common::traits::GaiaRelease as _};
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("input");
        std::fs::create_dir(&input).unwrap();
        let schema = Dr3::arrow_schema();
        let header = schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>()
            .join(",");
        let values = schema
            .fields()
            .iter()
            .map(|f| match f.name().as_str() {
                "source_id" | "solution_id" => "1",
                "ref_epoch" => "2016.0",
                "ra" => "44.999",
                "dec" => "0",
                "pmra" => "10000",
                "pmdec" => "0",
                "phot_g_mean_mag" => "10",
                _ if !f.is_nullable() => "0",
                _ => "",
            })
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(input.join("star.csv"), format!("{header}\n{values}\n")).unwrap();
        let original_cell = cdshealpix::nested::hash(5, 44.999_f64.to_radians(), 0.0) as u32;
        let settings = gaia_release::BuildAstrometry {
            epoch: Some(zodiacal::epoch::EpochOptions::new(2030.0, 100.0).unwrap()),
            ..Default::default()
        };
        let source = NativeCatalog::prepare(
            Some(&input),
            &tmp.path().join("scratch"),
            GaiaRelease::Dr3,
            5,
            22.0,
            &Models::new(),
            &settings,
        )
        .unwrap();
        assert_eq!(source.chunks.len(), 1);
        let (&cell, _) = source.chunks.first_key_value().unwrap();
        assert_ne!(cell, original_cell);
        let stars = source.stars_in_cell(cell).unwrap();
        assert_eq!(stars.len(), 1);
        assert_eq!(stars[0].gaia.ref_epoch, 2030.0);
        assert_eq!(
            cdshealpix::nested::hash(5, stars[0].ra_rad, stars[0].dec_rad) as u32,
            cell
        );
        assert!(source.stars_in_cell(original_cell).unwrap().is_empty());
    }

    #[test]
    fn pathological_row_builds_and_persists_fallback_counts() {
        use starfield::catalogs::gaia::{Dr3, common::traits::GaiaRelease as _};
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("input");
        std::fs::create_dir(&input).unwrap();
        let schema = Dr3::arrow_schema();
        let mut csv = schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>()
            .join(",")
            + "\n";
        for i in 0..8 {
            let values = schema
                .fields()
                .iter()
                .map(|f| match f.name().as_str() {
                    "source_id" => (i + 1).to_string(),
                    "solution_id" => "1".into(),
                    "ref_epoch" => "2016.0".into(),
                    "ra" => format!("{}", 44.0 + 0.01 * i as f64),
                    "dec" => format!("{}", 4.0 + 0.007 * ((i * i + 3) % 9) as f64),
                    "pmra" => "10".into(),
                    "pmdec" => "0".into(),
                    "parallax" => if i == 0 { "0.0002" } else { "5.0" }.into(),
                    "phot_g_mean_mag" => "10".into(),
                    _ if !f.is_nullable() => "0".into(),
                    _ => String::new(),
                })
                .collect::<Vec<String>>()
                .join(",");
            csv.push_str(&values);
            csv.push('\n');
        }
        let csv_path = input.join("stars.csv");
        std::fs::write(&csv_path, &csv).unwrap();
        let settings = gaia_release::BuildAstrometry {
            epoch: Some(zodiacal::epoch::EpochOptions::new(2030.0, 100.0).unwrap()),
            ..Default::default()
        };
        run(&BuildFromExcerptSeriesConfig {
            astrometry: settings.clone(),
            native_partitions: true,
            source_depth: None,
            release: GaiaRelease::Dr3,
            nss_dir: None,
            excerpt_dir: Some(input.clone()),
            work_dir: tmp.path().join("work"),
            output_prefix: tmp.path().join("bundle"),
            output_format: OutputFormat::Dir,
            mag_limit: 16.0,
            max_stars_per_cell: 100,
            cell_depth: 0,
            bands: 1,
            scale_lower_arcsec: 1.0,
            scale_upper_arcsec: 100000.0,
            quads_per_cell: 1000,
            max_reuse: 100,
            experiment: "pathological row".into(),
            threads: None,
            prune_work_dir: false,
            manifest_save_interval_secs: 0,
        })
        .unwrap();
        let bundle = ZdclBundle::open(tmp.path().join("bundle.zdcl.bundle")).unwrap();
        let counts = bundle
            .manifest()
            .build_metadata
            .source
            .astrometry
            .as_ref()
            .unwrap()
            .propagation
            .as_ref()
            .unwrap();
        assert_eq!(
            (
                counts.sources,
                counts.space_motion_fallback,
                counts.angular_only
            ),
            (8, 1, 1)
        );
        assert_ne!(
            bundle.gaia_get(1, None).unwrap().unwrap().flags
                & zodiacal::epoch::FLAG_SPACE_MOTION_FALLBACK,
            0
        );
        crate::build_from_shards::run(&crate::build_from_shards::BuildFromShardsConfig {
            astrometry: settings,
            release: GaiaRelease::Dr3,
            nss_dir: None,
            shards_dir: Some(input.clone()),
            output_prefix: tmp.path().join("resident"),
            mag_limit: 16.0,
            scale_lower_arcsec: 1.0,
            scale_upper_arcsec: 100000.0,
            max_quads: 1000,
            cell_depth: 0,
            threads: None,
        })
        .unwrap();
        let file =
            zodiacal::index::source::ZdclFile::open(&tmp.path().join("resident.zdcl")).unwrap();
        let metadata = zodiacal::index::source::IndexSource::metadata(&file).unwrap();
        assert_eq!(
            metadata
                .astrometry
                .as_ref()
                .unwrap()
                .propagation
                .as_ref()
                .unwrap(),
            counts
        );
        std::fs::write(&csv_path, csv.replace("2016.0", "2015.5")).unwrap();
        assert!(gaia_release::read(&csv_path, GaiaRelease::Dr3, 16.0, &Models::new()).is_err());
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
            Some(&input),
            &tmp.path().join("scratch"),
            GaiaRelease::Dr4,
            0,
            22.0,
            &Models::new(),
            &gaia_release::BuildAstrometry::default(),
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
