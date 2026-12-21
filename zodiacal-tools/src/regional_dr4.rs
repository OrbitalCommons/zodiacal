//! Motion-safe catalog selection, followed by exact target-epoch clipping.
use starfield::catalogs::gaia::dr4::{
    Dr4PartitionIndex, SkySelection, partitions::DEFAULT_MARGIN_RAD,
};
use starfield::data::source_utils::datastore::Datastore;
use std::{
    path::{Path, PathBuf},
    str::FromStr,
};
use zodiacal::epoch::{EpochOptions, IndexRegion};

#[derive(Debug, Clone)]
pub struct ConeSpec {
    ra: f64,
    dec: f64,
    radius: f64,
}
impl FromStr for ConeSpec {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        let values = value
            .split(',')
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        if values.len() != 3
            || values.iter().any(|v| !v.is_finite())
            || values[1].abs() > 90.0
            || !(0.0..=180.0).contains(&values[2])
            || values[2] == 0.0
        {
            return Err(
                "expected RA,DEC,RADIUS in degrees, with -90<=DEC<=90 and 0<RADIUS<=180".into(),
            );
        }
        Ok(Self {
            ra: values[0].rem_euclid(360.0),
            dec: values[1],
            radius: values[2],
        })
    }
}
#[derive(Debug, Clone, clap::Args)]
pub struct RegionArgs {
    /// DR4 cone at the target epoch: RA,DEC,RADIUS in degrees.
    #[arg(long, value_name = "RA,DEC,RADIUS")]
    region_cone: Option<ConeSpec>,
    /// Bound on expected angular motion in arcsec/year, used before catalog selection.
    #[arg(long, default_value_t = 10.4)]
    max_expected_pm: f64,
    /// Directory holding ESA _data_file_sizes.txt and _MD5SUM.txt. Otherwise
    /// read them from the input GaiaSource directory, or fetch through Datastore.
    #[arg(long, requires = "region_cone")]
    dr4_index_dir: Option<PathBuf>,
}
impl RegionArgs {
    pub fn settings(&self, epoch: Option<EpochOptions>) -> Result<Option<RegionalBuild>, String> {
        self.region_cone
            .as_ref()
            .map(|cone| {
                RegionalBuild::new(
                    cone.clone(),
                    self.max_expected_pm,
                    epoch,
                    self.dr4_index_dir.clone(),
                )
            })
            .transpose()
    }
}
#[derive(Debug, Clone)]
pub struct RegionalBuild {
    requested: SkySelection,
    catalog: SkySelection,
    index_dir: Option<PathBuf>,
    pub provenance: IndexRegion,
}
impl RegionalBuild {
    pub fn new(
        cone: ConeSpec,
        max_pm: f64,
        epoch: Option<EpochOptions>,
        index_dir: Option<PathBuf>,
    ) -> Result<Self, String> {
        if !max_pm.is_finite() || max_pm < 0.0 {
            return Err("--max-expected-pm must be finite and nonnegative (arcsec/year)".into());
        }
        let reference = zodiacal::epoch::IndexAstrometry::gaia("Dr4", None)
            .map_err(|e| e.to_string())?
            .catalog_epoch;
        if let Some(options) = epoch {
            EpochOptions::new(options.epoch, options.missing_pm_sigma)
                .map_err(|e| e.to_string())?;
        }
        let dt = epoch.map_or(0.0, |e| (e.epoch - reference).abs());
        let radius =
            (cone.radius + max_pm / 3600.0 * dt + DEFAULT_MARGIN_RAD.to_degrees()).min(180.0);
        Ok(Self {
            requested: SkySelection::cone(cone.ra, cone.dec, cone.radius),
            catalog: SkySelection::cone(cone.ra, cone.dec, radius),
            index_dir,
            provenance: IndexRegion {
                ra_deg: cone.ra,
                dec_deg: cone.dec,
                radius_deg: cone.radius,
                catalog_radius_deg: radius,
                max_expected_pm_arcsec_per_year: max_pm,
                catalog_margin_arcsec: DEFAULT_MARGIN_RAD.to_degrees() * 3600.0,
            },
        })
    }
    pub fn catalog_selection(&self) -> &SkySelection {
        &self.catalog
    }
    pub fn contains(&self, ra_deg: f64, dec_deg: f64) -> bool {
        self.requested.contains_radec_deg(ra_deg, dec_deg)
    }
    pub fn files(&self, local_root: Option<&Path>) -> Result<Vec<PathBuf>, String> {
        if local_root.is_some() {
            self.resolve(local_root, None)
        } else {
            let store = Datastore::from_env().map_err(|e| e.to_string())?;
            self.resolve(None, Some(&store))
        }
    }
    fn resolve(
        &self,
        local_root: Option<&Path>,
        store: Option<&Datastore>,
    ) -> Result<Vec<PathBuf>, String> {
        let index = if let Some(dir) = self.index_dir.as_deref().or(local_root) {
            let sizes = std::fs::read_to_string(dir.join("_data_file_sizes.txt"))
                .map_err(|e| format!("DR4 partition index {}: {e}", dir.display()))?;
            let sums =
                std::fs::read_to_string(dir.join("_MD5SUM.txt")).map_err(|e| e.to_string())?;
            Dr4PartitionIndex::from_index_text(&sizes, Some(&sums)).map_err(|e| e.to_string())?
        } else {
            Dr4PartitionIndex::fetch(store.ok_or("Datastore required for remote DR4 selection")?)
                .map_err(|e| e.to_string())?
        };
        if !index.covers_sky() {
            return Err("regional builds require the complete ESA partition index; a truncated index can omit incoming stars".into());
        }
        // Keep Starfield's extra source-id/position margin for partitions and
        // row groups. It is separate from the catalog-cone padding above.
        let selected = index
            .select_partitions(&self.catalog)
            .map_err(|e| e.to_string())?;
        eprintln!(
            "DR4 region: radius {:.8} deg, catalog radius {:.8} deg, PM bound {} arcsec/year; {} of {} partitions ({} bytes)",
            self.provenance.radius_deg,
            self.provenance.catalog_radius_deg,
            self.provenance.max_expected_pm_arcsec_per_year,
            selected.len(),
            index.partitions().len(),
            selected.iter().map(|p| p.bytes).sum::<u64>()
        );
        selected
            .into_iter()
            .map(|partition| {
                let path = if let Some(root) = local_root {
                    root.join(&partition.path)
                } else {
                    store
                        .ok_or("Datastore required for remote DR4 data")?
                        .get(&partition.artifact().map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?
                };
                partition
                    .verify(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(path)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_from_excerpt_series::{BuildFromExcerptSeriesConfig, OutputFormat, run};
    use crate::gaia_release::{BuildAstrometry, GaiaRelease, Models};
    use zodiacal::bundle::ZdclBundle;
    use zodiacal::index::source::{IndexSource, ZdclFile};

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4")
            .join(name)
    }
    fn setup(root: &Path) {
        let path = root.join("data/region=0/sector_001/GaiaSource_0_001_001.parquet");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::copy(fixture("epoch-ingress.parquet"), path).unwrap();
        std::fs::copy(
            fixture("regional-file-sizes.txt"),
            root.join("_data_file_sizes.txt"),
        )
        .unwrap();
        std::fs::copy(fixture("regional-md5sums.txt"), root.join("_MD5SUM.txt")).unwrap();
    }
    fn region(epoch: f64) -> RegionalBuild {
        RegionalBuild::new(
            "44,10,0.1".parse().unwrap(),
            10.4,
            Some(EpochOptions::new(epoch, 100.0).unwrap()),
            None,
        )
        .unwrap()
    }
    #[test]
    fn padding_is_explicit_symmetric_and_saturates_at_full_sky() {
        let forward = region(2030.0);
        let backward = region(2005.0);
        let expected = 0.1 + 10.4 * 12.5 / 3600.0 + 1.0 / 60.0;
        assert!((forward.provenance.catalog_radius_deg - expected).abs() < 1e-14);
        assert_eq!(forward.provenance, backward.provenance);
        let huge = region(1e308);
        assert_eq!(huge.provenance.catalog_radius_deg, 180.0);
        let mut metadata = zodiacal::epoch::IndexAstrometry::gaia("Dr4", None).unwrap();
        metadata.region = Some(forward.provenance.clone());
        metadata.validate().unwrap();
        metadata.region.as_mut().unwrap().catalog_radius_deg = 0.01;
        assert!(metadata.validate().is_err());
        let legacy =
            serde_json::to_value(zodiacal::epoch::IndexAstrometry::gaia("Dr4", None).unwrap())
                .unwrap();
        assert!(legacy.get("region").is_none());
        let decoded: zodiacal::epoch::IndexAstrometry = serde_json::from_value(legacy).unwrap();
        assert!(decoded.region.is_none());
        for invalid in ["0,91,1", "0,0,-1", "0,0,181", "NaN,0,1", "0,0,0"] {
            assert!(invalid.parse::<ConeSpec>().is_err());
        }
        assert!(RegionalBuild::new("0,0,1".parse().unwrap(), -1.0, None, None).is_err());
        assert!(RegionalBuild::new("0,0,1".parse().unwrap(), f64::NAN, None, None).is_err());
    }
    #[test]
    fn selected_files_can_resolve_from_offline_datastore() {
        let tmp = tempfile::tempdir().unwrap();
        setup(tmp.path());
        let store = Datastore::builder()
            .cache_root(tmp.path().join("cache"))
            .without_mirror()
            .offline(true)
            .build()
            .unwrap();
        let index = Dr4PartitionIndex::from_index_text(
            include_str!("../../tests/fixtures/gaia-dr4/regional-file-sizes.txt"),
            Some(include_str!(
                "../../tests/fixtures/gaia-dr4/regional-md5sums.txt"
            )),
        )
        .unwrap();
        let mut selection = region(2030.0);
        selection.index_dir = Some(tmp.path().to_path_buf());
        let selected = index
            .select_partitions(selection.catalog_selection())
            .unwrap();
        assert_eq!(selected.len(), 1);
        let cached = store
            .import(
                &selected[0].artifact().unwrap(),
                &fixture("epoch-ingress.parquet"),
            )
            .unwrap();
        assert_eq!(selection.resolve(None, Some(&store)).unwrap(), vec![cached]);
    }
    #[test]
    fn incoming_star_is_selected_and_clipped_after_propagation() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("GaiaSource");
        setup(&input);
        let selection = region(2030.0);
        let files = selection.files(Some(&input)).unwrap();
        assert_eq!(files.len(), 1);
        let original = crate::gaia_release::read_selection(
            &files[0],
            GaiaRelease::Dr4,
            16.0,
            &Models::new(),
            Some(&selection.requested),
        )
        .unwrap();
        let truth: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture("epoch-ingress.json")).unwrap()).unwrap();
        let incoming = truth[0]["source_id"].as_u64().unwrap();
        assert!(!original.iter().any(|row| row.core.source_id == incoming));
        let padded = crate::gaia_release::read_selection(
            &files[0],
            GaiaRelease::Dr4,
            16.0,
            &Models::new(),
            Some(selection.catalog_selection()),
        )
        .unwrap();
        assert!(padded.iter().any(|row| row.core.source_id == incoming));
        let settings = BuildAstrometry {
            epoch: Some(EpochOptions::new(2030.0, 100.0).unwrap()),
            region: Some(selection.clone()),
            ..Default::default()
        };
        assert!(settings.metadata(GaiaRelease::Dr3).is_err());
        run(&BuildFromExcerptSeriesConfig {
            astrometry: settings.clone(),
            native_partitions: false,
            source_depth: None,
            release: GaiaRelease::Dr4,
            nss_dir: None,
            excerpt_dir: Some(input.clone()),
            work_dir: tmp.path().join("work"),
            output_prefix: tmp.path().join("region"),
            output_format: OutputFormat::Dir,
            mag_limit: 16.0,
            max_stars_per_cell: 5,
            cell_depth: 0,
            bands: 1,
            scale_lower_arcsec: 1.0,
            scale_upper_arcsec: 10000.0,
            quads_per_cell: 1000,
            max_reuse: 100,
            experiment: "incoming source".into(),
            threads: None,
            prune_work_dir: false,
            manifest_save_interval_secs: 0,
        })
        .unwrap();
        let bundle = ZdclBundle::open(tmp.path().join("region.zdcl.bundle")).unwrap();
        assert_eq!(bundle.manifest().gaia.n_total, 5);
        for row in truth.as_array().unwrap() {
            let id = row["source_id"].as_u64().unwrap();
            let record = bundle.gaia_get(id, None).unwrap();
            assert_eq!(
                record.is_some(),
                row["retained_2030"].as_bool().unwrap(),
                "{}",
                row["label"]
            );
            if let Some(record) = record {
                assert!(selection.contains(record.ra, record.dec));
                assert_eq!(record.ref_epoch, 2030.0);
            }
        }
        assert_eq!(
            bundle
                .manifest()
                .build_metadata
                .source
                .astrometry
                .as_ref()
                .unwrap()
                .region
                .as_ref()
                .unwrap(),
            &selection.provenance
        );
        crate::build_from_shards::run(&crate::build_from_shards::BuildFromShardsConfig {
            astrometry: settings,
            release: GaiaRelease::Dr4,
            nss_dir: None,
            shards_dir: Some(input),
            output_prefix: tmp.path().join("resident"),
            mag_limit: 16.0,
            scale_lower_arcsec: 1.0,
            scale_upper_arcsec: 10000.0,
            max_quads: 1000,
            cell_depth: 0,
            threads: None,
        })
        .unwrap();
        let file = ZdclFile::open(&tmp.path().join("resident.zdcl")).unwrap();
        let fragment = file.load_full().unwrap();
        assert_eq!(fragment.stars.len(), 5);
        assert!(fragment.stars.iter().any(|s| s.catalog_id == incoming));
        assert_eq!(
            file.metadata()
                .unwrap()
                .astrometry
                .as_ref()
                .unwrap()
                .region
                .as_ref()
                .unwrap(),
            &selection.provenance
        );
    }
}
