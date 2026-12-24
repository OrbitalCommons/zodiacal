//! Release-specific ingestion. DR3 defaults remain unchanged.
use clap::ValueEnum;
use starfield::catalogs::gaia::dr4::{
    Dr4Reader,
    nss::{NssModel, read_models},
};
use starfield::catalogs::gaia::{Dr3Catalog, GaiaCore};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, ValueEnum, PartialEq, Eq)]
pub enum GaiaRelease {
    #[default]
    Dr3,
    Dr4,
}
impl GaiaRelease {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dr3 => "Dr3",
            Self::Dr4 => "Dr4",
        }
    }
}
pub struct GaiaRow {
    pub core: GaiaCore,
    pub radial_velocity: Option<f64>,
    pub ruwe: Option<f32>,
    pub model: Option<(String, NssModel)>,
}
pub type Models = BTreeMap<(String, u64), NssModel>;
pub fn files(dir: &Path, release: GaiaRelease) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for item in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let item = item.map_err(|e| e.to_string())?;
        let path = item.path();
        if item.file_type().map_err(|e| e.to_string())?.is_dir() && release == GaiaRelease::Dr4 {
            found.extend(files(&path, release)?);
        } else if path.is_file() {
            let n = path.to_string_lossy();
            if match release {
                GaiaRelease::Dr3 => n.ends_with(".csv") || n.ends_with(".csv.gz"),
                GaiaRelease::Dr4 => {
                    n.ends_with(".parquet")
                        && !path.file_name().unwrap().to_string_lossy().starts_with('_')
                }
            } {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}
pub fn models(dir: Option<&Path>) -> Result<Models, String> {
    let mut out = Models::new();
    let Some(dir) = dir else { return Ok(out) };
    for (name, table) in [
        ("NssAccelerationAstro", "nss_acceleration_astro"),
        ("NssTwoBodyOrbit", "nss_two_body_orbit"),
        ("NssMultipleOrbits", "nss_multiple_orbits"),
        ("NssVimFl", "nss_vim_fl"),
    ] {
        let path = dir.join(name);
        if !path.exists() {
            continue;
        }
        for file in files(&path, GaiaRelease::Dr4)? {
            for model in read_models(&file).map_err(|e| format!("{}: {e}", file.display()))? {
                let key = (table.to_owned(), model.source_id);
                if out.insert(key, model).is_some() {
                    return Err("duplicate NSS source within table".into());
                }
            }
        }
    }
    Ok(out)
}
pub fn read(
    path: &Path,
    release: GaiaRelease,
    mag_limit: f64,
    models: &Models,
) -> Result<Vec<GaiaRow>, String> {
    read_selection(path, release, mag_limit, models, None)
}
pub fn read_selection(
    path: &Path,
    release: GaiaRelease,
    mag_limit: f64,
    models: &Models,
    selection: Option<&starfield::catalogs::gaia::dr4::SkySelection>,
) -> Result<Vec<GaiaRow>, String> {
    if selection.is_some() && release != GaiaRelease::Dr4 {
        return Err("regional selection requires DR4".into());
    }
    let rows: Result<Vec<GaiaRow>, String> = match release {
        GaiaRelease::Dr3 => {
            let catalog = Dr3Catalog::from_csv_file(path, mag_limit).map_err(|e| e.to_string())?;
            Ok(catalog
                .0
                .brighter_than_ref(f64::INFINITY)
                .into_iter()
                .filter(|e| e.core.phot_g_mean_mag.is_finite())
                .map(|e| GaiaRow {
                    core: e.core.clone(),
                    radial_velocity: e.radial_velocity.as_ref().and_then(|v| v.radial_velocity),
                    ruwe: e.ipd.ruwe,
                    model: None,
                })
                .collect())
        }
        GaiaRelease::Dr4 => {
            let mut out = Vec::new();
            let reader = match selection {
                Some(selection) => Dr4Reader::open_selection(path, mag_limit, selection),
                None => Dr4Reader::open(path, mag_limit),
            }
            .map_err(|e| e.to_string())?;
            for row in reader {
                let row = row.map_err(|e| e.to_string())?;
                let model = if row.has_linear_astrometry() {
                    None
                } else {
                    Some((
                        row.astrometry_origin.clone(),
                        models
                            .get(&(row.astrometry_origin.clone(), row.winning_source_id_astro))
                            .ok_or_else(|| {
                                format!(
                                    "DR4 source {} needs {} model {}; supply --nss-dir",
                                    row.core.source_id,
                                    row.astrometry_origin,
                                    row.winning_source_id_astro
                                )
                            })?
                            .clone(),
                    ))
                };
                out.push(GaiaRow {
                    core: row.core,
                    radial_velocity: row.radial_velocity,
                    ruwe: row.ruwe,
                    model,
                });
            }
            Ok(out)
        }
    };
    let rows = rows?;
    let expected = zodiacal::epoch::IndexAstrometry::gaia(release.label(), None)
        .map_err(|e| e.to_string())?
        .catalog_epoch;
    for row in &rows {
        if row.core.ref_epoch != expected {
            return Err(format!(
                "source {} reference epoch {} disagrees with {} epoch {expected}",
                row.core.source_id,
                row.core.ref_epoch,
                release.label()
            ));
        }
    }
    Ok(rows)
}

/// Tables accepted by the checked ESA acquisition command.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Dr4TableArg {
    GaiaSource,
    Acceleration,
    TwoBodyOrbit,
    MultipleOrbits,
    Vim,
}
impl Dr4TableArg {
    fn table(self) -> starfield::catalogs::gaia::dr4::Dr4Table {
        use starfield::catalogs::gaia::dr4::Dr4Table;
        match self {
            Self::GaiaSource => Dr4Table::GaiaSource,
            Self::Acceleration => Dr4Table::Acceleration,
            Self::TwoBodyOrbit => Dr4Table::TwoBodyOrbit,
            Self::MultipleOrbits => Dr4Table::MultipleOrbits,
            Self::Vim => Dr4Table::Vim,
        }
    }
}
/// Resolve via the user's Datastore cache/mirror/network policy, then copy
/// into the native archive hierarchy consumed by the builders.
pub fn fetch(table: Dr4TableArg, relative_path: &str, output: &Path) -> Result<PathBuf, String> {
    use starfield::data::source_utils::datastore::Datastore;
    let store = Datastore::from_env().map_err(|e| e.to_string())?;
    fetch_with_store(&store, table, relative_path, output)
}
fn fetch_with_store(
    store: &starfield::data::source_utils::datastore::Datastore,
    table: Dr4TableArg,
    relative_path: &str,
    output: &Path,
) -> Result<PathBuf, String> {
    use starfield::catalogs::gaia::dr4::artifact_for;
    let table = table.table();
    let artifact = artifact_for(table, relative_path).map_err(|e| e.to_string())?;
    let cached = store.get(&artifact).map_err(|e| e.to_string())?;
    let destination = output
        .join(table.archive_directory())
        .join(relative_path.strip_prefix("./").unwrap_or(relative_path));
    std::fs::create_dir_all(destination.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::copy(cached, &destination).map_err(|e| e.to_string())?;
    Ok(destination)
}

/// Target-epoch construction settings shared by resident and bundle builders.
#[derive(Debug, Clone, Default)]
pub struct BuildAstrometry {
    pub epoch: Option<zodiacal::epoch::EpochOptions>,
    pub region: Option<crate::regional_dr4::RegionalBuild>,
    pub flux_ratios: BTreeMap<u64, f64>,
}
impl BuildAstrometry {
    pub fn metadata(
        &self,
        release: GaiaRelease,
    ) -> Result<zodiacal::epoch::IndexAstrometry, String> {
        if self.region.is_some() && release != GaiaRelease::Dr4 {
            return Err("--region-cone is supported only with --release dr4".into());
        }
        let mut metadata = zodiacal::epoch::IndexAstrometry::gaia(release.label(), self.epoch)
            .map_err(|e| e.to_string())?;
        metadata.region = self.region.as_ref().map(|r| r.provenance.clone());
        Ok(metadata)
    }
    pub fn contains(&self, star: &zodiacal::index::cell_builder::CellStar) -> bool {
        self.region
            .as_ref()
            .is_none_or(|region| region.contains(star.gaia.ra, star.gaia.dec))
    }
}
#[derive(Debug, Clone, clap::Args)]
pub struct EpochArgs {
    #[command(flatten)]
    region: crate::regional_dr4::RegionArgs,
    /// Julian TCB year or YYYY-MM-DD at 00:00 TCB (not UTC).
    #[arg(long, value_parser = zodiacal::epoch::parse_epoch)]
    epoch: Option<f64>,
    /// Assumed PM dispersion for missing-motion stars, mas/year.
    #[arg(long, default_value_t = 100.0)]
    missing_pm_sigma: f64,
    /// JSON source-id to calibrated G-band F(t)/reference-F ratios for VIM.
    #[arg(long)]
    flux_ratios: Option<PathBuf>,
}
impl EpochArgs {
    pub fn settings(&self) -> Result<BuildAstrometry, String> {
        let epoch = self
            .epoch
            .map(|epoch| zodiacal::epoch::EpochOptions::new(epoch, self.missing_pm_sigma))
            .transpose()
            .map_err(|e| e.to_string())?;
        let flux_ratios = self
            .flux_ratios
            .as_ref()
            .map(|path| {
                let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
                serde_json::from_reader(file).map_err(|e| e.to_string())
            })
            .transpose()?
            .unwrap_or_default();
        let region = self.region.settings(epoch)?;
        Ok(BuildAstrometry {
            epoch,
            flux_ratios,
            region,
        })
    }
}
pub fn prepare_row(
    row: &GaiaRow,
    settings: &BuildAstrometry,
) -> Result<zodiacal::index::cell_builder::CellStar, String> {
    let mut star = crate::build_from_excerpt_series::core_to_cell_star(
        &row.core,
        row.radial_velocity,
        row.ruwe,
    );
    if let Some(options) = settings.epoch {
        // Validate the catalog row and prepare a usable fallback first.
        star.gaia = zodiacal::epoch::propagate_record(&star.gaia, options)
            .map_err(|e| format!("source {}: {e}", star.catalog_id))?;
        if let Some((_, model)) = &row.model {
            match model.astrometry.position_at(
                options.epoch,
                settings.flux_ratios.get(&star.catalog_id).copied(),
            ) {
                Ok(position) => {
                    star.gaia.ra = position.ra.to_degrees();
                    star.gaia.dec = position.dec.to_degrees();
                    star.gaia.pmra = 0.0;
                    star.gaia.pmdec = 0.0;
                    star.gaia.sigma_ra = f32::NAN;
                    star.gaia.sigma_dec = f32::NAN;
                    star.gaia.sigma_pmra = f32::NAN;
                    star.gaia.sigma_pmdec = f32::NAN;
                    star.gaia.flags &= !(zodiacal::epoch::FLAG_ANGULAR_ONLY
                        | zodiacal::epoch::FLAG_SPACE_MOTION_FALLBACK
                        | zodiacal::epoch::FLAG_MISSING_MOTION);
                    star.gaia.flags |= zodiacal::epoch::FLAG_NONLINEAR_POSITION;
                }
                Err(_) => {
                    star.gaia.flags |= zodiacal::epoch::FLAG_NSS_FALLBACK;
                }
            }
        }
        star.ra_rad = star.gaia.ra.to_radians();
        star.dec_rad = star.gaia.dec.to_radians();
    }
    Ok(star)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_acquisition_uses_offline_datastore() {
        use starfield::catalogs::gaia::dr4::{Dr4Table, artifact_for};
        use starfield::data::source_utils::datastore::Datastore;
        let tmp = tempfile::tempdir().unwrap();
        let store = Datastore::builder()
            .cache_root(tmp.path().join("cache"))
            .without_mirror()
            .offline(true)
            .build()
            .unwrap();
        let relative = "data/region=000/sector_000/GaiaSource_000_001.parquet";
        let artifact = artifact_for(Dr4Table::GaiaSource, relative).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet");
        store.import(&artifact, &fixture).unwrap();
        let result = fetch_with_store(
            &store,
            Dr4TableArg::GaiaSource,
            relative,
            &tmp.path().join("output"),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(result).unwrap(),
            std::fs::read(fixture).unwrap()
        );
        assert!(
            fetch_with_store(
                &store,
                Dr4TableArg::GaiaSource,
                "../escape.parquet",
                tmp.path()
            )
            .is_err()
        );
    }
    #[test]
    fn target_epoch_uses_retained_nonlinear_model() {
        use zodiacal::astrometry::{NonlinearAstrometry, NonlinearMotion};
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet");
        let mut row = read(&file, GaiaRelease::Dr4, 22.0, &Models::new())
            .unwrap()
            .remove(0);
        let model = NonlinearAstrometry {
            ra_rad: row.core.ra.to_radians(),
            dec_rad: row.core.dec.to_radians(),
            ref_epoch: row.core.ref_epoch,
            proper_motion: [0.0, 0.0],
            motion: NonlinearMotion::Acceleration {
                acceleration: [10.0, -5.0],
                jerk: [0.0, 0.0],
            },
        };
        let expected = model.position_at(2030.0, None).unwrap();
        row.model = Some((
            "nss_acceleration_astro".into(),
            NssModel {
                source_id: 42,
                solution_type: "Acceleration7".into(),
                astrometry: model,
                reference_flux_g: None,
            },
        ));
        let settings = BuildAstrometry {
            epoch: Some(zodiacal::epoch::EpochOptions::new(2030.0, 100.0).unwrap()),
            ..Default::default()
        };
        let star = prepare_row(&row, &settings).unwrap();
        assert!((star.ra_rad - expected.ra).abs() < 1e-14);
        assert!((star.dec_rad - expected.dec).abs() < 1e-14);
        assert_eq!(star.gaia.ref_epoch, 2030.0);
        assert_ne!(
            star.gaia.flags & zodiacal::epoch::FLAG_NONLINEAR_POSITION,
            0
        );
        assert!(star.gaia.sigma_ra.is_nan());
    }
    #[test]
    fn invalid_nss_prediction_keeps_flagged_linear_state() {
        use zodiacal::astrometry::{NonlinearAstrometry, NonlinearMotion};
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet");
        let mut row = read(&file, GaiaRelease::Dr4, 22.0, &Models::new())
            .unwrap()
            .remove(0);
        let settings = BuildAstrometry {
            epoch: Some(zodiacal::epoch::EpochOptions::new(2030.0, 100.0).unwrap()),
            ..Default::default()
        };
        let linear = prepare_row(&row, &settings).unwrap();
        row.model = Some((
            "nss_acceleration_astro".into(),
            NssModel {
                source_id: 42,
                solution_type: "Acceleration7".into(),
                reference_flux_g: None,
                astrometry: NonlinearAstrometry {
                    ra_rad: row.core.ra.to_radians(),
                    dec_rad: row.core.dec.to_radians(),
                    ref_epoch: 2017.5,
                    proper_motion: [0.0, 0.0],
                    motion: NonlinearMotion::Acceleration {
                        acceleration: [f64::NAN, 0.0],
                        jerk: [0.0, 0.0],
                    },
                },
            },
        ));
        let fallback = prepare_row(&row, &settings).unwrap();
        assert_eq!(
            (fallback.ra_rad, fallback.dec_rad),
            (linear.ra_rad, linear.dec_rad)
        );
        assert_ne!(fallback.gaia.flags & zodiacal::epoch::FLAG_NSS_FALLBACK, 0);
        let mut counts = zodiacal::epoch::PropagationCounts::default();
        counts.observe(&fallback.gaia);
        assert_eq!(counts.nonlinear_fallback, 1);
        row.core.ra = f64::NAN;
        assert!(prepare_row(&row, &settings).is_err());
    }
    #[test]
    fn native_dr4_rows_preserve_epoch_and_release_selection() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/gaia-dr4/thumbnail-eight.parquet");
        let rows = read(&file, GaiaRelease::Dr4, f64::INFINITY, &Models::new()).unwrap();
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[0].core.source_id, 3490472677434752);
        assert_eq!(rows[0].core.ref_epoch, 2017.5);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("data/region=000");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(file, dir.join("GaiaSource_000_001_001.parquet")).unwrap();
        std::fs::write(tmp.path().join("old.csv"), "not DR4").unwrap();
        std::fs::write(tmp.path().join("_thumbnail.parquet"), "not a full shard").unwrap();
        assert_eq!(files(tmp.path(), GaiaRelease::Dr4).unwrap().len(), 1);
        assert_eq!(files(tmp.path(), GaiaRelease::Dr3).unwrap().len(), 1);
    }
}
