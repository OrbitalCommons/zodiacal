use zodiacal::bundle::gaia_shard::GaiaRecord;
use zodiacal::epoch::{EpochOptions, FLAG_MISSING_MOTION, parse_epoch, propagate_record};

fn record(state: &[f64], epoch: f64) -> GaiaRecord {
    GaiaRecord {
        source_id: 1,
        ref_epoch: epoch,
        ra: state[0],
        dec: state[1],
        pmra: state[2],
        pmdec: state[3],
        parallax: state[4],
        radial_velocity: state[5],
        phot_g_mean_mag: 10.0,
        sigma_ra: 1.0,
        sigma_dec: 2.0,
        sigma_pmra: 0.1,
        sigma_pmdec: 0.2,
        sigma_parallax: 0.1,
        ra_dec_corr: 0.0,
        ruwe: 1.0,
        flags: GaiaRecord::FLAG_HAS_PM,
    }
}
#[test]
fn catalog_transport_matches_independent_erfa_and_stationary_control() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/epoch/erfa-starpm.json")).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let input: Vec<f64> = case["state"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let r = record(&input, case["start"].as_f64().unwrap());
        let out = propagate_record(
            &r,
            EpochOptions::new(case["end"].as_f64().unwrap(), 100.0).unwrap(),
        )
        .unwrap();
        for (i, got) in [
            out.ra,
            out.dec,
            out.pmra,
            out.pmdec,
            out.parallax,
            out.radial_velocity,
        ]
        .iter()
        .enumerate()
        {
            let want = case["expected"][i].as_f64().unwrap();
            let tolerance = if i < 2 { 1e-10 } else { 1e-7 };
            assert!(
                (got - want).abs() < tolerance,
                "{} component {i}: {got} != {want}",
                case["name"]
            );
        }
    }
    assert_eq!(
        parse_epoch("2027-01-01").unwrap(),
        fixture["date_control"]["jyear"].as_f64().unwrap()
    );
}
#[test]
fn missing_motion_stays_fixed_with_growing_uncertainty() {
    let r = record(
        &[45.0, 20.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        2016.0,
    );
    let out = propagate_record(&r, EpochOptions::new(2030.0, 100.0).unwrap()).unwrap();
    assert_eq!((out.ra, out.dec), (r.ra, r.dec));
    assert_eq!(out.ref_epoch, 2030.0);
    assert_ne!(out.flags & FLAG_MISSING_MOTION, 0);
    assert_eq!(out.flags & GaiaRecord::FLAG_HAS_PM, 0);
    assert!((out.sigma_ra as f64 - 1400.0_f64.hypot(1.0)).abs() < 0.001);
}
#[test]
fn unknown_distance_uses_finite_angular_motion_without_inventing_distance() {
    let r = record(
        &[359.9999, 89.999, 10000.0, 500.0, f64::NAN, f64::NAN],
        2016.0,
    );
    let moved = propagate_record(&r, EpochOptions::new(2030.0, 100.0).unwrap()).unwrap();
    assert!(moved.parallax.is_nan() && moved.radial_velocity.is_nan());
    assert!((0.0..360.0).contains(&moved.ra));
    let returned = propagate_record(&moved, EpochOptions::new(2016.0, 100.0).unwrap()).unwrap();
    // Angular-only propagation loses radial information: a small round-trip
    // discrepancy is expected, but positions remain finite near the pole.
    assert!(returned.dec.is_finite());
    assert!(parse_epoch("NaN").is_err());
    assert!(EpochOptions::new(2030.0, -1.0).is_err());
}

#[test]
fn high_motion_2030_index_removes_2016_pointing_bias() {
    use zodiacal::{
        extraction::DetectedSource,
        index::{
            IndexMetadata,
            builder::{IndexBuilderConfig, build_index},
        },
        solver::{SolveOutcome, SolverConfig, solve_checked},
    };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/epoch/high-pm-fields.json")).unwrap();
    let mut solved = [0; 2];
    let mut accurate = [0; 2];
    for (field_id, field) in fixture["fields"].as_array().unwrap().iter().enumerate() {
        let mut catalogs = [Vec::new(), Vec::new()];
        let mut sources = Vec::new();
        for star in field["stars"].as_array().unwrap() {
            let id = star["id"].as_u64().unwrap();
            let values: Vec<f64> = star["state"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let input = record(&values, 2016.0);
            let moved =
                propagate_record(&input, EpochOptions::new(2030.0, 100.0).unwrap()).unwrap();
            for (catalog, r) in catalogs.iter_mut().zip([input, moved]) {
                catalog.push((id, r.ra.to_radians(), r.dec.to_radians(), id as f64));
            }
            sources.push(
                DetectedSource::new(
                    star["pixel"][0].as_f64().unwrap(),
                    star["pixel"][1].as_f64().unwrap(),
                    1000.0 - id as f64,
                )
                .unwrap(),
            );
        }
        for (arm, catalog) in catalogs.iter().enumerate() {
            let mut index = build_index(
                catalog,
                &IndexBuilderConfig {
                    scale_lower: 0.0001,
                    scale_upper: 0.1,
                    max_stars: 25,
                    max_quads: 1_000_000,
                },
            );
            index.metadata = Some(IndexMetadata {
                astrometry: Some(
                    zodiacal::epoch::IndexAstrometry::gaia(
                        "Dr3",
                        (arm == 1).then_some(EpochOptions::new(2030.0, 100.0).unwrap()),
                    )
                    .unwrap(),
                ),
                ..Default::default()
            });
            // Frozen .zdcl star records contain positions, not PM. Requesting
            // the image epoch still reports the stale 2016 index explicitly.
            let mut config = SolverConfig {
                obs_epoch: Some(2030.0),
                ..Default::default()
            };
            config.verify.min_matches = 15;
            let report = solve_checked(&sources, &[&index], (512.0, 512.0), &config).unwrap();
            assert_eq!(report.stats.index_epochs[0].stale, arm == 0);
            if let SolveOutcome::Solved(solution) = report.outcome {
                solved[arm] += 1;
                let (ra, dec) = solution.wcs.pixel_to_radec(255.5, 255.5);
                let target_ra = field["center"][0].as_f64().unwrap().to_radians();
                let target_dec = field["center"][1].as_f64().unwrap().to_radians();
                let separation = (2.0
                    * (((dec - target_dec) / 2.0).sin().powi(2)
                        + dec.cos() * target_dec.cos() * ((ra - target_ra) / 2.0).sin().powi(2))
                    .sqrt()
                    .asin())
                .to_degrees()
                    * 3600.0;
                if separation < 1.0 {
                    accurate[arm] += 1;
                }
                eprintln!(
                    "field {field_id}, index {}: solved, center error {separation:.9} arcsec",
                    if arm == 0 { 2016 } else { 2030 }
                );
                if arm == 0 {
                    assert!(separation > 100.0);
                } else {
                    assert!(separation < 1.0);
                }
            } else {
                panic!("field {field_id}, arm {arm}: {:?}", report.outcome);
            }
        }
    }
    eprintln!("reported solve counts {solved:?}/3; within-one-arcsec counts {accurate:?}/3");
    assert_eq!(solved, [3, 3]);
    assert_eq!(accurate, [0, 3]);
}

#[test]
fn epoch_metadata_survives_both_index_layouts_and_legacy_still_loads() {
    use zodiacal::index::{
        Index, IndexMetadata,
        builder::{IndexBuilderConfig, build_index},
        source::ZdclFile,
    };
    let mut index = build_index(
        &[
            (1, 1.0, 0.4, 10.0),
            (2, 1.001, 0.4, 11.0),
            (3, 1.0002, 0.4005, 12.0),
            (4, 1.0007, 0.4002, 13.0),
        ],
        &IndexBuilderConfig {
            scale_lower: 0.00001,
            scale_upper: 0.01,
            max_stars: 4,
            max_quads: 100,
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let legacy = dir.path().join("legacy.zdcl");
    index.save(&legacy).unwrap();
    assert!(
        Index::load(&legacy)
            .unwrap()
            .stars
            .iter()
            .all(|s| s.ref_epoch == 2016.0)
    );
    index.metadata = Some(IndexMetadata {
        astrometry: Some(
            zodiacal::epoch::IndexAstrometry::gaia(
                "Dr4",
                Some(EpochOptions::new(2030.0, 100.0).unwrap()),
            )
            .unwrap(),
        ),
        ..Default::default()
    });
    for version in [2, 3] {
        let path = dir.path().join(format!("v{version}.zdcl"));
        if version == 2 {
            index.save(&path).unwrap();
        } else {
            index.save_v3(&path, 5).unwrap();
        }
        if version == 2 {
            let loaded = Index::load(&path).unwrap();
            assert!(loaded.stars.iter().all(|s| s.ref_epoch == 2030.0));
        }
        let fragment = ZdclFile::open(&path).unwrap().load_full().unwrap();
        assert!(fragment.stars.iter().all(|s| s.ref_epoch == 2030.0));
        let meta = fragment.metadata.unwrap().astrometry.unwrap();
        assert_eq!((meta.catalog_epoch, meta.position_epoch), (2017.5, 2030.0));
        assert_eq!(meta.release, "Dr4");
    }
}

#[test]
fn real_gaia_motions_compare_barnard_and_ordinary_fields() {
    use zodiacal::{
        extraction::DetectedSource,
        index::{
            IndexMetadata,
            builder::{IndexBuilderConfig, build_index},
        },
        solver::{SolveOutcome, SolverConfig, solve_checked},
        verify::verify_solution,
    };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/epoch/real-gaia-fields.json")).unwrap();
    let mut solved = [0; 2];
    let mut accurate = [0; 2];
    for field in fixture["fields"].as_array().unwrap() {
        let mut catalogs = [Vec::new(), Vec::new()];
        let mut sources = Vec::new();
        for star in field["stars"].as_array().unwrap() {
            let id = star["id"].as_u64().unwrap();
            let values: Vec<f64> = star["state"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let input = record(&values, 2016.0);
            let moved =
                propagate_record(&input, EpochOptions::new(2030.0, 100.0).unwrap()).unwrap();
            let mag = star["magnitude"].as_f64().unwrap();
            for (catalog, r) in catalogs.iter_mut().zip([input, moved]) {
                catalog.push((id, r.ra.to_radians(), r.dec.to_radians(), mag));
            }
            sources.push(
                DetectedSource::new(
                    star["pixel"][0].as_f64().unwrap(),
                    star["pixel"][1].as_f64().unwrap(),
                    10.0_f64.powf(-0.4 * mag),
                )
                .unwrap(),
            );
        }
        for (arm, catalog) in catalogs.iter().enumerate() {
            let mut index = build_index(
                catalog,
                &IndexBuilderConfig {
                    scale_lower: 0.0001,
                    scale_upper: 0.1,
                    max_stars: 40,
                    max_quads: 1_000_000,
                },
            );
            index.metadata = Some(IndexMetadata {
                astrometry: Some(
                    zodiacal::epoch::IndexAstrometry::gaia(
                        "Dr3",
                        (arm == 1).then_some(EpochOptions::new(2030.0, 100.0).unwrap()),
                    )
                    .unwrap(),
                ),
                ..Default::default()
            });
            let mut config = SolverConfig {
                obs_epoch: Some(2030.0),
                ..Default::default()
            };
            config.verify.min_matches = 30;
            config.verify.match_radius_pix = 0.25;
            let report = solve_checked(&sources, &[&index], (512.0, 512.0), &config).unwrap();
            let SolveOutcome::Solved(solution) = report.outcome else {
                panic!("{} arm {arm} did not solve", field["name"])
            };
            solved[arm] += 1;
            let (ra, dec) = solution.wcs.pixel_to_radec(255.5, 255.5);
            let target_ra = field["center"][0].as_f64().unwrap().to_radians();
            let target_dec = field["center"][1].as_f64().unwrap().to_radians();
            let error = (2.0
                * (((dec - target_dec) / 2.0).sin().powi(2)
                    + dec.cos() * target_dec.cos() * ((ra - target_ra) / 2.0).sin().powi(2))
                .sqrt()
                .asin())
            .to_degrees()
                * 3600.0;
            if error < 1.0 {
                accurate[arm] += 1;
            }
            let full = verify_solution(
                &solution.wcs,
                &sources,
                &index,
                &config.verify.exhaustive(),
                config.obs_epoch,
            );
            eprintln!(
                "real {} index {}: center {error:.9} arcsec, matches {}, log_odds {:.6}, verified {}",
                field["name"],
                if arm == 0 { 2016 } else { 2030 },
                full.n_matched,
                full.log_odds,
                report.stats.n_verified
            );
            assert!(full.n_matched >= 15);
            if arm == 1 {
                assert!(error < 1.0);
                assert_eq!(full.n_matched, 40);
            }
        }
    }
    eprintln!("real catalog reported solves {solved:?}/2; <=1 arcsec {accurate:?}/2");
    assert_eq!(solved, [2, 2]);
    assert_eq!(accurate, [2, 2]);
}

#[test]
fn pathological_distances_fall_back_without_losing_angular_motion() {
    use zodiacal::epoch::{FLAG_ANGULAR_ONLY, FLAG_SPACE_MOTION_FALLBACK, IndexAstrometry};
    for parallax in [0.0002, -1.0, f64::NAN, f64::INFINITY] {
        let input = record(&[45.0, 20.0, 10.0, 0.0, parallax, 0.0], 2016.0);
        let out = propagate_record(&input, EpochOptions::new(2030.0, 100.0).unwrap()).unwrap();
        assert_ne!(out.flags & FLAG_ANGULAR_ONLY, 0);
        assert!(out.ra > input.ra && out.ra.is_finite() && out.dec.is_finite());
        if parallax == 0.0002 {
            assert_ne!(out.flags & FLAG_SPACE_MOTION_FALLBACK, 0);
        }
    }
    assert!(IndexAstrometry::gaia("Dr2", None).is_err());
}
