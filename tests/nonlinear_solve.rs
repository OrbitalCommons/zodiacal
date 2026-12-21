use std::collections::BTreeMap;
use zodiacal::{
    astrometry::{AstrometryModels, NonlinearAstrometry, NonlinearMotion, SourceModel},
    extraction::DetectedSource,
    geom::tan::TanWcs,
    index::{
        Index,
        builder::{IndexBuilderConfig, build_index},
        source::ZdclFile,
    },
    solver::{SolveOutcome, SolverConfig, solve_checked},
};

#[test]
fn nonlinear_positions_solve_at_observation_epoch() {
    let wcs = TanWcs {
        crval: [1.0, 0.4],
        crpix: [127.5, 127.5],
        cd: [[-1e-5, 0.0], [0.0, 1e-5]],
        image_size: [256.0; 2],
    };
    let mut stars = Vec::new();
    let mut sources = Vec::new();
    let mut models = AstrometryModels::default();
    for i in 0..25u64 {
        let x = 25.0 + ((i * 71 + 17) % 200) as f64;
        let y = 25.0 + ((i * i * 31 + 11) % 200) as f64;
        let (ra, dec) = wcs.pixel_to_radec(x, y);
        stars.push((i, ra, dec, i as f64));
        let astrometry = NonlinearAstrometry {
            ra_rad: ra,
            dec_rad: dec,
            ref_epoch: 2017.5,
            proper_motion: [i as f64 * 10.0, -20.0],
            motion: NonlinearMotion::Acceleration {
                acceleration: [(i as f64).sin() * 500.0, (i as f64).cos() * 500.0],
                jerk: [0.0; 2],
            },
        };
        let actual = astrometry.position_at(2020.0, None).unwrap();
        let (x, y) = wcs.radec_to_pixel(actual.ra, actual.dec).unwrap();
        sources.push(DetectedSource::new(x, y, 1000.0 - i as f64).unwrap());
        models.sources.insert(
            i,
            SourceModel {
                origin: "nss_acceleration_astro".into(),
                model_source_id: i,
                solution_type: "JerkColour".into(),
                reference_flux_g: None,
                astrometry,
            },
        );
    }
    let index = build_index(
        &stars,
        &IndexBuilderConfig {
            scale_lower: 1e-5,
            scale_upper: 0.01,
            max_stars: 25,
            max_quads: 50000,
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.zdcl");
    index.save(&path).unwrap();
    let fragment = ZdclFile::open(&path).unwrap().load_full().unwrap();
    let prepared = Index::from(
        models
            .prepare_fragment(fragment, 2020.0, &BTreeMap::new())
            .unwrap(),
    );
    let mut config = SolverConfig {
        obs_epoch: Some(2020.0),
        ..SolverConfig::default()
    };
    config.verify.min_matches = 10;
    let report = solve_checked(&sources, &[&prepared], (256.0, 256.0), &config).unwrap();
    assert!(
        matches!(report.outcome, SolveOutcome::Solved(_)),
        "{:?}",
        report.outcome
    );
}
