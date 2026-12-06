#![cfg(feature = "fits")]
use fitsio_pure::{
    hdu::parse_fits,
    header::{parse_header_blocks, serialize_header},
    wcs::{Wcs, WcsKeys},
};
use serde_json::Value;
use zodiacal::geom::{sip::SipWcs, tan::TanWcs};

fn fixture(name: &str) -> (WcsKeys, Value) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wcs");
    let bytes = std::fs::read(root.join(format!("{name}.fits"))).unwrap();
    let fits = parse_fits(&bytes).unwrap();
    let keys = WcsKeys::from_cards(&fits.hdus[0].cards, None)
        .unwrap()
        .unwrap();
    let truth =
        serde_json::from_slice(&std::fs::read(root.join(format!("{name}.wcs.json"))).unwrap())
            .unwrap();
    (keys, truth)
}
fn near(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() < tol,
        "{a:.15} != {b:.15}; delta {}",
        (a - b).abs()
    );
}
fn sky_near(a: f64, b: f64) {
    near((a - b + 180.0).rem_euclid(360.0) - 180.0, 0.0, 1e-9);
}

#[test]
fn tan_and_sip_agree_with_astropy_and_fitsio() {
    let mut count = 0;
    for name in [
        "wcs_pc_cdelt",
        "wcs_crota2",
        "wcs_tan_sip",
        "wcs_proj_tan",
        "wcs_proj_tan_sip_forward",
        "wcs_proj_tan_sip_inverse",
    ] {
        let (k, j) = fixture(name);
        let sip = SipWcs::try_from(&k).unwrap();
        let fits = Wcs::new(&k).unwrap();
        // fitsio evaluates supplied AP/BP directly, whereas Zodiacal refines
        // that approximation. Compare true inverses using fitsio's Newton path.
        let mut numeric_keys = k.clone();
        if let Some(sip) = &mut numeric_keys.sip {
            sip.ap = None;
            sip.bp = None;
        }
        let numeric_inverse = Wcs::new(&numeric_keys).unwrap();
        let points = j
            .get("pixel_to_world")
            .unwrap_or(&j["wcs"][0]["points"])
            .as_array()
            .unwrap();
        let cards = sip.to_header_cards().unwrap();
        // Exercise FITS's actual 80-byte decimal serialization, not just Card values.
        let restored =
            SipWcs::from_header(&parse_header_blocks(&serialize_header(&cards).unwrap()).unwrap())
                .unwrap();
        assert_eq!(sip.a, restored.a);
        assert_eq!(sip.b, restored.b);
        assert_eq!(sip.ap, restored.ap);
        assert_eq!(sip.bp, restored.bp);
        assert_eq!(sip.tan.crpix, restored.tan.crpix);
        assert_eq!(sip.tan.image_size, restored.tan.image_size);
        for p in points {
            let (x, y) = (
                p["pixel"][0].as_f64().unwrap(),
                p["pixel"][1].as_f64().unwrap(),
            );
            let (ra, dec) = sip.pixel_to_radec(x - 1.0, y - 1.0);
            sky_near(ra.to_degrees(), p["world"][0].as_f64().unwrap());
            near(dec.to_degrees(), p["world"][1].as_f64().unwrap(), 1e-9);
            let expected = fits.pixel_to_world(&[x, y]).unwrap();
            sky_near(ra.to_degrees(), expected[0]);
            near(dec.to_degrees(), expected[1], 1e-9);
            let (r, d) = restored.pixel_to_radec(x - 1.0, y - 1.0);
            sky_near(r.to_degrees(), ra.to_degrees());
            near(d.to_degrees(), dec.to_degrees(), 1e-9);
            let (px, py) = sip.radec_to_pixel(ra, dec).unwrap();
            near(px + 1.0, x, 1e-6);
            near(py + 1.0, y, 1e-6);
            let inverse = numeric_inverse
                .world_to_pixel(&[ra.to_degrees(), dec.to_degrees()])
                .unwrap();
            near(px + 1.0, inverse[0], 1e-6);
            near(py + 1.0, inverse[1], 1e-6);
            count += 1;
        }
        if let Some(inverse) = j.get("world_to_pixel").and_then(Value::as_array) {
            for p in inverse {
                let pixel = sip.radec_to_pixel(
                    p["world"][0].as_f64().unwrap().to_radians(),
                    p["world"][1].as_f64().unwrap().to_radians(),
                );
                if p["pixel"].is_null() {
                    assert!(pixel.is_none());
                    continue;
                }
                let (x, y) = pixel.unwrap();
                near(x + 1.0, p["pixel"][0].as_f64().unwrap(), 1e-6);
                near(y + 1.0, p["pixel"][1].as_f64().unwrap(), 1e-6);
            }
        }
        if k.sip.is_none() {
            let tan = TanWcs::try_from(&k).unwrap();
            let back = TanWcs::from_header(&tan.to_header_cards().unwrap()).unwrap();
            assert_eq!(tan.crpix, back.crpix);
            for (a, b) in tan.cd.iter().flatten().zip(back.cd.iter().flatten()) {
                near(*a, *b, 1e-18);
            }
        } else {
            assert!(TanWcs::try_from(&k).is_err());
        }
    }
    eprintln!(
        "Validated {count} forward points against astropy and fitsio-pure, plus inverse grids"
    );
}

#[test]
fn low_order_sip_terms_are_required_by_astropy_truth() {
    let (k, j) = fixture("wcs_tan_sip");
    let sip = SipWcs::try_from(&k).unwrap();
    let mut old = sip.clone();
    for p in [&mut old.a, &mut old.b] {
        p[0][0] = 0.0;
        p[1][0] = 0.0;
        p[0][1] = 0.0;
    }
    let mut max_old_error = 0.0_f64;
    let mut max_new_error = 0.0_f64;
    for p in j["wcs"][0]["points"].as_array().unwrap() {
        let (x, y) = (
            p["pixel"][0].as_f64().unwrap() - 1.0,
            p["pixel"][1].as_f64().unwrap() - 1.0,
        );
        let truth = [
            p["world"][0].as_f64().unwrap(),
            p["world"][1].as_f64().unwrap(),
        ];
        let (r, d) = old.pixel_to_radec(x, y);
        max_old_error = max_old_error.max(
            (r.to_degrees() - truth[0])
                .abs()
                .max((d.to_degrees() - truth[1]).abs()),
        );
        let (r, d) = sip.pixel_to_radec(x, y);
        max_new_error = max_new_error.max(
            (r.to_degrees() - truth[0])
                .abs()
                .max((d.to_degrees() - truth[1]).abs()),
        );
    }
    assert!(max_old_error > 1e-6);
    assert!(max_new_error < 1e-9);
    eprintln!(
        "SIP low-order fixture max component error: old={max_old_error:.12e} deg, fixed={max_new_error:.12e} deg"
    );
}

#[test]
fn orientation_matches_astropy_column_scales_and_cd_angles() {
    let j: Value = serde_json::from_str(include_str!("fixtures/wcs/orientation.json")).unwrap();
    for (name, v) in j["cases"].as_object().unwrap() {
        let (k, _) = fixture(name);
        let sip = SipWcs::try_from(&k).unwrap();
        let o = sip.orientation().unwrap();
        near(o.rotation_deg, v["rotation_deg"].as_f64().unwrap(), 1e-12);
        assert_eq!(i64::from(o.parity), v["parity"].as_i64().unwrap());
        for i in 0..2 {
            near(
                o.pixel_scales_deg[i],
                v["pixel_scales_deg"][i].as_f64().unwrap(),
                1e-15,
            );
        }
        let mut flipped = sip.tan.clone();
        flipped.cd[0][0] *= -1.0;
        flipped.cd[1][0] *= -1.0;
        assert_eq!(flipped.orientation().unwrap().parity, -o.parity);
        let read = TanWcs::from_header(&flipped.to_header_cards().unwrap()).unwrap();
        assert_eq!(read.orientation().unwrap().parity, -o.parity);
    }
}

#[test]
fn reject_unrepresentable_headers_and_malformed_keys() {
    let (base, _) = fixture("wcs_proj_tan");
    for field in ["frame", "equinox", "pole", "dimensions", "cd", "unit"] {
        let mut k = base.clone();
        match field {
            "frame" => k.radesys = Some("FK4".into()),
            "equinox" => k.equinox = Some(1950.0),
            "pole" => k.lonpole = Some(90.0),
            "dimensions" => k.naxes.clear(),
            "cd" => k.cd.clear(),
            "unit" => k.cunit[0] = "m".into(),
            _ => unreachable!(),
        }
        assert!(TanWcs::try_from(&k).is_err(), "{field}");
    }
    let mut default = base.clone();
    default.radesys = None;
    default.equinox = None;
    assert!(TanWcs::try_from(&default).is_ok());
    default.equinox = Some(2000.0);
    assert!(TanWcs::try_from(&default).is_ok());
    for name in [
        "wcs_sin_freq_cube",
        "wcs_proj_stg_lonpole",
        "wcs_proj_wave_swapped",
    ] {
        let data = std::fs::read(format!(
            "{}/tests/fixtures/wcs/{name}.fits",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let f = parse_fits(&data).unwrap();
        assert!(SipWcs::from_header(&f.hdus[0].cards).is_err());
    }
}

#[test]
fn solved_wcs_round_trips_for_both_parities() {
    use zodiacal::{
        extraction::DetectedSource,
        index::builder::{IndexBuilderConfig, build_index},
        solver::{SolveOutcome, SolverConfig, solve_checked},
    };
    for parity in [-1.0, 1.0] {
        let truth = TanWcs {
            crval: [1.0, 0.4],
            crpix: [255.5, 255.5],
            cd: [[parity * 1e-5, 2e-6], [0.0, 1e-5]],
            image_size: [512.0, 512.0],
        };
        let mut sources = vec![];
        let mut catalog = vec![];
        for i in 0..25 {
            let x = 30.0 + ((i * 73 + 17) % 450) as f64;
            let y = 30.0 + ((i * i * 31 + 43) % 450) as f64;
            let (ra, dec) = truth.pixel_to_radec(x, y);
            catalog.push((i as u64, ra, dec, i as f64));
            sources.push(DetectedSource::new(x, y, 1000.0 - i as f64).unwrap());
        }
        let index = build_index(
            &catalog,
            &IndexBuilderConfig {
                scale_lower: 1e-5,
                scale_upper: 0.01,
                max_stars: 25,
                max_quads: 50_000,
            },
        );
        let report = solve_checked(
            &sources,
            &[&index],
            (512.0, 512.0),
            &SolverConfig::default(),
        )
        .unwrap();
        let SolveOutcome::Solved(solution) = report.outcome else {
            panic!("fixture did not solve")
        };
        assert_eq!(
            solution.wcs.orientation().unwrap().parity,
            if parity > 0.0 { 1 } else { -1 }
        );
        let cards = solution.wcs.to_header_cards().unwrap();
        let keys = WcsKeys::from_cards(&cards, None).unwrap().unwrap();
        let recovered = TanWcs::try_from(&keys).unwrap();
        assert_eq!(recovered.crpix, solution.wcs.crpix);
        for s in &sources {
            let before = solution.wcs.pixel_to_radec(s.x(), s.y());
            let after = recovered.pixel_to_radec(s.x(), s.y());
            sky_near(before.0.to_degrees(), after.0.to_degrees());
            near(before.1.to_degrees(), after.1.to_degrees(), 1e-9);
        }
    }
}

#[test]
fn swapped_axes_and_radian_units_normalize_without_changing_pixels() {
    let (base, _) = fixture("wcs_proj_tan");
    let expected = TanWcs::try_from(&base).unwrap();
    let mut keys = base.clone();
    keys.ctype.swap(0, 1);
    keys.crval = vec![base.crval[1].to_radians(), base.crval[0].to_radians()];
    keys.cd = vec![
        base.cd[2].to_radians(),
        base.cd[3].to_radians(),
        base.cd[0].to_radians(),
        base.cd[1].to_radians(),
    ];
    keys.cunit = vec!["rad".into(), "rad".into()];
    let sky = keys.celestial.as_mut().unwrap();
    sky.lon = 1;
    sky.lat = 0;
    let normalized = TanWcs::try_from(&keys).unwrap();
    let reference = Wcs::new(&keys).unwrap();
    for (x, y) in [(0.0, 0.0), (10.2, 27.3), (48.0, 32.0)] {
        let a = expected.pixel_to_radec(x, y);
        let b = normalized.pixel_to_radec(x, y);
        near(a.0, b.0, 1e-14);
        near(a.1, b.1, 1e-14);
        let world = reference.pixel_to_world(&[x + 1.0, y + 1.0]).unwrap();
        sky_near(b.0.to_degrees(), world[1]);
        near(b.1.to_degrees(), world[0], 1e-9);
    }
    let mut bad = SipWcs::from_tan(expected, 2);
    bad.a[2][2] = 1.0;
    assert!(bad.to_header_cards().is_err());
    bad.a[2][2] = 0.0;
    bad.a[0][0] = f64::NAN;
    assert!(bad.to_header_cards().is_err());
}
