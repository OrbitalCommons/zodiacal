#![cfg(all(feature = "cli", feature = "fits"))]
use fitsio_pure::{
    hdu::parse_fits,
    image::{ImageData, build_image_hdu},
};
use zodiacal::{
    geom::tan::TanWcs,
    index::builder::{IndexBuilderConfig, build_index},
};

#[test]
fn solve_cli_writes_wcs_without_changing_stored_pixels() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input.fits");
    let output = tmp.path().join("solved.fits");
    let index_path = tmp.path().join("index.zdcl");
    let (width, height) = (256usize, 192usize);
    let truth = TanWcs {
        crval: [1.0, 0.4],
        crpix: [127.5, 95.5],
        cd: [[-1e-5, 2e-6], [3e-6, 1e-5]],
        image_size: [width as f64, height as f64],
    };
    let mut pixels = vec![10.0f32; width * height];
    let mut catalog = vec![];
    let mut positions = vec![];
    // Irregular positions avoid the translations/rotations of a regular grid.
    let mut state = 314159_u64;
    for i in 0..25 {
        let (x, y) = loop {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = 20.0 + 216.0 * (state as f64 / u64::MAX as f64);
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let y = 20.0 + 152.0 * (state as f64 / u64::MAX as f64);
            if positions
                .iter()
                .all(|&(px, py): &(f64, f64)| (x - px).hypot(y - py) > 20.0)
            {
                break (x, y);
            }
        };
        let (ra, dec) = truth.pixel_to_radec(x, y);
        catalog.push((i as u64, ra, dec, i as f64));
        positions.push((x, y));
        for py in (y as usize - 5)..=(y as usize + 5) {
            for px in (x as usize - 5)..=(x as usize + 5) {
                // FITS rows reversed relative to the solver's top-row-first array.
                pixels[(height - 1 - py) * width + px] += (1000.0 - i as f64 * 20.0) as f32
                    * (-((px as f64 - x).powi(2) + (py as f64 - y).powi(2)) / 2.0).exp() as f32;
            }
        }
    }
    let bytes = build_image_hdu(-32, &[width, height], &ImageData::F32(pixels)).unwrap();
    std::fs::write(&input, &bytes).unwrap();
    let index = build_index(
        &catalog,
        &IndexBuilderConfig {
            scale_lower: 1e-5,
            scale_upper: 0.01,
            max_stars: 25,
            max_quads: 50_000,
        },
    );
    index.save(&index_path).unwrap();
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_zodiacal"))
        .arg("solve")
        .arg(&input)
        .arg("--index")
        .arg(&index_path)
        .arg("--output")
        .arg(&output)
        .args(["--timeout", "5", "--min-matches", "10"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let updated = std::fs::read(&output).unwrap();
    let old = parse_fits(&bytes).unwrap();
    let new = parse_fits(&updated).unwrap();
    assert_eq!(
        &bytes[old.hdus[0].data_start..],
        &updated[new.hdus[0].data_start..]
    );
    let wcs = TanWcs::from_header(&new.hdus[0].cards).unwrap();
    for (x, y) in positions {
        let (ra, dec) = truth.pixel_to_radec(x, y);
        let (px, py) = wcs.radec_to_pixel(ra, dec).unwrap();
        assert!(
            (px - x).hypot(py - (height as f64 - 1.0 - y)) < 0.02,
            "pixel residual {} at ({x},{y}); {}",
            (px - x).hypot(py - (height as f64 - 1.0 - y)),
            String::from_utf8_lossy(&result.stdout)
        );
    }
    assert_eq!(std::fs::read(input).unwrap(), bytes);
}
