#[cfg(feature = "fits")]
mod fits_output;

use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use ndarray::Array2;

use zodiacal::extraction::ExtractionConfig;
use zodiacal::index::builder::{CatalogBuilderConfig, build_index_from_catalog};
use zodiacal::index::{Index, IndexMetadata};
use zodiacal::solver::{
    SolveOutcome, SolveStats, SolverConfig, solve_checked, solve_image_checked,
};
use zodiacal::verify::VerifyConfig;

#[derive(Parser)]
#[command(name = "zodiacal", about = "Blind astrometry plate solver")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Solve a PNG image against prebuilt star indexes.
    Solve {
        /// Observation epoch as a Julian TCB year; required for retained DR4 models.
        #[arg(long)]
        obs_epoch: Option<f64>,
        /// JSON map of Gaia source IDs to calibrated G-band flux/reference-flux.
        #[arg(long, requires = "obs_epoch")]
        flux_ratios: Option<PathBuf>,

        /// Path to the image file (PNG, JPEG, etc.)
        image: PathBuf,

        /// Copy input FITS and replace the solved HDU WCS (requires fits feature).
        /// Refuses an existing output; image bytes and other HDUs are preserved.
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Path to index file(s). Can be repeated.
        #[arg(short, long, required = true)]
        index: Vec<PathBuf>,

        /// Max sources to extract from image.
        #[arg(long, default_value = "200")]
        max_sources: usize,

        /// Detection threshold in sigma units.
        #[arg(long, default_value = "5.0")]
        threshold_sigma: f64,

        /// Pixel scale range hint in arcsec/pixel (e.g. "0.5,5.0").
        #[arg(long)]
        scale_range: Option<String>,

        /// Code matching tolerance (squared L2 in code space).
        #[arg(long, default_value = "0.01")]
        code_tolerance: f64,

        /// Timeout per image in seconds (no limit if omitted).
        #[arg(long)]
        timeout: Option<f64>,

        /// Minimum number of matched stars to accept a solution.
        #[arg(long, default_value = "10")]
        min_matches: usize,

        /// Log-odds threshold to accept a solution.
        #[arg(long, default_value = "20.0")]
        log_odds_accept: f64,
    },

    /// Solve multiple images against prebuilt star indexes.
    BatchSolve {
        /// Directory containing image files (PNG or FITS).
        dir: PathBuf,

        /// Path to index file(s). Can be repeated.
        #[arg(short, long, required = true)]
        index: Vec<PathBuf>,

        /// Max sources to extract from each image.
        #[arg(long, default_value = "200")]
        max_sources: usize,

        /// Detection threshold in sigma units.
        #[arg(long, default_value = "5.0")]
        threshold_sigma: f64,

        /// Pixel scale range hint in arcsec/pixel (e.g. "0.5,5.0").
        #[arg(long)]
        scale_range: Option<String>,

        /// Code matching tolerance (squared L2 in code space).
        #[arg(long, default_value = "0.01")]
        code_tolerance: f64,

        /// Timeout per image in seconds (no limit if omitted).
        #[arg(long)]
        timeout: Option<f64>,

        /// Glob pattern for files within the directory (default: "*_data_raw.fits").
        #[arg(long, default_value = "*_data_raw.fits")]
        pattern: String,

        /// Minimum number of matched stars to accept a solution.
        #[arg(long, default_value = "10")]
        min_matches: usize,

        /// Log-odds threshold to accept a solution.
        #[arg(long, default_value = "20.0")]
        log_odds_accept: f64,

        /// Directory to write diagnostic JSON for failed cases.
        #[arg(long)]
        failures_dir: Option<PathBuf>,
    },

    /// Build a star index from a starfield binary catalog.
    BuildIndex {
        /// Path to a starfield binary catalog file.
        #[arg(short, long)]
        catalog: PathBuf,

        /// Output path for the zodiacal index file.
        #[arg(short, long)]
        output: PathBuf,

        /// Minimum quad scale in arcseconds.
        #[arg(long, default_value = "30.0")]
        scale_lower: f64,

        /// Maximum quad scale in arcseconds.
        #[arg(long, default_value = "1800.0")]
        scale_upper: f64,

        /// Maximum brightest stars per HEALPix cell.
        #[arg(long, default_value = "10")]
        max_stars_per_cell: usize,

        /// Maximum number of quads to generate (auto-computed if omitted).
        #[arg(long)]
        max_quads: Option<usize>,

        /// HEALPix depth for star uniformization (auto if omitted).
        #[arg(long)]
        uniformize_depth: Option<u8>,

        /// Number of quad-building passes per cell.
        #[arg(long, default_value = "16")]
        passes: usize,

        /// Maximum times a star can appear in quads.
        #[arg(long, default_value = "8")]
        max_reuse: usize,
    },

    /// Build a series of narrow-band indexes (astrometry.net style).
    BuildIndexSeries {
        /// Path to a starfield binary catalog file.
        #[arg(short, long)]
        catalog: PathBuf,

        /// Output prefix for index files (e.g. "my_index" -> "my_index_00.zdcl", ...).
        #[arg(short, long)]
        output_prefix: PathBuf,

        /// Minimum quad scale in arcseconds.
        #[arg(long, default_value = "10.0")]
        scale_lower: f64,

        /// Maximum quad scale in arcseconds.
        #[arg(long, default_value = "600.0")]
        scale_upper: f64,

        /// Scale factor between bands (default: sqrt(2) ≈ 1.414).
        #[arg(long, default_value = "1.4142135623730951")]
        scale_factor: f64,

        /// Maximum brightest stars per HEALPix cell.
        #[arg(long, default_value = "30")]
        max_stars_per_cell: usize,

        /// Number of quad-building passes per cell.
        #[arg(long, default_value = "16")]
        passes: usize,

        /// Maximum times a star can appear in quads.
        #[arg(long, default_value = "8")]
        max_reuse: usize,

        /// Maximum HEALPix depth (caps memory usage for fine-scale bands).
        #[arg(long, default_value = "8")]
        max_depth: u8,
    },

    /// Diagnose extraction by comparing detected sources to index stars.
    Diagnose {
        /// Path to the image file
        image: PathBuf,

        /// Path to the index file
        #[arg(short, long)]
        index: PathBuf,

        /// Known RA of field center (degrees)
        #[arg(long)]
        ra: f64,

        /// Known Dec of field center (degrees)
        #[arg(long)]
        dec: f64,

        /// Known pixel scale (arcsec/pixel)
        #[arg(long)]
        scale: f64,

        /// Detection threshold in sigma units
        #[arg(long, default_value = "5.0")]
        threshold_sigma: f64,

        /// Max sources to extract
        #[arg(long, default_value = "200")]
        max_sources: usize,
    },

    /// Extract sources from an image and write them as JSON.
    #[command(allow_negative_numbers = true)]
    Extract {
        /// Path to the image file (PNG, JPEG, FITS, etc.)
        image: PathBuf,

        /// Output JSON file (stdout if omitted).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Detection threshold in sigma units.
        #[arg(long, default_value = "5.0")]
        threshold_sigma: f64,

        /// Max sources to extract.
        #[arg(long, default_value = "200")]
        max_sources: usize,

        /// Known RA of field center in degrees (stored in JSON metadata).
        #[arg(long)]
        ra: Option<f64>,

        /// Known Dec of field center in degrees (stored in JSON metadata).
        #[arg(long)]
        dec: Option<f64>,

        /// Known plate scale in arcsec/pixel (stored in JSON metadata).
        #[arg(long)]
        plate_scale: Option<f64>,
    },

    /// Display metadata and summary for a zodiacal index file.
    Info {
        /// Path to the index file (.zdcl).
        index: PathBuf,
    },
}

#[cfg(feature = "fits")]
fn load_fits_with_hdu(path: &Path) -> (Array2<f32>, usize) {
    use fitsio_pure::compat::fitsfile::FitsFile;
    use fitsio_pure::compat::hdu::HduInfo;
    use fitsio_pure::compat::images::ReadPixels;

    let fitsfile = FitsFile::open(path).unwrap_or_else(|e| {
        eprintln!("Failed to open FITS file {}: {e}", path.display());
        process::exit(1);
    });

    // Find first image HDU with 2+ axes. Try primary first, then extensions.
    let num_hdus = fitsfile.num_hdus().unwrap_or(1);
    let mut found = None;
    for i in 0..num_hdus {
        if let Ok(hdu) = fitsfile.hdu(i)
            && let Ok(HduInfo::ImageInfo { ref shape, .. }) = hdu.info(&fitsfile)
            && shape.len() >= 2
        {
            found = Some((hdu, shape.clone(), i));
            break;
        }
    }

    let (hdu, shape, hdu_index) = found.unwrap_or_else(|| {
        eprintln!("No image HDU with data found in FITS file");
        process::exit(1);
    });

    // The shape is row-major, as in fitsio: [.., NAXIS2, NAXIS1]. NAXIS1 is
    // the fastest-varying axis = image cols (width), NAXIS2 = image rows
    // (height), origin bottom-left.
    let cols = shape[shape.len() - 1];
    let rows = shape[shape.len() - 2];
    eprintln!("FITS: {}x{}", cols, rows);

    // Read pixels as f32 (compat API handles BSCALE/BZERO automatically)
    let pixels: Vec<f32> = f32::read_image(&fitsfile, &hdu).unwrap_or_else(|e| {
        eprintln!("Failed to read FITS pixel data: {e}");
        process::exit(1);
    });

    let expected = cols * rows;
    if pixels.len() != expected {
        eprintln!(
            "FITS pixel count mismatch: expected {} ({}x{}), got {}",
            expected,
            cols,
            rows,
            pixels.len()
        );
        process::exit(1);
    }

    // FITS storage is NAXIS1-fastest, so the buffer is laid out as
    // (rows, cols) row-major with row 0 = NAXIS2=1 = bottom of the image.
    // ndarray Array2 conventionally puts row 0 at the top, so flip rows.
    let arr = Array2::from_shape_vec((rows, cols), pixels).unwrap_or_else(|e| {
        eprintln!("Failed to reshape FITS data: {e}");
        process::exit(1);
    });
    (arr.slice(ndarray::s![..;-1, ..]).to_owned(), hdu_index)
}

#[cfg(feature = "fits")]
fn load_fits(path: &Path) -> Array2<f32> {
    load_fits_with_hdu(path).0
}

fn load_png(path: &Path) -> Array2<f32> {
    let img = image::open(path).unwrap_or_else(|e| {
        eprintln!("Failed to load image {}: {e}", path.display());
        process::exit(1);
    });
    let gray = img.to_luma32f();
    let (width, height) = gray.dimensions();
    let raw: Vec<f32> = gray.into_raw();
    Array2::from_shape_vec((height as usize, width as usize), raw).unwrap_or_else(|e| {
        eprintln!("Failed to reshape image data: {e}");
        process::exit(1);
    })
}

fn load_image(path: &Path) -> Array2<f32> {
    match path.extension().and_then(|e| e.to_str()) {
        #[cfg(feature = "fits")]
        Some("fits" | "fit" | "fts") => load_fits(path),
        #[cfg(not(feature = "fits"))]
        Some("fits" | "fit" | "fts") => {
            eprintln!("FITS support not enabled. Build with --features fits");
            process::exit(1);
        }
        _ => load_png(path),
    }
}

fn parse_scale_range(s: &str) -> (f64, f64) {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 2 {
        eprintln!("scale-range must be two comma-separated values (e.g. \"0.5,5.0\")");
        process::exit(1);
    }
    let lo: f64 = parts[0].trim().parse().unwrap_or_else(|_| {
        eprintln!("Invalid scale-range lower bound: {}", parts[0]);
        process::exit(1);
    });
    let hi: f64 = parts[1].trim().parse().unwrap_or_else(|_| {
        eprintln!("Invalid scale-range upper bound: {}", parts[1]);
        process::exit(1);
    });
    (lo, hi)
}

fn print_solve_stats(stats: &SolveStats) {
    for epoch in stats.index_epochs.iter().filter(|e| e.stale) {
        eprintln!(
            "Index {} positions at J{:.3}, observation J{:.3}: {:.1} year separation{}",
            epoch.index,
            epoch.position_epoch,
            epoch.observation_epoch,
            epoch.delta_years.abs(),
            if epoch.assumed_legacy {
                " (catalog epoch inferred)"
            } else {
                ""
            }
        );
    }

    eprintln!(
        "Stats: verified={}, accepted={}",
        stats.n_verified,
        if stats.accepted_log_odds.is_some() {
            "yes"
        } else {
            "no"
        }
    );
    if let Some((lo, nm)) = stats.best_rejected {
        eprintln!("  Best rejected: lo={:.1}, matches={}", lo, nm);
    }
    if let Some(lo) = stats.accepted_log_odds {
        eprintln!("  Accepted log-odds: {:.1}", lo);
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_solve(
    obs_epoch: Option<f64>,
    flux_ratios_path: Option<&Path>,
    image_path: &Path,
    output_path: Option<&Path>,
    index_paths: &[PathBuf],
    max_sources: usize,
    threshold_sigma: f64,
    scale_range: Option<(f64, f64)>,
    code_tolerance: f64,
    timeout: Option<Duration>,
    min_matches: usize,
    log_odds_accept: f64,
) {
    let is_fits = image_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "fits" | "fit" | "fts"));
    if output_path.is_some() && (!cfg!(feature = "fits") || !is_fits) {
        eprintln!("--output requires a FITS input and the fits feature");
        process::exit(2);
    }
    #[cfg(feature = "fits")]
    let (array, solved_hdu) = if is_fits {
        load_fits_with_hdu(image_path)
    } else {
        (load_image(image_path), 0)
    };
    #[cfg(not(feature = "fits"))]
    let array = load_image(image_path);
    let (h, w) = array.dim();
    eprintln!("Loaded image: {w} x {h} pixels");

    let flux_ratios: std::collections::BTreeMap<u64, f64> = flux_ratios_path
        .map(|p| {
            std::fs::File::open(p)
                .map_err(std::io::Error::other)
                .and_then(|f| serde_json::from_reader(f).map_err(std::io::Error::other))
                .unwrap_or_else(|e| {
                    eprintln!("Cannot read flux ratios: {e}");
                    process::exit(2)
                })
        })
        .unwrap_or_default();
    let indexes: Vec<Index> = index_paths
        .iter()
        .map(|p| {
            let loaded = match obs_epoch {
                Some(epoch) => {
                    // Report the stored epoch before optional model preparation
                    // updates the in-memory geometry to the observation epoch.
                    if let Ok(source) = zodiacal::index::source::ZdclFile::open(p) {
                        let stored_epoch = zodiacal::index::source::IndexSource::metadata(&source)
                            .map_or(2016.0, IndexMetadata::position_epoch);
                        if (epoch - stored_epoch).abs() > 5.0 {
                            eprintln!("{}: stored positions J{stored_epoch:.3}, observation J{epoch:.3}; preparing a distant epoch", p.display());
                        }
                    }
                    zodiacal::astrometry::load_index_at(p, epoch, &flux_ratios)
                },
                None if p.with_extension("zdcl.nss.json").exists() => Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "DR4 astrometry sidecar requires --obs-epoch",
                )),
                None => Index::load(p),
            };
            loaded.unwrap_or_else(|e| {
                eprintln!("Failed to load {}: {e}", p.display());
                process::exit(2)
            })
        })
        .collect();
    let index_refs: Vec<&Index> = indexes.iter().collect();
    eprintln!("Loaded {} index(es)", indexes.len());

    let extraction_config = ExtractionConfig {
        threshold_sigma,
        max_sources,
        ..ExtractionConfig::default()
    };
    let solver_config = SolverConfig {
        obs_epoch,
        scale_range,
        code_tolerance,
        timeout,
        verify: VerifyConfig {
            min_matches,
            log_odds_accept,
            ..VerifyConfig::default()
        },
        ..SolverConfig::default()
    };

    let report = solve_image_checked(&array, &index_refs, &extraction_config, &solver_config)
        .unwrap_or_else(|e| {
            eprintln!("Invalid solver input: {e}");
            process::exit(2);
        });
    let stats = report.stats;
    print_solve_stats(&stats);
    match report.outcome {
        SolveOutcome::Solved(solution) => {
            #[cfg(feature = "fits")]
            if let Some(output) = output_path {
                fits_output::write(image_path, output, solved_hdu, &solution.wcs).unwrap_or_else(
                    |e| {
                        eprintln!("Failed to write solved FITS: {e}");
                        process::exit(1);
                    },
                );
            }
            let (ra, dec) = solution.wcs.field_center();
            let scale_arcsec = solution.wcs.pixel_scale() * 3600.0;
            let rotation = f64::atan2(solution.wcs.cd[1][0], solution.wcs.cd[0][0]).to_degrees();

            println!("Solved!");
            println!(
                "  Field center: RA = {:.4} deg, Dec = {:+.4} deg",
                ra.to_degrees(),
                dec.to_degrees()
            );
            println!("  Pixel scale: {:.3} arcsec/pixel", scale_arcsec);
            println!("  Rotation: {:.1} deg", rotation);
            println!(
                "  Matched: {}, Distractors: {}, Log-odds: {:.1}",
                solution.verify_result.n_matched,
                solution.verify_result.n_distractor,
                solution.verify_result.log_odds
            );
        }
        SolveOutcome::TimedOut | SolveOutcome::NoMatch => {
            eprintln!("No solution found.");
            process::exit(1);
        }
    }
}

fn discover_batch_files(pattern: &Path) -> Result<Vec<PathBuf>, String> {
    let pattern_str = pattern
        .to_str()
        .ok_or_else(|| format!("glob path is not valid UTF-8: {}", pattern.display()))?;
    let paths = glob::glob(pattern_str)
        .map_err(|e| format!("invalid glob pattern '{}': {e}", pattern.display()))?;
    let mut files = paths
        .map(|entry| {
            entry.map_err(|e| format!("cannot access {}: {}", e.path().display(), e.error()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    files.sort();
    Ok(files)
}

fn cmd_batch_solve(
    dir: &Path,
    index_paths: &[PathBuf],
    extraction_config: &ExtractionConfig,
    solver_config: &SolverConfig,
    pattern: &str,
    failures_dir: Option<&Path>,
) {
    let indexes: Vec<Index> = index_paths
        .iter()
        .map(|p| {
            if p.with_extension("zdcl.nss.json").exists() {
                eprintln!("Nonlinear astrometry requires an observation epoch: use solve --obs-epoch for each image instead of batch-solve");
                process::exit(1);
            }
            Index::load(p).unwrap_or_else(|e| {
                eprintln!("Failed to load index {}: {e}", p.display());
                process::exit(1);
            })
        })
        .collect();
    let index_refs: Vec<&Index> = indexes.iter().collect();
    eprintln!("Loaded {} index(es)", indexes.len());

    let glob_pattern = dir.join(pattern);
    let files = discover_batch_files(&glob_pattern).unwrap_or_else(|e| {
        eprintln!("Failed to discover batch files: {e}");
        process::exit(1);
    });

    if files.is_empty() {
        eprintln!("No files matched pattern '{}'", glob_pattern.display());
        process::exit(1);
    }
    eprintln!("Found {} images to solve\n", files.len());

    let mut n_solved = 0;
    let mut n_failed = 0;
    let mut solve_times: Vec<f64> = Vec::new();
    let mut all_accepted_log_odds: Vec<f64> = Vec::new();
    let mut best_rejected_overall: Option<(f64, usize)> = None;
    let mut all_n_verified: Vec<usize> = Vec::new();

    for (i, file) in files.iter().enumerate() {
        let name = file.file_name().unwrap().to_string_lossy();
        eprint!("[{:3}/{}] {}: ", i + 1, files.len(), name);

        let t0 = Instant::now();
        let report = if file.extension().is_some_and(|e| e == "json") {
            let reader = std::fs::File::open(file).unwrap_or_else(|e| {
                eprintln!("Failed to open {}: {e}", file.display());
                process::exit(1);
            });
            let sj = zodiacal::extraction::read_sources_json(reader).unwrap_or_else(|e| {
                eprintln!("Failed to parse {}: {e}", file.display());
                process::exit(1);
            });
            solve_checked(
                &sj.sources,
                &index_refs,
                (sj.image_width, sj.image_height),
                solver_config,
            )
        } else {
            let array = load_image(file);
            solve_image_checked(&array, &index_refs, extraction_config, solver_config)
        }
        .unwrap_or_else(|e| {
            eprintln!("Invalid solver input in {}: {e}", file.display());
            process::exit(2);
        });
        let timed_out = matches!(report.outcome, SolveOutcome::TimedOut);
        let stats = report.stats;
        let elapsed = t0.elapsed().as_secs_f64();

        all_n_verified.push(stats.n_verified);
        if let Some((lo, nm)) = stats.best_rejected {
            match best_rejected_overall {
                None => best_rejected_overall = Some((lo, nm)),
                Some((best_lo, _)) if lo > best_lo => {
                    best_rejected_overall = Some((lo, nm));
                }
                _ => {}
            }
        }
        if let Some(lo) = stats.accepted_log_odds {
            all_accepted_log_odds.push(lo);
        }

        match report.outcome {
            SolveOutcome::Solved(solution) => {
                let (ra, dec) = solution.wcs.field_center();
                let best_reject_lo = stats.best_rejected.map(|(lo, _)| lo).unwrap_or(0.0);
                eprintln!(
                    "SOLVED in {:.1}s  RA={:.8} Dec={:+.8}  matched={}  verified={}  accept_lo={:.1}  best_reject_lo={:.1}",
                    elapsed,
                    ra.to_degrees(),
                    dec.to_degrees(),
                    solution.verify_result.n_matched,
                    stats.n_verified,
                    solution.verify_result.log_odds,
                    best_reject_lo,
                );
                n_solved += 1;
                solve_times.push(elapsed);
            }
            SolveOutcome::TimedOut | SolveOutcome::NoMatch => {
                let (best_lo, best_nm) = stats.best_rejected.unwrap_or((0.0, 0));
                eprintln!(
                    "FAILED in {:.1}s  verified={}  best_lo={:.1}({}m){}",
                    elapsed,
                    stats.n_verified,
                    best_lo,
                    best_nm,
                    if timed_out { "  TIMEOUT" } else { "" },
                );
                if let Some(fdir) = failures_dir {
                    std::fs::create_dir_all(fdir).ok();
                    let diag = serde_json::json!({
                        "file": name.to_string(),
                        "elapsed_s": elapsed,
                        "timed_out": timed_out,
                        "n_verified": stats.n_verified,
                        "best_rejected": stats.best_rejected.map(|(lo, nm)| {
                            serde_json::json!({"log_odds": lo, "n_matched": nm})
                        }),
                        "best_rejected_wcs": stats.best_rejected_wcs,
                    });
                    let stem = file.file_stem().unwrap().to_string_lossy();
                    let diag_path = fdir.join(format!("{stem}.diag.json"));
                    if let Ok(f) = std::fs::File::create(&diag_path) {
                        serde_json::to_writer_pretty(f, &diag).ok();
                    }
                }
                n_failed += 1;
            }
        }
    }

    let total = n_solved + n_failed;
    eprintln!("\n========== RESULTS ==========");
    eprintln!(
        "Solved: {}/{} ({:.0}%)",
        n_solved,
        total,
        100.0 * n_solved as f64 / total as f64
    );
    eprintln!("Failed: {}/{}", n_failed, total);

    if !solve_times.is_empty() {
        solve_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min = solve_times[0];
        let max = solve_times[solve_times.len() - 1];
        let median = solve_times[solve_times.len() / 2];
        let mean = solve_times.iter().sum::<f64>() / solve_times.len() as f64;
        eprintln!("\nSolve time distribution:");
        eprintln!("  Min:    {:.2}s", min);
        eprintln!("  Median: {:.2}s", median);
        eprintln!("  Mean:   {:.2}s", mean);
        eprintln!("  Max:    {:.2}s", max);

        let buckets = [1.0, 5.0, 10.0, 30.0, 60.0];
        eprintln!("\n  Cumulative:");
        for &b in &buckets {
            let count = solve_times.iter().filter(|&&t| t <= b).count();
            eprintln!(
                "    <= {:4.0}s: {:3} ({:.0}%)",
                b,
                count,
                100.0 * count as f64 / solve_times.len() as f64
            );
        }
    }

    let total_verified: usize = all_n_verified.iter().sum();
    let mean_verified = total_verified as f64 / total as f64;
    eprintln!("\n--- Verification stats ---");
    eprintln!(
        "Total verifications: {} (mean {:.0}/image)",
        total_verified, mean_verified
    );

    if !all_accepted_log_odds.is_empty() {
        all_accepted_log_odds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min = all_accepted_log_odds[0];
        let max = all_accepted_log_odds[all_accepted_log_odds.len() - 1];
        let median = all_accepted_log_odds[all_accepted_log_odds.len() / 2];
        eprintln!(
            "Accepted log-odds (n={}): min={:.1}, median={:.1}, max={:.1}",
            all_accepted_log_odds.len(),
            min,
            median,
            max,
        );
    }
    if let Some((lo, nm)) = best_rejected_overall {
        eprintln!("Best rejected overall: lo={:.1}, matches={}", lo, nm);
    }
}

fn cmd_info(index_path: &Path) {
    let index = Index::load(index_path).unwrap_or_else(|e| {
        eprintln!("Failed to load index {}: {e}", index_path.display());
        process::exit(1);
    });

    println!("Index: {}", index_path.display());
    println!("  Stars: {}", index.stars.len());
    println!("  Quads: {}", index.quads.len());
    println!(
        "  Scale: {:.2}\" - {:.2}\"",
        index.scale_lower.to_degrees() * 3600.0,
        index.scale_upper.to_degrees() * 3600.0
    );

    if let Some(meta) = &index.metadata {
        println!("  Build metadata:");
        println!(
            "    Scale band: {:.2}\" - {:.2}\"",
            meta.scale_lower_arcsec, meta.scale_upper_arcsec
        );
        println!("    Uniformize depth: {}", meta.uniformize_depth);
        println!("    Quad depth: {}", meta.quad_depth);
        println!("    Max stars/cell: {}", meta.max_stars_per_cell);
        println!("    Passes: {}", meta.passes);
        println!("    Max reuse: {}", meta.max_reuse);
        println!("    Build timestamp: {}", meta.build_timestamp);
        if let Some(cat) = &meta.catalog_path {
            println!("    Catalog: {cat}");
        }
        if let Some(bi) = meta.band_index {
            println!("    Band index: {bi}");
        }
        if let Some(sf) = meta.scale_factor {
            println!("    Scale factor: {sf:.4}");
        }
        if let Some((lo, hi)) = meta.mag_range {
            println!("    Magnitude range: {lo:.2} - {hi:.2}");
        }
    } else {
        println!("  (no build metadata - v1 index)");
    }
}

fn cmd_build_index(catalog_path: &Path, output_path: &Path, config: &CatalogBuilderConfig) {
    use starfield::catalogs::MinimalCatalog;

    let quad_depth = config.effective_quad_depth();
    let n_cells = cdshealpix::nested::n_hash(quad_depth);
    let max_quads = config.effective_max_quads();
    eprintln!(
        "Index params: depth={}, cells={}, quads_per_cell={}, max_quads={}",
        quad_depth,
        n_cells,
        max_quads / n_cells as usize,
        max_quads
    );

    let catalog = MinimalCatalog::load(catalog_path).unwrap_or_else(|e| {
        eprintln!("Failed to load catalog {}: {e}", catalog_path.display());
        process::exit(1);
    });
    eprintln!("Loaded catalog: {} stars", catalog.len());

    let mut index = build_index_from_catalog(&catalog, config);
    eprintln!(
        "Built index: {} stars, {} quads",
        index.stars.len(),
        index.quads.len()
    );

    let mag_range = if index.stars.is_empty() {
        None
    } else {
        let min = index
            .stars
            .iter()
            .map(|s| s.mag)
            .fold(f64::INFINITY, f64::min);
        let max = index
            .stars
            .iter()
            .map(|s| s.mag)
            .fold(f64::NEG_INFINITY, f64::max);
        Some((min, max))
    };
    index.metadata = Some(IndexMetadata {
        astrometry: None,
        scale_lower_arcsec: config.scale_lower.to_degrees() * 3600.0,
        scale_upper_arcsec: config.scale_upper.to_degrees() * 3600.0,
        n_stars: index.stars.len(),
        n_quads: index.quads.len(),
        max_stars_per_cell: config.max_stars_per_cell,
        uniformize_depth: config.effective_uniformize_depth(),
        quad_depth: config.effective_quad_depth(),
        passes: config.passes,
        max_reuse: config.max_reuse,
        build_timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        catalog_path: Some(catalog_path.display().to_string()),
        band_index: None,
        scale_factor: None,
        mag_range,
    });

    index.save(output_path).unwrap_or_else(|e| {
        eprintln!("Failed to save index {}: {e}", output_path.display());
        process::exit(1);
    });
    eprintln!("Saved index to {}", output_path.display());
}

#[allow(clippy::too_many_arguments)]
fn cmd_build_index_series(
    catalog_path: &Path,
    output_prefix: &Path,
    scale_lower: f64,
    scale_upper: f64,
    scale_factor: f64,
    max_stars_per_cell: usize,
    passes: usize,
    max_reuse: usize,
    max_depth: u8,
) {
    use starfield::catalogs::MinimalCatalog;

    if !scale_lower.is_finite()
        || !scale_upper.is_finite()
        || scale_lower <= 0.0
        || scale_upper <= scale_lower
        || !scale_factor.is_finite()
        || scale_factor <= 1.0
    {
        eprintln!(
            "Invalid scales: require finite 0 < --scale-lower < --scale-upper and finite --scale-factor > 1"
        );
        process::exit(1);
    }

    // Compute bands: each band covers [lo, lo * scale_factor].
    let mut bands: Vec<(f64, f64)> = Vec::new();
    let mut lo = scale_lower;
    while lo < scale_upper {
        let hi = (lo * scale_factor).min(scale_upper);
        if hi <= lo {
            eprintln!("Scale factor is too close to 1 to advance the band bounds");
            process::exit(1);
        }
        bands.push((lo, hi));
        lo = hi;
        if (hi - scale_upper).abs() < 1e-10 {
            break;
        }
    }

    eprintln!(
        "Building {} narrow-band indexes from {:.1}\" to {:.1}\" (factor {:.4}, max_depth={})",
        bands.len(),
        scale_lower,
        scale_upper,
        scale_factor,
        max_depth,
    );
    for (i, (lo, hi)) in bands.iter().enumerate() {
        eprintln!("  Band {:2}: {:8.2}\" - {:8.2}\"", i, lo, hi);
    }

    let catalog = MinimalCatalog::load(catalog_path).unwrap_or_else(|e| {
        eprintln!("Failed to load catalog {}: {e}", catalog_path.display());
        process::exit(1);
    });
    eprintln!("Loaded catalog: {} stars", catalog.len());

    for (i, (lo, hi)) in bands.iter().enumerate() {
        let output_path = PathBuf::from(format!("{}_{:02}.zdcl", output_prefix.display(), i));

        // Cap the auto-computed depth to max_depth.
        let auto_depth =
            zodiacal::index::builder::depth_for_scale((*hi / 3600.0_f64).to_radians() * 2.0);
        let depth = auto_depth.min(max_depth);

        let config = CatalogBuilderConfig {
            scale_lower: (*lo / 3600.0).to_radians(),
            scale_upper: (*hi / 3600.0).to_radians(),
            max_stars_per_cell,
            max_quads: None,
            uniformize_depth: Some(depth),
            quad_depth: Some(depth),
            passes,
            max_reuse,
        };

        let n_cells = cdshealpix::nested::n_hash(depth);
        let max_quads = config.effective_max_quads();
        eprintln!(
            "\n[Band {:2}/{:2}] {:.1}\"-{:.1}\"  depth={} cells={} max_quads={}",
            i + 1,
            bands.len(),
            lo,
            hi,
            depth,
            n_cells,
            max_quads
        );

        let mut index = build_index_from_catalog(&catalog, &config);
        eprintln!(
            "  Built: {} stars, {} quads",
            index.stars.len(),
            index.quads.len()
        );

        let mag_range = if index.stars.is_empty() {
            None
        } else {
            let min = index
                .stars
                .iter()
                .map(|s| s.mag)
                .fold(f64::INFINITY, f64::min);
            let max = index
                .stars
                .iter()
                .map(|s| s.mag)
                .fold(f64::NEG_INFINITY, f64::max);
            Some((min, max))
        };
        index.metadata = Some(IndexMetadata {
            astrometry: None,
            scale_lower_arcsec: *lo,
            scale_upper_arcsec: *hi,
            n_stars: index.stars.len(),
            n_quads: index.quads.len(),
            max_stars_per_cell,
            uniformize_depth: depth,
            quad_depth: depth,
            passes,
            max_reuse,
            build_timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs(),
            catalog_path: Some(catalog_path.display().to_string()),
            band_index: Some(i),
            scale_factor: Some(scale_factor),
            mag_range,
        });

        index.save(&output_path).unwrap_or_else(|e| {
            eprintln!("Failed to save index {}: {e}", output_path.display());
            process::exit(1);
        });
        eprintln!("  Saved to {}", output_path.display());
    }

    eprintln!("\nDone! Built {} index files.", bands.len());
}

fn cmd_diagnose(
    image_path: &Path,
    index_path: &Path,
    ra_deg: f64,
    dec_deg: f64,
    scale_arcsec: f64,
    threshold_sigma: f64,
    max_sources: usize,
) {
    use zodiacal::extraction::extract_sources;
    use zodiacal::geom::sphere::{angular_distance, radec_to_xyz};
    use zodiacal::geom::tan::TanWcs;

    let array = load_image(image_path);
    let (h, w) = array.dim();
    eprintln!("Image: {w} x {h} pixels");

    let index = Index::load(index_path).unwrap_or_else(|e| {
        eprintln!("Failed to load index: {e}");
        process::exit(1);
    });
    eprintln!(
        "Index: {} stars, {} quads",
        index.stars.len(),
        index.quads.len()
    );

    // Extract sources.
    let config = ExtractionConfig {
        threshold_sigma,
        max_sources,
        ..ExtractionConfig::default()
    };
    let sources = extract_sources(&array, &config);
    eprintln!("Extracted sources: {}", sources.len());
    for (i, src) in sources.iter().take(10).enumerate() {
        eprintln!(
            "  src[{i:3}] ({:7.1}, {:7.1}) flux={:.0}",
            src.x(),
            src.y(),
            src.flux()
        );
    }

    // Try all 8 CD matrix sign/axis combinations to find the correct WCS.
    let scale_deg = scale_arcsec / 3600.0;
    let scale_rad = scale_deg.to_radians();
    let cd_combos: Vec<([[f64; 2]; 2], &str)> = vec![
        ([[scale_rad, 0.0], [0.0, scale_rad]], "RA+ Dec+"),
        ([[scale_rad, 0.0], [0.0, -scale_rad]], "RA+ Dec-"),
        ([[-scale_rad, 0.0], [0.0, scale_rad]], "RA- Dec+"),
        ([[-scale_rad, 0.0], [0.0, -scale_rad]], "RA- Dec-"),
        ([[0.0, scale_rad], [scale_rad, 0.0]], "swapped RA+ Dec+"),
        ([[0.0, scale_rad], [-scale_rad, 0.0]], "swapped RA+ Dec-"),
        ([[0.0, -scale_rad], [scale_rad, 0.0]], "swapped RA- Dec+"),
        ([[0.0, -scale_rad], [-scale_rad, 0.0]], "swapped RA- Dec-"),
    ];

    eprintln!("\nCD matrix matching (50px radius, top 50 sources):");
    for (cd, name) in &cd_combos {
        let wcs = TanWcs {
            crval: [ra_deg.to_radians(), dec_deg.to_radians()],
            crpix: [w as f64 / 2.0, h as f64 / 2.0],
            cd: *cd,
            image_size: [w as f64, h as f64],
        };

        let (center_ra, center_dec) = wcs.field_center();
        let center_xyz = radec_to_xyz(center_ra, center_dec);
        let field_radius = wcs.field_radius();
        let radius_sq = 2.0 * (1.0 - field_radius.cos());

        let nearby = index.star_tree.range_search(&center_xyz, radius_sq);
        let mut ref_pixels: Vec<(f64, f64)> = Vec::new();
        for result in &nearby {
            let star = &index.stars[result.index];
            if let Some((px, py)) = wcs.radec_to_pixel(star.ra, star.dec)
                && px >= 0.0
                && px <= w as f64
                && py >= 0.0
                && py <= h as f64
            {
                ref_pixels.push((px, py));
            }
        }

        let match_radius = 50.0;
        let mut n_matched = 0;
        let mut total_dist = 0.0;
        for src in sources.iter().take(50) {
            let mut best_dist = f64::MAX;
            for &(rx, ry) in &ref_pixels {
                let d = ((src.x() - rx).powi(2) + (src.y() - ry).powi(2)).sqrt();
                if d < best_dist {
                    best_dist = d;
                }
            }
            if best_dist < match_radius {
                n_matched += 1;
                total_dist += best_dist;
            }
        }

        let avg = if n_matched > 0 {
            total_dist / n_matched as f64
        } else {
            0.0
        };
        eprintln!(
            "  {name:20}: {n_matched:2}/50 matched ({} refs), avg dist {avg:.1}px",
            ref_pixels.len()
        );
    }

    // Reverse match: try all 8 CD combos and y-flip, projecting sources to sky
    // and searching for nearest index stars.
    let search_radius_rad: f64 = 0.0003; // ~1 arcmin
    let search_radius_sq = 2.0 * (1.0 - search_radius_rad.cos());
    let n_check = sources.len().min(30);

    struct WcsCombo {
        cd: [[f64; 2]; 2],
        swap_xy: bool,
        flip_y: bool,
        name: &'static str,
    }
    let ps = scale_rad;
    let wcs_combos: Vec<WcsCombo> = vec![
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, ps]],
            swap_xy: false,
            flip_y: false,
            name: "cd[-,+] xy",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, -ps]],
            swap_xy: false,
            flip_y: false,
            name: "cd[-,-] xy",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, ps]],
            swap_xy: false,
            flip_y: false,
            name: "cd[+,+] xy",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, -ps]],
            swap_xy: false,
            flip_y: false,
            name: "cd[+,-] xy",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, ps]],
            swap_xy: true,
            flip_y: false,
            name: "cd[-,+] yx",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, -ps]],
            swap_xy: true,
            flip_y: false,
            name: "cd[-,-] yx",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, ps]],
            swap_xy: true,
            flip_y: false,
            name: "cd[+,+] yx",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, -ps]],
            swap_xy: true,
            flip_y: false,
            name: "cd[+,-] yx",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, ps]],
            swap_xy: false,
            flip_y: true,
            name: "cd[-,+] xy yf",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, -ps]],
            swap_xy: false,
            flip_y: true,
            name: "cd[-,-] xy yf",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, ps]],
            swap_xy: true,
            flip_y: true,
            name: "cd[-,+] yx yf",
        },
        WcsCombo {
            cd: [[-ps, 0.0], [0.0, -ps]],
            swap_xy: true,
            flip_y: true,
            name: "cd[-,-] yx yf",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, ps]],
            swap_xy: true,
            flip_y: true,
            name: "cd[+,+] yx yf",
        },
        WcsCombo {
            cd: [[ps, 0.0], [0.0, -ps]],
            swap_xy: true,
            flip_y: true,
            name: "cd[+,-] yx yf",
        },
    ];

    eprintln!(
        "\nReverse match: source pixel -> sky -> nearest index star (search={:.1} arcmin)",
        search_radius_rad.to_degrees() * 60.0
    );
    for combo in &wcs_combos {
        let (crpx, crpy, iw, ih) = if combo.swap_xy {
            (h as f64 / 2.0, w as f64 / 2.0, h as f64, w as f64)
        } else {
            (w as f64 / 2.0, h as f64 / 2.0, w as f64, h as f64)
        };
        let wcs = TanWcs {
            crval: [ra_deg.to_radians(), dec_deg.to_radians()],
            crpix: [crpx, crpy],
            cd: combo.cd,
            image_size: [iw, ih],
        };

        let mut n_with_neighbor = 0;
        let mut total_sep = 0.0;
        for src in sources.iter().take(n_check) {
            let (px, py) = if combo.swap_xy {
                let y = if combo.flip_y {
                    (h as f64 - 1.0) - src.y()
                } else {
                    src.y()
                };
                (y, src.x())
            } else {
                let y = if combo.flip_y {
                    (h as f64 - 1.0) - src.y()
                } else {
                    src.y()
                };
                (src.x(), y)
            };
            let (src_ra, src_dec) = wcs.pixel_to_radec(px, py);
            let src_xyz = radec_to_xyz(src_ra, src_dec);
            let nearby = index.star_tree.range_search(&src_xyz, search_radius_sq);
            if !nearby.is_empty() {
                let best = nearby
                    .iter()
                    .min_by(|a, b| a.dist_sq.partial_cmp(&b.dist_sq).unwrap())
                    .unwrap();
                let star = &index.stars[best.index];
                let sep_rad = angular_distance(src_xyz, radec_to_xyz(star.ra, star.dec));
                total_sep += sep_rad.to_degrees() * 3600.0;
                n_with_neighbor += 1;
            }
        }
        let avg_sep = if n_with_neighbor > 0 {
            total_sep / n_with_neighbor as f64
        } else {
            0.0
        };
        eprintln!(
            "  {:20}: {:2}/{n_check} matched, avg sep {avg_sep:.1}\"",
            combo.name, n_with_neighbor
        );
    }

    // Print detailed results for cd[-,+] xy (standard, no swap/flip)
    eprintln!("\nDetailed reverse match (cd=[[-ps,0],[0,+ps]] xy):");
    let wcs_best = TanWcs {
        crval: [ra_deg.to_radians(), dec_deg.to_radians()],
        crpix: [w as f64 / 2.0, h as f64 / 2.0],
        cd: [[-scale_rad, 0.0], [0.0, scale_rad]],
        image_size: [w as f64, h as f64],
    };
    for (i, src) in sources.iter().take(n_check).enumerate() {
        let (px, py) = (src.x(), src.y());
        let (src_ra, src_dec) = wcs_best.pixel_to_radec(px, py);
        let src_xyz = radec_to_xyz(src_ra, src_dec);
        let nearby = index.star_tree.range_search(&src_xyz, search_radius_sq);
        if nearby.is_empty() {
            eprintln!(
                "  {:3}  ({:7.1},{:7.1})  RA={:9.4} Dec={:+9.4}  no match",
                i,
                src.x(),
                src.y(),
                src_ra.to_degrees(),
                src_dec.to_degrees()
            );
        } else {
            let best = nearby
                .iter()
                .min_by(|a, b| a.dist_sq.partial_cmp(&b.dist_sq).unwrap())
                .unwrap();
            let star = &index.stars[best.index];
            let sep_rad = angular_distance(src_xyz, radec_to_xyz(star.ra, star.dec));
            let sep_arcsec = sep_rad.to_degrees() * 3600.0;
            eprintln!(
                "  {:3}  ({:7.1},{:7.1})  RA={:9.4} Dec={:+9.4}  idx RA={:9.4} Dec={:+9.4}  sep={:.1}\"",
                i,
                src.x(),
                src.y(),
                src_ra.to_degrees(),
                src_dec.to_degrees(),
                star.ra.to_degrees(),
                star.dec.to_degrees(),
                sep_arcsec
            );
        }
    }
}

fn cmd_extract(
    image_path: &Path,
    output: Option<&Path>,
    threshold_sigma: f64,
    max_sources: usize,
    ra_deg: Option<f64>,
    dec_deg: Option<f64>,
    plate_scale_arcsec: Option<f64>,
) {
    use zodiacal::extraction::SourcesJson;

    let image = load_image(image_path);
    let (h, w) = image.dim();

    let config = ExtractionConfig {
        threshold_sigma,
        max_sources,
        ..ExtractionConfig::default()
    };
    let sources = zodiacal::extraction::extract_sources(&image, &config);
    eprintln!(
        "Extracted {} sources from {} ({}x{})",
        sources.len(),
        image_path.display(),
        w,
        h
    );

    let data = SourcesJson {
        image_width: w as f64,
        image_height: h as f64,
        ra_deg,
        dec_deg,
        plate_scale_arcsec,
        sources,
    };

    let write_result: std::io::Result<()> = match output {
        Some(path) => {
            let file = std::fs::File::create(path).unwrap_or_else(|e| {
                eprintln!("Failed to create {}: {e}", path.display());
                process::exit(1);
            });
            let writer = std::io::BufWriter::new(file);
            serde_json::to_writer(writer, &data).map_err(std::io::Error::other)
        }
        None => {
            let stdout = std::io::stdout();
            let writer = stdout.lock();
            serde_json::to_writer_pretty(writer, &data).map_err(std::io::Error::other)
        }
    };

    write_result.unwrap_or_else(|e| {
        eprintln!("Failed to write sources: {e}");
        process::exit(1);
    });

    if let Some(path) = output {
        eprintln!("Wrote sources to {}", path.display());
    }
}

fn main() {
    let cli = Cli::parse();

    match &cli.command {
        Commands::Solve {
            obs_epoch,
            flux_ratios,
            image,
            output,
            index,
            max_sources,
            threshold_sigma,
            scale_range,
            code_tolerance,
            timeout,
            min_matches,
            log_odds_accept,
        } => {
            let sr = scale_range.as_ref().map(|s| parse_scale_range(s));
            let dur = timeout.map(Duration::from_secs_f64);
            cmd_solve(
                *obs_epoch,
                flux_ratios.as_deref(),
                image,
                output.as_deref(),
                index,
                *max_sources,
                *threshold_sigma,
                sr,
                *code_tolerance,
                dur,
                *min_matches,
                *log_odds_accept,
            );
        }
        Commands::BatchSolve {
            dir,
            index,
            max_sources,
            threshold_sigma,
            scale_range,
            code_tolerance,
            timeout,
            pattern,
            min_matches,
            log_odds_accept,
            failures_dir,
        } => {
            let sr = scale_range.as_ref().map(|s| parse_scale_range(s));
            let dur = timeout.map(Duration::from_secs_f64);
            let extraction_config = ExtractionConfig {
                threshold_sigma: *threshold_sigma,
                max_sources: *max_sources,
                ..ExtractionConfig::default()
            };
            let solver_config = SolverConfig {
                scale_range: sr,
                code_tolerance: *code_tolerance,
                timeout: dur,
                verify: VerifyConfig {
                    min_matches: *min_matches,
                    log_odds_accept: *log_odds_accept,
                    ..VerifyConfig::default()
                },
                ..SolverConfig::default()
            };
            cmd_batch_solve(
                dir,
                index,
                &extraction_config,
                &solver_config,
                pattern,
                failures_dir.as_deref(),
            );
        }
        Commands::BuildIndex {
            catalog,
            output,
            scale_lower,
            scale_upper,
            max_stars_per_cell,
            max_quads,
            uniformize_depth,
            passes,
            max_reuse,
        } => {
            let config = CatalogBuilderConfig {
                scale_lower: (*scale_lower / 3600.0).to_radians(),
                scale_upper: (*scale_upper / 3600.0).to_radians(),
                max_stars_per_cell: *max_stars_per_cell,
                max_quads: *max_quads,
                uniformize_depth: *uniformize_depth,
                quad_depth: None,
                passes: *passes,
                max_reuse: *max_reuse,
            };
            cmd_build_index(catalog, output, &config);
        }
        Commands::BuildIndexSeries {
            catalog,
            output_prefix,
            scale_lower,
            scale_upper,
            scale_factor,
            max_stars_per_cell,
            passes,
            max_reuse,
            max_depth,
        } => {
            cmd_build_index_series(
                catalog,
                output_prefix,
                *scale_lower,
                *scale_upper,
                *scale_factor,
                *max_stars_per_cell,
                *passes,
                *max_reuse,
                *max_depth,
            );
        }
        Commands::Diagnose {
            image,
            index,
            ra,
            dec,
            scale,
            threshold_sigma,
            max_sources,
        } => {
            cmd_diagnose(
                image,
                index,
                *ra,
                *dec,
                *scale,
                *threshold_sigma,
                *max_sources,
            );
        }
        Commands::Extract {
            image,
            output,
            threshold_sigma,
            max_sources,
            ra,
            dec,
            plate_scale,
        } => {
            cmd_extract(
                image,
                output.as_deref(),
                *threshold_sigma,
                *max_sources,
                *ra,
                *dec,
                *plate_scale,
            );
        }
        Commands::Info { index } => {
            cmd_info(index);
        }
    }
}

#[cfg(test)]
mod batch_discovery_tests {
    use super::*;

    #[test]
    fn reports_invalid_pattern() {
        let error = discover_batch_files(Path::new("[")).unwrap_err();
        assert!(error.contains("invalid glob pattern"));
    }

    #[test]
    fn returns_sorted_matches() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["b.json", "a.json", "ignored.txt"] {
            std::fs::write(dir.path().join(name), "").unwrap();
        }
        assert_eq!(
            discover_batch_files(&dir.path().join("*.json")).unwrap(),
            vec![dir.path().join("a.json"), dir.path().join("b.json")]
        );
        assert!(
            discover_batch_files(&dir.path().join("*.fits"))
                .unwrap()
                .is_empty()
        );
    }

    #[cfg(unix)]
    #[test]
    fn reports_unreadable_directory_instead_of_partial_results() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("blocked");
        std::fs::create_dir(&blocked).unwrap();
        std::fs::write(dir.path().join("visible.json"), "").unwrap();
        std::fs::write(blocked.join("hidden.json"), "").unwrap();
        let original = std::fs::metadata(&blocked).unwrap().permissions();
        std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Privileged runners may bypass Unix permission checks.
        let unreadable = std::fs::read_dir(&blocked).is_err();
        let result = discover_batch_files(&dir.path().join("**/*.json"));
        std::fs::set_permissions(&blocked, original).unwrap();
        if unreadable {
            let error = result.unwrap_err();
            assert!(error.contains("cannot access"), "{error}");
            assert!(error.contains("blocked"), "{error}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn reports_non_utf8_path_without_panicking() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let path = PathBuf::from(OsString::from_vec(b"bad-\xff/*.json".to_vec()));
        let error = discover_batch_files(&path).unwrap_err();
        assert!(error.contains("not valid UTF-8"));
    }
}
