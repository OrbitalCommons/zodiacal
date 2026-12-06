//! Copy a FITS file and replace only the solved HDU's WCS header.
use fitsio_pure::{edit::update_card_growing, header::parse_card, stream::FitsReader};
use std::{
    fs::OpenOptions,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};
use zodiacal::geom::tan::TanWcs;

fn primary_wcs_keyword(key: &str) -> bool {
    if matches!(
        key,
        "WCSAXES"
            | "WCSNAME"
            | "RADESYS"
            | "RADECSYS"
            | "EQUINOX"
            | "EPOCH"
            | "LONPOLE"
            | "LATPOLE"
            | "A_ORDER"
            | "B_ORDER"
            | "AP_ORDER"
            | "BP_ORDER"
            | "A_DMAX"
            | "B_DMAX"
    ) {
        return true;
    }
    for prefix in [
        "CTYPE", "CUNIT", "CRPIX", "CRVAL", "CDELT", "CROTA", "CD", "PC", "PV", "PS", "A_", "B_",
        "AP_", "BP_", "CPDIS", "CQDIS", "D2IMDIS", "CPERR", "CQERR", "D2IMERR", "DP", "DQ", "D2IM",
    ] {
        if let Some(rest) = key.strip_prefix(prefix)
            && !rest.is_empty()
            && rest
                .bytes()
                .all(|c| c.is_ascii_digit() || c == b'_' || c == b'.')
        {
            return true;
        }
    }
    false
}

/// `wcs` is in Zodiacal's top-row-first solve coordinates. Preserve the input
/// FITS storage order by reversing that row transform in CRPIX and CD only.
pub fn write(input: &Path, output: &Path, hdu_index: usize, wcs: &TanWcs) -> io::Result<()> {
    let mut stored = wcs.clone();
    stored.crpix[1] = stored.image_size[1] - 1.0 - stored.crpix[1];
    stored.cd[0][1] = -stored.cd[0][1];
    stored.cd[1][1] = -stored.cd[1][1];
    let cards = stored
        .to_wcs_keys()
        .map_err(io::Error::other)?
        .to_cards()
        .map_err(io::Error::other)?;
    let mut reader = FitsReader::open(input).map_err(io::Error::other)?;
    let mut header_bounds = None;
    for i in 0..=hdu_index {
        let hdu = reader
            .next_hdu()
            .map_err(io::Error::other)?
            .ok_or_else(|| io::Error::other("missing solved HDU"))?;
        if i == hdu_index {
            use fitsio_pure::hdu::HduInfo;
            let naxes = match &hdu.info {
                HduInfo::Primary { naxes, .. }
                | HduInfo::Image { naxes, .. }
                | HduInfo::CompressedImage { znaxes: naxes, .. } => naxes,
                _ => return Err(io::Error::other("solved HDU is not an image")),
            };
            if naxes.len() != 2
                || naxes[0] as f64 != wcs.image_size[0]
                || naxes[1] as f64 != wcs.image_size[1]
            {
                return Err(io::Error::other(
                    "solution dimensions differ from the image HDU",
                ));
            }
            header_bounds = Some((hdu.header_start, hdu.data_start));
        }
    }
    let (start, end) = header_bounds.unwrap();
    let mut source = reader.into_inner();
    source.seek(SeekFrom::Start(start as u64))?;
    let mut header = vec![0u8; end - start];
    source.read_exact(&mut header)?;
    source.seek(SeekFrom::Start(0))?;
    // create_new also refuses an input/output alias or an existing destination.
    let mut destination = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(output)?;
    let result = (|| {
        io::copy(&mut source, &mut destination)?;
        let mut removing_continuation = false;
        for (slot, raw) in header.as_chunks::<80>().0.iter().enumerate() {
            let card = parse_card(raw).map_err(io::Error::other)?;
            let key = card.keyword_str().to_ascii_uppercase();
            if key == "END" {
                break;
            }
            let remove = primary_wcs_keyword(&key)
                || key == "CHECKSUM"
                || (removing_continuation && key == "CONTINUE");
            removing_continuation = remove;
            if remove {
                destination.seek(SeekFrom::Start((start + slot * 80) as u64))?;
                destination.write_all(&[b' '; 80])?;
            }
        }
        // Growing headers may shift later bytes; the library copies them intact.
        for card in &cards {
            update_card_growing(&mut destination, hdu_index, card).map_err(io::Error::other)?;
        }
        destination.sync_all()
    })();
    if result.is_err() {
        drop(destination);
        let _ = std::fs::remove_file(output);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use fitsio_pure::{
        hdu::parse_fits,
        header::{Card, serialize_header},
        value::Value,
        wcs::WcsKeys,
    };

    fn wcs() -> TanWcs {
        TanWcs {
            crval: [1.0, 0.5],
            crpix: [3.5, 2.0],
            cd: [[1e-5, 2e-6], [3e-6, -1e-5]],
            image_size: [8.0, 6.0],
        }
    }
    #[test]
    fn header_edit_preserves_data_scaling_and_other_hdus() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("input.fits");
        let output = tmp.path().join("solved.fits");
        let fixture = include_bytes!("../tests/fixtures/wcs/wcs_tan_sip.fits");
        let old = parse_fits(fixture).unwrap();
        let old_hdu = &old.hdus[0];
        let mut cards: Vec<_> = old_hdu
            .cards
            .iter()
            .filter(|c| !c.is_end())
            .cloned()
            .collect();
        // Long-string CONTINUE cards must not shift the removal offsets.
        cards.insert(
            6,
            Card::new("OBJECT", Value::String("unchanged target ".repeat(20))).unwrap(),
        );
        cards.push(Card::new("WCSNAME", Value::String("obsolete WCS ".repeat(20))).unwrap());
        cards.push(Card::new("WCSNAMEA", Value::String("alternate solution".into())).unwrap());
        cards.push(Card::new("CD1_1A", Value::Float(1e-5)).unwrap());
        for (key, value) in [
            ("PC1_1", Value::Float(1.0)),
            ("CDELT1", Value::Float(2.0)),
            ("CROTA2", Value::Float(17.0)),
            ("PV2_1", Value::Float(0.0)),
            ("BZERO", Value::Float(32768.0)),
            ("BSCALE", Value::Float(2.0)),
            ("CHECKSUM", Value::String("0000000000000000".into())),
            ("RADESYS", Value::String("FK4".into())),
        ] {
            cards.push(Card::new(key, value).unwrap());
        }
        let mut bytes = serialize_header(&cards).unwrap();
        bytes.extend_from_slice(&fixture[old_hdu.data_start..]);
        // A following image HDU must remain byte-identical even if the header grows.
        let extension = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/wcs/rice_i16_2d_tiles.fits"
        ))
        .unwrap();
        let ext = parse_fits(&extension).unwrap();
        bytes.extend_from_slice(&extension[ext.hdus[1].header_start..]);
        std::fs::write(&input, &bytes).unwrap();
        let mut solved = wcs();
        solved.image_size = [47.0, 31.0];
        write(&input, &output, 0, &solved).unwrap();
        assert_eq!(std::fs::read(&input).unwrap(), bytes);
        let out = std::fs::read(&output).unwrap();
        let before = parse_fits(&bytes).unwrap();
        let after = parse_fits(&out).unwrap();
        let a = &before.hdus[0];
        let b = &after.hdus[0];
        assert_eq!(
            &bytes[a.data_start..a.data_start + a.data_len],
            &out[b.data_start..b.data_start + b.data_len]
        );
        assert_eq!(
            &bytes[before.hdus[1].header_start..],
            &out[after.hdus[1].header_start..]
        );
        for key in [
            "BITPIX", "BZERO", "BSCALE", "NAXIS", "NAXIS1", "NAXIS2", "OBJECT", "WCSNAMEA",
            "CD1_1A",
        ] {
            assert_eq!(
                a.cards.iter().find(|c| c.keyword_str() == key),
                b.cards.iter().find(|c| c.keyword_str() == key)
            );
        }
        for key in [
            "PC1_1", "CDELT1", "CROTA2", "PV2_1", "A_ORDER", "AP_ORDER", "CHECKSUM", "WCSNAME",
        ] {
            assert!(
                !b.cards.iter().any(|c| c.keyword_str() == key),
                "stale {key}"
            );
        }
        let k = WcsKeys::from_cards(&b.cards, None).unwrap().unwrap();
        assert!(k.ignored.is_empty());
        assert!(k.sip.is_none());
        let stored = TanWcs::try_from(&k).unwrap();
        for (x, y) in [(0.0, 0.0), (12.2, 17.4), (46.0, 30.0)] {
            let expected = solved.pixel_to_radec(x, y);
            let actual = stored.pixel_to_radec(x, 30.0 - y);
            assert!((actual.0 - expected.0).abs() < 1e-12);
            assert!((actual.1 - expected.1).abs() < 1e-12);
        }
        assert!(write(&input, &output, 0, &solved).is_err());
        assert_eq!(std::fs::read(&output).unwrap(), out);
    }
    #[test]
    fn compressed_payload_and_primary_header_survive() {
        let tmp = tempfile::tempdir().unwrap();
        let input = tmp.path().join("compressed.fits");
        let output = tmp.path().join("solved.fits");
        let bytes = include_bytes!("../tests/fixtures/wcs/rice_i16_2d_tiles.fits");
        std::fs::write(&input, bytes).unwrap();
        assert!(write(&input, &output, 1, &wcs()).is_err());
        assert!(!output.exists());
        let mut solved = wcs();
        solved.image_size = [37.0, 23.0];
        write(&input, &output, 1, &solved).unwrap();
        let out = std::fs::read(output).unwrap();
        let old = parse_fits(bytes).unwrap();
        let new = parse_fits(&out).unwrap();
        assert_eq!(
            &bytes[..old.hdus[1].header_start],
            &out[..new.hdus[1].header_start]
        );
        let (a, b) = (&old.hdus[1], &new.hdus[1]);
        let parsed = TanWcs::from_header(&b.cards).unwrap();
        assert_eq!(parsed.image_size, [37.0, 23.0]);
        let keys = WcsKeys::from_hdu(b, None).unwrap().unwrap();
        assert_eq!(
            TanWcs::try_from(&keys).unwrap().image_size,
            parsed.image_size
        );
        assert_eq!(&bytes[a.data_start..], &out[b.data_start..]);
        for card in &a.cards {
            if !card.is_end()
                && !card.is_blank()
                && !primary_wcs_keyword(card.keyword_str())
                && card.keyword_str() != "CHECKSUM"
            {
                assert!(b.cards.contains(card), "lost {}", card.keyword_str());
            }
        }
    }
}
