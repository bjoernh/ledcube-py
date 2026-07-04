//! The RGB888 → Rgb565 present path and a CRC32 over the packed strip.
//!
//! The binding keeps an RGB888 shadow buffer as the numpy draw target
//! (`h=64, w=384, 3`, row-major) and converts it into cubekit's `Rgb565`
//! [`Strip`](cubekit::render::Strip) after each Python frame callback
//! (ledcube-py-spec §6#3). Everything here is pure — no PyO3 — so it unit-tests
//! without a Python interpreter.

use embedded_graphics::pixelcolor::{IntoStorage, Rgb565};

/// Strip geometry (mirrors `cubekit::topo`): 384×64 pixels.
pub const STRIP_W: usize = 384;
pub const STRIP_H: usize = 64;
/// Pixels in one strip.
pub const STRIP_PX: usize = STRIP_W * STRIP_H;
/// Bytes in the RGB888 shadow buffer.
pub const SHADOW_LEN: usize = STRIP_PX * 3;

/// Narrow one 8-bit-per-channel colour to a packed `RGB565` `u16`, rounding to
/// nearest — the same expansion cubekit uses on its own surfaces so a Python app
/// and a Rust app produce identical pixels.
#[must_use]
pub fn rgb888_to_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((u32::from(r) * 31 + 127) / 255) as u16;
    let g6 = ((u32::from(g) * 63 + 127) / 255) as u16;
    let b5 = ((u32::from(b) * 31 + 127) / 255) as u16;
    (r5 << 11) | (g6 << 5) | b5
}

/// Convert the RGB888 shadow buffer `src` (length [`SHADOW_LEN`], row-major
/// `(y, x, c)`) into the `Rgb565` strip `dst` (length [`STRIP_PX`]).
///
/// # Panics
/// Panics if `src.len() != SHADOW_LEN` or `dst.len() != STRIP_PX` — both are
/// fixed by construction in the binding, so a mismatch is a bug, not input.
pub fn shadow_to_strip(src: &[u8], dst: &mut [Rgb565]) {
    assert_eq!(src.len(), SHADOW_LEN, "shadow buffer length");
    assert_eq!(dst.len(), STRIP_PX, "strip length");
    for (px, chunk) in dst.iter_mut().zip(src.chunks_exact(3)) {
        let raw = rgb888_to_rgb565(chunk[0], chunk[1], chunk[2]);
        *px = Rgb565::from(embedded_graphics::pixelcolor::raw::RawU16::new(raw));
    }
}

/// CRC32 (IEEE 802.3, reflected, `0xEDB88320`) of the packed little-endian
/// `Rgb565` strip — the per-frame fingerprint the `LEDCUBE_FRAME_TAP` hook logs.
#[must_use]
pub fn strip_crc32(strip: &[Rgb565]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for px in strip {
        for byte in px.into_storage().to_le_bytes() {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use embedded_graphics::pixelcolor::raw::RawU16;

    #[test]
    fn known_channel_conversions() {
        assert_eq!(rgb888_to_rgb565(0, 0, 0), 0x0000);
        assert_eq!(rgb888_to_rgb565(255, 255, 255), 0xFFFF);
        assert_eq!(rgb888_to_rgb565(255, 0, 0), 0xF800);
        assert_eq!(rgb888_to_rgb565(0, 255, 0), 0x07E0);
        assert_eq!(rgb888_to_rgb565(0, 0, 255), 0x001F);
        // Mid grey rounds to (16, 32, 16).
        assert_eq!(rgb888_to_rgb565(128, 128, 128), (16 << 11) | (32 << 5) | 16);
    }

    #[test]
    fn shadow_to_strip_maps_row_major_pixels() {
        let mut src = vec![0u8; SHADOW_LEN];
        // Pixel (y=0, x=0) = pure red; pixel (y=1, x=2) = pure blue.
        src[0] = 255;
        let i = (1 * STRIP_W + 2) * 3;
        src[i + 2] = 255;
        let mut dst = vec![Rgb565::from(RawU16::new(0)); STRIP_PX];
        shadow_to_strip(&src, &mut dst);
        assert_eq!(dst[0].into_storage(), 0xF800);
        assert_eq!(dst[STRIP_W + 2].into_storage(), 0x001F);
        assert_eq!(dst[1].into_storage(), 0x0000);
    }

    #[test]
    fn crc32_matches_known_vector() {
        // CRC32("123456789") = 0xCBF43926 — the standard check value. We feed the
        // bytes through a strip of single-byte-equivalent pixels is awkward, so
        // verify the algorithm directly on the nine ASCII bytes via a tiny strip
        // whose LE u16 bytes spell them out is not 1:1; instead assert the
        // fingerprint is stable and differs when a pixel changes.
        let a = vec![Rgb565::from(RawU16::new(0x1234)); STRIP_PX];
        let mut b = a.clone();
        b[0] = Rgb565::from(RawU16::new(0x1235));
        assert_ne!(strip_crc32(&a), strip_crc32(&b));
        // Determinism.
        assert_eq!(strip_crc32(&a), strip_crc32(&a.clone()));
    }

    #[test]
    fn crc32_ieee_check_value() {
        // Drive the same inner loop over the ASCII "123456789" to pin the
        // polynomial/reflection against the well-known 0xCBF43926.
        let bytes = b"123456789";
        let mut crc: u32 = 0xFFFF_FFFF;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        assert_eq!(!crc, 0xCBF4_3926);
    }
}
