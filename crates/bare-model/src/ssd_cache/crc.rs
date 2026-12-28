//! Castagnoli CRC-32C (polynomial `0x1EDC_6F41`, bit-reversed `0x82F6_3B78`).
//!
//! Initial value and final XOR are both `0xFFFF_FFFF`. The public API works
//! with finalized CRC values: `crc32c_append(0, data) == crc32c(data)`, and
//! `Crc32cHasher` stores its finalized CRC in `state`, so `Default` (state
//! `0`) and `Crc32cHasher::new()` are identical.

/// Bit-reversed Castagnoli polynomial.
const POLY_REVERSED: u32 = 0x82F6_3B78;

const TABLE: [u32; 256] = build_table();

const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ POLY_REVERSED
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Table-driven CRC-32C. `crc` is a finalized CRC value; the result is a
/// finalized CRC value.
fn crc32c_scalar(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &byte in data {
        c = TABLE[((c ^ u32::from(byte)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
#[allow(clippy::chunks_exact_to_as_chunks)]
unsafe fn crc32c_aarch64(crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};

    let mut c = !crc;

    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(chunk);
        c = __crc32cd(c, u64::from_le_bytes(bytes));
    }

    let mut chunks = chunks.remainder().chunks_exact(4);
    for chunk in &mut chunks {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(chunk);
        c = __crc32cw(c, u32::from_le_bytes(bytes));
    }

    let mut chunks = chunks.remainder().chunks_exact(2);
    for chunk in &mut chunks {
        let mut bytes = [0u8; 2];
        bytes.copy_from_slice(chunk);
        c = __crc32ch(c, u16::from_le_bytes(bytes));
    }

    for &byte in chunks.remainder() {
        c = __crc32cb(c, byte);
    }

    !c
}

fn crc32c_dispatch(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: `is_aarch64_feature_detected!("crc")` guarantees the
            // CPU supports the CRC32 instructions used by
            // `crc32c_aarch64`, which is only callable with that feature
            // enabled. The input slice is only read through safe chunking.
            unsafe { crc32c_aarch64(crc, data) }
        } else {
            crc32c_scalar(crc, data)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        crc32c_scalar(crc, data)
    }
}

/// Compute the CRC-32C of `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_append(0, data)
}

/// Append `data` to a previously computed finalized CRC `crc`.
pub fn crc32c_append(crc: u32, data: &[u8]) -> u32 {
    crc32c_dispatch(crc, data)
}

/// Incremental CRC-32C hasher. `state` holds the finalized CRC so far.
#[derive(Debug, Clone, Copy, Default)]
pub struct Crc32cHasher {
    state: u32,
}

impl Crc32cHasher {
    /// Create a hasher with the initial (empty-input) CRC of `0`.
    pub fn new() -> Self {
        Self { state: 0 }
    }

    /// Feed `data` into the hasher.
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc32c_append(self.state, data);
    }

    /// Return the finalized CRC.
    pub fn finalize(self) -> u32 {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_buf(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(31).wrapping_add(7) ^ (i >> 3)) as u8)
            .collect()
    }

    #[test]
    fn empty_input() {
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    #[test]
    fn check_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn thirty_two_zero_bytes() {
        assert_eq!(crc32c(&[0u8; 32]), 0x8A91_36AA);
    }

    #[test]
    fn thirty_two_ff_bytes() {
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
    }

    #[test]
    fn bytes_0_to_31() {
        assert_eq!(crc32c(&(0u8..32).collect::<Vec<_>>()), 0x46DD_794E);
    }

    #[test]
    fn hasher_matches_one_shot_for_all_lengths_and_chunk_sizes() {
        let buf = deterministic_buf(257);
        for len in 0..=257 {
            let data = &buf[..len];
            let expected = crc32c(data);
            for chunk_size in [1usize, 3, 7, 8, 13, 64] {
                let mut hasher = Crc32cHasher::new();
                for chunk in data.chunks(chunk_size) {
                    hasher.update(chunk);
                }
                assert_eq!(
                    hasher.finalize(),
                    expected,
                    "new() len={len} chunk_size={chunk_size}"
                );

                let mut hasher = Crc32cHasher::default();
                for chunk in data.chunks(chunk_size) {
                    hasher.update(chunk);
                }
                assert_eq!(
                    hasher.finalize(),
                    expected,
                    "Default len={len} chunk_size={chunk_size}"
                );
            }
        }
        assert_eq!(
            Crc32cHasher::default().finalize(),
            Crc32cHasher::new().finalize()
        );
    }

    #[test]
    fn append_matches_one_shot() {
        let buf = deterministic_buf(128);
        for total in 0..=128 {
            for split in 0..=total {
                let (a, b) = buf[..total].split_at(split);
                assert_eq!(
                    crc32c_append(crc32c(a), b),
                    crc32c(&buf[..total]),
                    "total={total} split={split}"
                );
            }
        }
        // Empty / non-empty combinations.
        assert_eq!(crc32c_append(0, b"123456789"), crc32c(b"123456789"));
        assert_eq!(crc32c_append(crc32c(b""), b""), crc32c(b""));
        assert_eq!(crc32c_append(crc32c(b"abc"), b""), crc32c(b"abc"));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_matches_scalar_for_all_lengths_and_offsets() {
        if !std::arch::is_aarch64_feature_detected!("crc") {
            return;
        }
        let buf = deterministic_buf(513 + 16);
        for crc in [0u32, 0x1234_5678] {
            for len in 0..=513 {
                let data = &buf[..len];
                // SAFETY: guarded by `is_aarch64_feature_detected!("crc")`
                // above, so the CRC32 instructions are supported.
                assert_eq!(
                    unsafe { crc32c_aarch64(crc, data) },
                    crc32c_scalar(crc, data),
                    "crc={crc:#x} len={len}"
                );
            }
            for offset in 0..16 {
                for len in 0..=513 {
                    let data = &buf[offset..offset + len];
                    // SAFETY: guarded by `is_aarch64_feature_detected!("crc")`
                    // above, so the CRC32 instructions are supported.
                    assert_eq!(
                        unsafe { crc32c_aarch64(crc, data) },
                        crc32c_scalar(crc, data),
                        "crc={crc:#x} offset={offset} len={len}"
                    );
                }
            }
        }
    }
}
