//! Pure-Rust IEEE-754 half decoders and canonical `ggml-common.h` quantization block decoders.

use crate::gguf_types::GgmlType;
use crate::SurgError;

/// Block-level scale anomaly flags reported while decoding a quantized block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockScaleHealth {
    pub zero_scale: bool,
    pub non_finite_scale: bool,
}

#[inline]
fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

/// Decodes IEEE-754 binary16 (`f16`) bits into exact `f32` without external crates.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    match (exp, frac) {
        (0, 0) => f32::from_bits(s << 31),
        (0, _) => {
            let mag = (frac as f32) * f32::from_bits(0x3380_0000); // 2^-24
            if s != 0 {
                -mag
            } else {
                mag
            }
        }
        (31, 0) => f32::from_bits((s << 31) | 0x7F80_0000),
        (31, _) => f32::from_bits((s << 31) | 0x7FC0_0000 | (frac << 13)),
        _ => f32::from_bits((s << 31) | ((exp + 112) << 23) | (frac << 13)),
    }
}

/// Decodes brain floating-point (`bf16`) bits into exact `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Returns `true` for the 7 dtypes supported by streaming dequantization (`F32`, `F16`, `BF16`,
/// `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`).
pub fn is_supported_dequant_type(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q8_0
            | GgmlType::Q4_K
            | GgmlType::Q6_K
    )
}

/// Maps Safetensors float dtype names (`F32`, `F16`, `BF16`) to their corresponding `GgmlType`.
pub fn safetensor_dtype_to_ggml(dtype: &str) -> Option<GgmlType> {
    match dtype {
        "F32" => Some(GgmlType::F32),
        "F16" => Some(GgmlType::F16),
        "BF16" => Some(GgmlType::BF16),
        _ => None,
    }
}

/// Decodes one `Q4_0` block (18 bytes -> 32 `f32` elements).
pub fn dequant_q4_0_block(block: &[u8; 18], out: &mut [f32; 32]) -> BlockScaleHealth {
    let d = f16_bits_to_f32(le_u16(&block[0..2]));
    let qs = &block[2..18];
    for j in 0..16 {
        let q0 = ((qs[j] & 0x0F) as i32) - 8;
        let q1 = ((qs[j] >> 4) as i32) - 8;
        out[j] = (q0 as f32) * d;
        out[j + 16] = (q1 as f32) * d;
    }
    BlockScaleHealth {
        zero_scale: d.is_finite() && d == 0.0,
        non_finite_scale: !d.is_finite(),
    }
}

/// Decodes one `Q8_0` block (34 bytes -> 32 `f32` elements).
pub fn dequant_q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) -> BlockScaleHealth {
    let d = f16_bits_to_f32(le_u16(&block[0..2]));
    let qs = &block[2..34];
    for j in 0..32 {
        out[j] = (qs[j] as i8 as f32) * d;
    }
    BlockScaleHealth {
        zero_scale: d.is_finite() && d == 0.0,
        non_finite_scale: !d.is_finite(),
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Decodes one `Q4_K` super-block (144 bytes -> 256 `f32` elements) per `ggml-common.h`.
pub fn dequant_q4_k_block(block: &[u8; 144], out: &mut [f32; 256]) -> BlockScaleHealth {
    let d = f16_bits_to_f32(le_u16(&block[0..2]));
    let dmin = f16_bits_to_f32(le_u16(&block[2..4]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    for chunk in 0..4 {
        let is = 2 * chunk;
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let (sc0, m0) = get_scale_min_k4(is, scales);
        let d1 = d * (sc0 as f32);
        let m1 = dmin * (m0 as f32);
        let (sc1, m1_q) = get_scale_min_k4(is + 1, scales);
        let d2 = d * (sc1 as f32);
        let m2 = dmin * (m1_q as f32);
        let base = chunk * 64;
        for l in 0..32 {
            out[base + l] = d1 * ((q_chunk[l] & 0x0F) as f32) - m1;
            out[base + 32 + l] = d2 * ((q_chunk[l] >> 4) as f32) - m2;
        }
    }
    BlockScaleHealth {
        zero_scale: d.is_finite() && d == 0.0,
        non_finite_scale: !d.is_finite() || !dmin.is_finite(),
    }
}

/// Decodes one `Q6_K` super-block (210 bytes -> 256 `f32` elements) per `ggml-common.h`.
pub fn dequant_q6_k_block(block: &[u8; 210], out: &mut [f32; 256]) -> BlockScaleHealth {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_bits_to_f32(le_u16(&block[208..210]));
    for half in 0..2 {
        let y_base = half * 128;
        let ql_h = &ql[half * 64..half * 64 + 64];
        let qh_h = &qh[half * 32..half * 32 + 32];
        let sc_h = &scales[half * 8..half * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
            let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
            out[y_base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
            out[y_base + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
            out[y_base + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
            out[y_base + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
    BlockScaleHealth {
        zero_scale: d.is_finite() && d == 0.0,
        non_finite_scale: !d.is_finite(),
    }
}

/// Decodes a single block (or scalar element) of `ty` from `block` into `out`.
pub fn dequant_block(
    ty: GgmlType,
    block: &[u8],
    out: &mut [f32],
) -> Result<BlockScaleHealth, SurgError> {
    let (bs, ts) = ty.block_geometry();
    if block.len() != ts as usize || out.len() < bs as usize {
        return Err(SurgError::InvalidArgument(format!(
            "dequant_block size mismatch for {}: got block={} out={}, need block={ts} out>={bs}",
            ty.name(),
            block.len(),
            out.len()
        )));
    }
    match ty {
        GgmlType::F32 => {
            out[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            Ok(BlockScaleHealth::default())
        }
        GgmlType::F16 => {
            out[0] = f16_bits_to_f32(le_u16(block));
            Ok(BlockScaleHealth::default())
        }
        GgmlType::BF16 => {
            out[0] = bf16_bits_to_f32(le_u16(block));
            Ok(BlockScaleHealth::default())
        }
        GgmlType::Q4_0 => {
            let b: &[u8; 18] = block.try_into().expect("18-byte Q4_0 block");
            let o: &mut [f32; 32] = (&mut out[..32]).try_into().expect("32-elem out");
            Ok(dequant_q4_0_block(b, o))
        }
        GgmlType::Q8_0 => {
            let b: &[u8; 34] = block.try_into().expect("34-byte Q8_0 block");
            let o: &mut [f32; 32] = (&mut out[..32]).try_into().expect("32-elem out");
            Ok(dequant_q8_0_block(b, o))
        }
        GgmlType::Q4_K => {
            let b: &[u8; 144] = block.try_into().expect("144-byte Q4_K block");
            let o: &mut [f32; 256] = (&mut out[..256]).try_into().expect("256-elem out");
            Ok(dequant_q4_k_block(b, o))
        }
        GgmlType::Q6_K => {
            let b: &[u8; 210] = block.try_into().expect("210-byte Q6_K block");
            let o: &mut [f32; 256] = (&mut out[..256]).try_into().expect("256-elem out");
            Ok(dequant_q6_k_block(b, o))
        }
        other => Err(SurgError::InvalidArgument(format!(
            "unsupported dequant dtype {}",
            other.name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_literal_edge_bits_and_q4_k_discriminating_vector() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert!((f16_bits_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!((f16_bits_to_f32(0x03FF) - 6.097_555e-5).abs() < 1e-9);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65_504.0);
        assert!(f16_bits_to_f32(0x7C00).is_infinite());
        assert!(f16_bits_to_f32(0xFC00).is_infinite());
        assert!(f16_bits_to_f32(0x7E00).is_nan());

        // Q4_K literal vector: d=1.0, dmin=0.5, sc=2, m=3 -> q in {0,1,5,15} => [-1.5, 0.5, 8.5, 28.5]
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&[0x00, 0x3C]);
        blk[2..4].copy_from_slice(&[0x00, 0x38]);
        blk[4] = 2;
        blk[8] = 3;
        blk[16] = 0x10; // low=0, high=1 (sc1=0 -> high produces 0.0)
        blk[17] = 0x01; // low=1
        blk[18] = 0x05; // low=5
        blk[19] = 0x0F; // low=15
        let mut out = [0.0f32; 256];
        dequant_q4_k_block(&blk, &mut out);
        assert_eq!([out[0], out[1], out[2], out[3]], [-1.5, 0.5, 8.5, 28.5]);
    }
}
