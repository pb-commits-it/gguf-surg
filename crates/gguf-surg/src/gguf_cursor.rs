//! Zero-copy little-endian cursor for GGUF header slices.

use crate::gguf_types::{MAX_ARRAY_DEPTH, MAX_ARRAY_ELEMENTS};
use crate::gguf_values::{GgufArrayRef, GgufType, GgufValueRef};
use crate::SurgError;

pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) fn read_exact(
        &mut self,
        n: usize,
        context: &'static str,
    ) -> Result<&'a [u8], SurgError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SurgError::ArithmeticOverflow(context))?;
        if end > self.bytes.len() {
            return Err(SurgError::UnexpectedEof {
                context,
                needed: n,
                remaining: self.bytes.len().saturating_sub(self.pos),
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_u8(&mut self, ctx: &'static str) -> Result<u8, SurgError> {
        Ok(self.read_exact(1, ctx)?[0])
    }

    pub(crate) fn read_u16(&mut self, ctx: &'static str) -> Result<u16, SurgError> {
        let b = self.read_exact(2, ctx)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn read_u32(&mut self, ctx: &'static str) -> Result<u32, SurgError> {
        let b = self.read_exact(4, ctx)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_u64(&mut self, ctx: &'static str) -> Result<u64, SurgError> {
        let b = self.read_exact(8, ctx)?;
        let arr: [u8; 8] = b.try_into().expect("8-byte slice");
        Ok(u64::from_le_bytes(arr))
    }

    pub(crate) fn read_str(&mut self, ctx: &'static str) -> Result<&'a str, SurgError> {
        let len_u64 = self.read_u64(ctx)?;
        let len = usize::try_from(len_u64).map_err(|_| SurgError::UnexpectedEof {
            context: ctx,
            needed: usize::MAX,
            remaining: self.bytes.len().saturating_sub(self.pos),
        })?;
        let raw = self.read_exact(len, ctx)?;
        std::str::from_utf8(raw).map_err(|_| SurgError::InvalidUtf8 { context: ctx })
    }

    pub(crate) fn parse_value(
        &mut self,
        ty: GgufType,
        depth: usize,
        array_budget: &mut u64,
    ) -> Result<GgufValueRef<'a>, SurgError> {
        match ty {
            GgufType::Uint8 => Ok(GgufValueRef::U8(self.read_u8("kv u8")?)),
            GgufType::Int8 => Ok(GgufValueRef::I8(self.read_u8("kv i8")? as i8)),
            GgufType::Uint16 => Ok(GgufValueRef::U16(self.read_u16("kv u16")?)),
            GgufType::Int16 => Ok(GgufValueRef::I16(self.read_u16("kv i16")? as i16)),
            GgufType::Uint32 => Ok(GgufValueRef::U32(self.read_u32("kv u32")?)),
            GgufType::Int32 => Ok(GgufValueRef::I32(self.read_u32("kv i32")? as i32)),
            GgufType::Float32 => Ok(GgufValueRef::F32(f32::from_bits(self.read_u32("kv f32")?))),
            GgufType::Bool => match self.read_u8("kv bool")? {
                0 => Ok(GgufValueRef::Bool(false)),
                1 => Ok(GgufValueRef::Bool(true)),
                bad => Err(SurgError::InvalidBoolByte(bad)),
            },
            GgufType::String => Ok(GgufValueRef::Str(self.read_str("kv string")?)),
            GgufType::Uint64 => Ok(GgufValueRef::U64(self.read_u64("kv u64")?)),
            GgufType::Int64 => Ok(GgufValueRef::I64(self.read_u64("kv i64")? as i64)),
            GgufType::Float64 => Ok(GgufValueRef::F64(f64::from_bits(self.read_u64("kv f64")?))),
            GgufType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(SurgError::ArrayDepthExceeded(depth + 1));
                }
                let elem_type = GgufType::from_u32(self.read_u32("array elem_type")?)?;
                let len = self.read_u64("array len")?;
                if len > MAX_ARRAY_ELEMENTS {
                    return Err(SurgError::CountExceedsCap {
                        field: "array.len",
                        count: len,
                        cap: MAX_ARRAY_ELEMENTS,
                    });
                }
                *array_budget = array_budget
                    .checked_add(len)
                    .ok_or(SurgError::ArithmeticOverflow("array_budget"))?;
                if *array_budget > MAX_ARRAY_ELEMENTS {
                    return Err(SurgError::CountExceedsCap {
                        field: "total_array_elements",
                        count: *array_budget,
                        cap: MAX_ARRAY_ELEMENTS,
                    });
                }
                let payload_start = self.pos;
                if let Some(width) = elem_type.fixed_scalar_width() {
                    let bytes_u64 = len
                        .checked_mul(width as u64)
                        .ok_or(SurgError::ArithmeticOverflow("array byte_len"))?;
                    let bytes_len = usize::try_from(bytes_u64)
                        .map_err(|_| SurgError::ArithmeticOverflow("array usize"))?;
                    self.read_exact(bytes_len, "array scalar payload")?;
                } else {
                    match elem_type {
                        GgufType::Bool => {
                            let bytes_len = usize::try_from(len)
                                .map_err(|_| SurgError::ArithmeticOverflow("bool array usize"))?;
                            let raw = self.read_exact(bytes_len, "bool array")?;
                            if let Some(&bad) = raw.iter().find(|&&b| b > 1) {
                                return Err(SurgError::InvalidBoolByte(bad));
                            }
                        }
                        GgufType::String => {
                            for _ in 0..len {
                                let _ = self.read_str("array string")?;
                            }
                        }
                        GgufType::Array => {
                            for _ in 0..len {
                                let _ =
                                    self.parse_value(GgufType::Array, depth + 1, array_budget)?;
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                Ok(GgufValueRef::Array(GgufArrayRef {
                    elem_type,
                    len,
                    raw_bytes: &self.bytes[payload_start..self.pos],
                }))
            }
        }
    }
}
