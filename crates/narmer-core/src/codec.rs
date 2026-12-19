//! Shared zero-dependency little-endian binary codec primitives with strict bounds checking
//! and IEEE-style BF16 round-to-nearest-even conversion.

use std::io::{self, Read, Write};

/// Hard safety ceiling on a single decoded string (64 MiB) to prevent OOM on corrupt files.
pub(crate) const MAX_DECODE_STRING_BYTES: usize = 64 * 1024 * 1024;
/// Hard safety ceiling on a single decoded float vector (64M elements) to prevent OOM on corrupt files.
pub(crate) const MAX_DECODE_VEC_ELEMS: usize = 64 * 1024 * 1024;
/// Hard safety ceiling on decoded collection counts (4M items).
pub(crate) const MAX_DECODE_COUNT: usize = 4 * 1024 * 1024;

/// Narrowing conversion from `usize` to `u32` that fails cleanly instead of silently truncating.
#[inline]
pub(crate) fn checked_u32(val: usize, label: &str) -> io::Result<u32> {
    u32::try_from(val).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} count {val} exceeds u32::MAX"),
        )
    })
}

/// Converts an `f32` to IEEE-style BF16 (`u16`) with round-to-nearest-even.
#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 {
        let mant = bits & 0x007f_ffff;
        return ((bits >> 16) as u16) | u16::from(mant != 0 && (mant >> 16) == 0);
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Widens a BF16 (`u16`) back to `f32`.
#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub(crate) fn write_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

#[inline]
pub(crate) fn write_u16(w: &mut impl Write, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub(crate) fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub(crate) fn write_i32(w: &mut impl Write, v: i32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub(crate) fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub(crate) fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
pub(crate) fn write_f64(w: &mut impl Write, v: f64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub(crate) fn write_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    let len = u32::try_from(b.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "string exceeds u32 length"))?;
    write_u32(w, len)?;
    w.write_all(b)
}

pub(crate) fn write_opt_str(w: &mut impl Write, opt: Option<&str>) -> io::Result<()> {
    match opt {
        Some(s) => {
            write_u8(w, 1)?;
            write_str(w, s)
        }
        None => write_u8(w, 0),
    }
}

pub(crate) fn write_opt_u64(w: &mut impl Write, opt: Option<u64>) -> io::Result<()> {
    match opt {
        Some(v) => {
            write_u8(w, 1)?;
            write_u64(w, v)
        }
        None => write_u8(w, 0),
    }
}

pub(crate) fn write_f32_slice(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    for &x in vals {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

pub(crate) fn write_bf16_slice(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    for &x in vals {
        w.write_all(&f32_to_bf16(x).to_le_bytes())?;
    }
    Ok(())
}

#[inline]
pub(crate) fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
pub(crate) fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_i32(r: &mut impl Read) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

/// Reads a `u32` collection count and validates it against `max_count` before allocation.
#[inline]
pub(crate) fn read_bounded_count(
    r: &mut impl Read,
    max_count: usize,
    label: &str,
) -> io::Result<usize> {
    let count = read_u32(r)? as usize;
    if count > max_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decoded {label} count ({count}) exceeds safety limit ({max_count})"),
        ));
    }
    Ok(count)
}

pub(crate) fn read_str(r: &mut impl Read) -> io::Result<String> {
    let len = read_bounded_count(r, MAX_DECODE_STRING_BYTES, "string")?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub(crate) fn read_opt_str(r: &mut impl Read) -> io::Result<Option<String>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_str(r)?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid optional string tag",
        )),
    }
}

pub(crate) fn read_opt_u64(r: &mut impl Read) -> io::Result<Option<u64>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_u64(r)?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid optional u64 tag",
        )),
    }
}

pub(crate) fn read_f32_vec(r: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    if len > MAX_DECODE_VEC_ELEMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("f32 vector length ({len}) exceeds safety limit"),
        ));
    }
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "f32 vector byte length overflow"))?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

pub(crate) fn read_bf16_vec(r: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    if len > MAX_DECODE_VEC_ELEMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bf16 vector length ({len}) exceeds safety limit"),
        ));
    }
    let byte_len = len
        .checked_mul(2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bf16 vector byte length overflow"))?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
    }
    Ok(out)
}
