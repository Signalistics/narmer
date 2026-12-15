//! NVMe spill and reload codec (`NMG1` FP32 / `NMG2` BF16) for Tier 1 [`SemanticField`] gist pools.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::field::Well;

const GIST_MAGIC_F32: &[u8; 4] = b"NMG1";
const GIST_MAGIC_BF16: &[u8; 4] = b"NMG2";
const GIST_VERSION_F32: u32 = 1;
const GIST_VERSION_BF16: u32 = 2;

/// Converts an `f32` to IEEE-style BF16 (`u16`) with round-to-nearest-even.
#[inline]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 {
        // Preserve NaN / Inf cleanly.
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

/// Per-head persisted gist state.
pub(crate) struct HeadGistSnapshot {
    pub wells: Vec<Well>,
    pub total_merges: u64,
    pub total_filtered_sinks: u64,
    pub total_monopoly_releases: u64,
}

fn write_u16(w: &mut impl Write, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f64(w: &mut impl Write, v: f64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32_slice(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    for &x in vals {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn write_bf16_slice(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    for &x in vals {
        w.write_all(&f32_to_bf16(x).to_le_bytes())?;
    }
    Ok(())
}

fn read_u16(r: &mut impl Read) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn read_bf16_vec(r: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(*chunk)));
    }
    Ok(out)
}

/// Writes all per-head gist wells to `path` (`0o600` on Unix) and returns bytes written.
pub(crate) fn save_gist_pools(
    path: &Path,
    head_dim: usize,
    heads: &[(&[Well], u64, u64, u64)],
    use_bf16: bool,
) -> io::Result<u64> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let file = opts.create(true).truncate(true).write(true).open(path)?;
    let mut w = BufWriter::new(file);

    if use_bf16 {
        w.write_all(GIST_MAGIC_BF16)?;
        write_u32(&mut w, GIST_VERSION_BF16)?;
    } else {
        w.write_all(GIST_MAGIC_F32)?;
        write_u32(&mut w, GIST_VERSION_F32)?;
    }
    write_u32(&mut w, head_dim as u32)?;
    write_u32(&mut w, heads.len() as u32)?;

    for &(wells, total_merges, total_filtered_sinks, total_monopoly_releases) in heads {
        write_u32(&mut w, wells.len() as u32)?;
        write_u64(&mut w, total_merges)?;
        write_u64(&mut w, total_filtered_sinks)?;
        write_u64(&mut w, total_monopoly_releases)?;
        for well in wells {
            debug_assert_eq!(well.k_pre.len(), head_dim);
            debug_assert_eq!(well.v.len(), head_dim);
            if use_bf16 {
                write_bf16_slice(&mut w, &well.k_pre)?;
                write_bf16_slice(&mut w, &well.v)?;
            } else {
                write_f32_slice(&mut w, &well.k_pre)?;
                write_f32_slice(&mut w, &well.v)?;
            }
            write_f32(&mut w, well.k_norm)?;
            write_f32(&mut w, well.mass)?;
            write_f64(&mut w, well.pos)?;
            write_f32(&mut w, well.read_ema)?;
            write_u32(&mut w, well.monopoly_steps)?;
            write_u16(&mut w, well.topic_id)?;
            write_u64(&mut w, well.birth_step)?;
        }
    }
    w.flush()?;
    let bytes = w
        .into_inner()
        .map_err(|e| e.into_error())?
        .metadata()?
        .len();
    Ok(bytes)
}

/// Loads all per-head gist wells from `path`, validating magic, version, `head_dim`, and `num_heads`.
pub(crate) fn load_gist_pools(
    path: &Path,
    expected_head_dim: usize,
    expected_num_heads: usize,
) -> io::Result<Vec<HeadGistSnapshot>> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    let use_bf16 = match &magic {
        m if m == GIST_MAGIC_F32 => false,
        m if m == GIST_MAGIC_BF16 => true,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid narmer gist spill magic",
            ));
        }
    };
    let version = read_u32(&mut r)?;
    let expected_version = if use_bf16 {
        GIST_VERSION_BF16
    } else {
        GIST_VERSION_F32
    };
    if version != expected_version {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported narmer gist spill version {version}"),
        ));
    }
    let head_dim = read_u32(&mut r)? as usize;
    let num_heads = read_u32(&mut r)? as usize;
    if head_dim != expected_head_dim || num_heads != expected_num_heads {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "gist spill shape mismatch: file=({num_heads}x{head_dim}), expected=({expected_num_heads}x{expected_head_dim})"
            ),
        ));
    }

    let mut snapshots = Vec::with_capacity(num_heads);
    for _ in 0..num_heads {
        let count = read_u32(&mut r)? as usize;
        let total_merges = read_u64(&mut r)?;
        let total_filtered_sinks = read_u64(&mut r)?;
        let total_monopoly_releases = read_u64(&mut r)?;
        let mut wells = Vec::with_capacity(count);
        for _ in 0..count {
            let (k_pre, v) = if use_bf16 {
                (read_bf16_vec(&mut r, head_dim)?, read_bf16_vec(&mut r, head_dim)?)
            } else {
                (read_f32_vec(&mut r, head_dim)?, read_f32_vec(&mut r, head_dim)?)
            };
            let k_norm = read_f32(&mut r)?;
            let mass = read_f32(&mut r)?;
            let pos = read_f64(&mut r)?;
            let read_ema = read_f32(&mut r)?;
            let monopoly_steps = read_u32(&mut r)?;
            let topic_id = read_u16(&mut r)?;
            let birth_step = read_u64(&mut r)?;
            wells.push(Well {
                k_pre,
                v,
                k_norm,
                mass,
                pos,
                read_ema,
                monopoly_steps,
                topic_id,
                birth_step,
            });
        }
        snapshots.push(HeadGistSnapshot {
            wells,
            total_merges,
            total_filtered_sinks,
            total_monopoly_releases,
        });
    }
    Ok(snapshots)
}
