//! NVMe spill and reload codec (`NMG1`) for Tier 1 [`SemanticField`] gist pools.

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::field::Well;

const GIST_MAGIC: &[u8; 4] = b"NMG1";
const GIST_VERSION: u32 = 1;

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

/// Writes all per-head gist wells to `path` (`0o600` on Unix) and returns bytes written.
pub(crate) fn save_gist_pools(
    path: &Path,
    head_dim: usize,
    heads: &[(&[Well], u64, u64, u64)],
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

    w.write_all(GIST_MAGIC)?;
    write_u32(&mut w, GIST_VERSION)?;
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
            write_f32_slice(&mut w, &well.k_pre)?;
            write_f32_slice(&mut w, &well.v)?;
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
    if &magic != GIST_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid narmer gist spill magic",
        ));
    }
    let version = read_u32(&mut r)?;
    if version != GIST_VERSION {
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
            let k_pre = read_f32_vec(&mut r, head_dim)?;
            let v = read_f32_vec(&mut r, head_dim)?;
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
