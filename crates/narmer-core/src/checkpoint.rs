//! Full self-contained binary session checkpoint (`NMS1`) for pausing and resuming
//! `NarmerSession` (Tier 1 semantic field + Tier 2 orbital store + conversational state).

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::NarmerConfig;
use crate::field::{ExactKv, SemanticField, Well, WindowEntry};
use crate::field_spill::{HeadGistSnapshot, bf16_to_f32, f32_to_bf16};
use crate::orbital::{OrbitalStore, RecordMeta, RecordPayload, RecordRole};

const CKPT_MAGIC: &[u8; 4] = b"NMS1";
const CKPT_VERSION: u32 = 1;
const FLAG_GIST_BF16: u32 = 1 << 0;

fn write_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

fn write_u16(w: &mut impl Write, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_i32(w: &mut impl Write, v: i32) -> io::Result<()> {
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

fn write_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    let b = s.as_bytes();
    write_u32(w, b.len() as u32)?;
    w.write_all(b)
}

fn write_opt_str(w: &mut impl Write, opt: Option<&str>) -> io::Result<()> {
    match opt {
        Some(s) => {
            write_u8(w, 1)?;
            write_str(w, s)
        }
        None => write_u8(w, 0),
    }
}

fn write_opt_u64(w: &mut impl Write, opt: Option<u64>) -> io::Result<()> {
    match opt {
        Some(v) => {
            write_u8(w, 1)?;
            write_u64(w, v)
        }
        None => write_u8(w, 0),
    }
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

fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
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

fn read_i32(r: &mut impl Read) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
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

fn read_str(r: &mut impl Read) -> io::Result<String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_opt_str(r: &mut impl Read) -> io::Result<Option<String>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_str(r)?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid optional string tag in checkpoint",
        )),
    }
}

fn read_opt_u64(r: &mut impl Read) -> io::Result<Option<u64>> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_u64(r)?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid optional u64 tag in checkpoint",
        )),
    }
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

fn write_window_entry(w: &mut impl Write, e: &WindowEntry) -> io::Result<()> {
    write_f32_slice(w, &e.k_post)?;
    write_f32_slice(w, &e.v)?;
    write_f32(w, e.stored_pos)?;
    write_u64(w, e.true_pos)?;
    write_u32(w, e.token_id)?;
    write_u8(w, u8::from(e.is_sink))
}

fn read_window_entry(r: &mut impl Read, head_dim: usize) -> io::Result<WindowEntry> {
    let k_post = read_f32_vec(r, head_dim)?;
    let v = read_f32_vec(r, head_dim)?;
    let stored_pos = read_f32(r)?;
    let true_pos = read_u64(r)?;
    let token_id = read_u32(r)?;
    let is_sink = read_u8(r)? != 0;
    Ok(WindowEntry {
        k_post,
        v,
        stored_pos,
        true_pos,
        token_id,
        is_sink,
    })
}

/// Restored session-level scalar and conversational state.
pub(crate) struct RestoredSessionMeta {
    pub turn_id: u64,
    pub rehydrate_cache_hits: u64,
    pub recent_query_terms: VecDeque<Vec<String>>,
}

/// Writes a full self-contained `NMS1` checkpoint atomically via `<path>.tmp` + rename.
pub(crate) fn save_session_checkpoint(
    path: &Path,
    field: &mut SemanticField,
    orbital: &mut OrbitalStore,
    turn_id: u64,
    rehydrate_cache_hits: u64,
    recent_query_terms: &VecDeque<Vec<String>>,
) -> io::Result<u64> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let was_spilled = field.is_gist_spilled();
    let spill_path_restore = field.gist_spill_path().map(Path::to_path_buf);
    if was_spilled {
        field.ensure_gist_resident()?;
    }

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = std::path::PathBuf::from(tmp_os);

    let write_res = (|| -> io::Result<u64> {
        let mut opts = OpenOptions::new();
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
        let file = opts.create(true).truncate(true).write(true).open(&tmp_path)?;
        let mut w = BufWriter::new(file);

        let cfg = field.config();
        let use_bf16 = cfg.gist_spill_bf16;
        let flags = if use_bf16 { FLAG_GIST_BF16 } else { 0 };

        // Header
        w.write_all(CKPT_MAGIC)?;
        write_u32(&mut w, CKPT_VERSION)?;
        write_u32(&mut w, flags)?;
        write_u32(&mut w, cfg.num_global_layers as u32)?;
        write_u32(&mut w, cfg.num_kv_heads as u32)?;
        write_u32(&mut w, cfg.head_dim as u32)?;
        write_u32(&mut w, cfg.rotary_dim as u32)?;
        write_u32(&mut w, cfg.rope_layout as u32)?;

        // Session scalars & sink tokens
        write_u64(&mut w, field.true_len())?;
        write_u64(&mut w, turn_id)?;
        write_u64(&mut w, rehydrate_cache_hits)?;

        let mut sinks: Vec<u32> = field.sink_tokens().iter().copied().collect();
        sinks.sort_unstable();
        write_u32(&mut w, sinks.len() as u32)?;
        for s in sinks {
            write_u32(&mut w, s)?;
        }

        write_u32(&mut w, recent_query_terms.len() as u32)?;
        for turn_terms in recent_query_terms {
            write_u32(&mut w, turn_terms.len() as u32)?;
            for t in turn_terms {
                write_str(&mut w, t)?;
            }
        }

        // Tier 1 heads
        let heads = field.heads();
        write_u32(&mut w, heads.len() as u32)?;
        for head in heads {
            // Anchor
            let anchor = head.anchor();
            write_u32(&mut w, anchor.len() as u32)?;
            for a in anchor {
                write_f32_slice(&mut w, &a.k_pre)?;
                write_f32_slice(&mut w, &a.v)?;
                write_u64(&mut w, a.true_pos)?;
            }

            // Gist wells + counters
            let (wells, total_merges, total_filtered_sinks, total_monopoly_releases) =
                head.spill_tuple();
            write_u32(&mut w, wells.len() as u32)?;
            write_u64(&mut w, total_merges)?;
            write_u64(&mut w, total_filtered_sinks)?;
            write_u64(&mut w, total_monopoly_releases)?;
            for well in wells {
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

            // Bridge
            let bridge = head.bridge();
            write_u32(&mut w, bridge.len() as u32)?;
            for entry in bridge {
                write_window_entry(&mut w, entry)?;
            }

            // Window
            let window = head.window();
            write_u32(&mut w, window.len() as u32)?;
            for entry in window {
                write_window_entry(&mut w, entry)?;
            }

            // Codebook
            let (cb_count, cb_centroids, cb_last_active, cb_focus_ema) = head.codebook().snapshot();
            write_u32(&mut w, cb_count as u32)?;
            write_f32_slice(&mut w, cb_centroids)?;
            for &t in cb_last_active {
                write_u64(&mut w, t)?;
            }
            write_f32_slice(&mut w, cb_focus_ema)?;
        }

        // Tier 2 OrbitalStore (streamed per record so paged cold payloads do not spike RAM)
        write_u64(&mut w, orbital.evicted_records())?;
        let n_records = orbital.len();
        write_u32(&mut w, n_records as u32)?;
        for idx in 0..n_records {
            let meta = orbital.metas()[idx].clone();
            let emb: Option<Vec<f32>> = orbital.embedding(meta.id).map(<[f32]>::to_vec);
            let payload = orbital.read_payload_for_checkpoint(meta.id)?;

            write_u64(&mut w, meta.id)?;
            write_u64(&mut w, meta.true_pos)?;
            write_u64(&mut w, meta.turn_id)?;
            write_i32(&mut w, meta.timestamp_day)?;
            write_u8(&mut w, meta.role as u8)?;
            write_u32(&mut w, meta.entities.len() as u32)?;
            for e in &meta.entities {
                write_str(&mut w, e)?;
            }
            write_opt_str(&mut w, meta.subject_key.as_deref())?;
            write_opt_u64(&mut w, meta.supersedes)?;
            write_opt_u64(&mut w, meta.superseded_by)?;
            write_u64(&mut w, meta.last_used_turn)?;
            write_u8(&mut w, u8::from(meta.is_summary))?;
            write_u32(&mut w, meta.content_word_count)?;

            match payload {
                Some(p) => {
                    write_u8(&mut w, 1)?;
                    write_str(&mut w, &p.statement)?;
                    write_str(&mut w, &p.turn_text)?;
                    write_str(&mut w, &p.prev_span)?;
                    write_u32(&mut w, p.key_sig.len() as u32)?;
                    write_f32_slice(&mut w, &p.key_sig)?;
                }
                None => write_u8(&mut w, 0)?,
            }

            match emb {
                Some(e) => {
                    write_u32(&mut w, e.len() as u32)?;
                    write_f32_slice(&mut w, &e)?;
                }
                None => write_u32(&mut w, 0)?,
            }
        }

        w.flush()?;
        let inner = w.into_inner().map_err(|e| e.into_error())?;
        let bytes = inner.metadata()?.len();
        drop(inner);
        std::fs::rename(&tmp_path, path)?;
        Ok(bytes)
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    if was_spilled
        && let Some(sp) = spill_path_restore
    {
        let _ = field.spill_gist_to_nvme(&sp);
    }
    write_res
}

/// Loads a full `NMS1` checkpoint into freshly constructed `field` and `orbital` instances.
pub(crate) fn load_session_checkpoint(
    path: &Path,
    cfg: &NarmerConfig,
    field: &mut SemanticField,
    orbital: &mut OrbitalStore,
) -> io::Result<RestoredSessionMeta> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid narmer session checkpoint magic",
        ));
    }
    let version = read_u32(&mut r)?;
    if version != CKPT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported narmer session checkpoint version {version}"),
        ));
    }
    let flags = read_u32(&mut r)?;
    let use_bf16 = (flags & FLAG_GIST_BF16) != 0;

    let num_layers = read_u32(&mut r)? as usize;
    let num_kv_heads = read_u32(&mut r)? as usize;
    let head_dim = read_u32(&mut r)? as usize;
    let rotary_dim = read_u32(&mut r)? as usize;
    let rope_layout = read_u32(&mut r)?;

    if num_layers != cfg.num_global_layers
        || num_kv_heads != cfg.num_kv_heads
        || head_dim != cfg.head_dim
        || rotary_dim != cfg.rotary_dim
        || rope_layout != cfg.rope_layout as u32
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "checkpoint shape mismatch: file=({num_layers}L,{num_kv_heads}H,{head_dim}D,{rotary_dim}R,layout={rope_layout}) vs cfg=({}L,{}H,{}D,{}R,layout={})",
                cfg.num_global_layers,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                cfg.rope_layout as u32
            ),
        ));
    }

    let true_len = read_u64(&mut r)?;
    let turn_id = read_u64(&mut r)?;
    let rehydrate_cache_hits = read_u64(&mut r)?;

    let sink_count = read_u32(&mut r)? as usize;
    let mut sinks = Vec::with_capacity(sink_count);
    for _ in 0..sink_count {
        sinks.push(read_u32(&mut r)?);
    }
    field.register_sink_tokens(&sinks);
    field.set_true_len(true_len);

    let ctx_turns = read_u32(&mut r)? as usize;
    let mut recent_query_terms = VecDeque::with_capacity(ctx_turns);
    for _ in 0..ctx_turns {
        let n_terms = read_u32(&mut r)? as usize;
        let mut terms = Vec::with_capacity(n_terms);
        for _ in 0..n_terms {
            terms.push(read_str(&mut r)?);
        }
        recent_query_terms.push_back(terms);
    }

    let n_heads = read_u32(&mut r)? as usize;
    if n_heads != field.heads().len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "checkpoint head count mismatch: file={n_heads}, expected={}",
                field.heads().len()
            ),
        ));
    }

    let rope = field.rope().clone();
    for h in 0..n_heads {
        let anchor_len = read_u32(&mut r)? as usize;
        let mut anchor = Vec::with_capacity(anchor_len);
        for _ in 0..anchor_len {
            let k_pre = read_f32_vec(&mut r, head_dim)?;
            let v = read_f32_vec(&mut r, head_dim)?;
            let tp = read_u64(&mut r)?;
            anchor.push(ExactKv {
                k_pre,
                v,
                true_pos: tp,
            });
        }

        let well_count = read_u32(&mut r)? as usize;
        let total_merges = read_u64(&mut r)?;
        let total_filtered_sinks = read_u64(&mut r)?;
        let total_monopoly_releases = read_u64(&mut r)?;
        let mut wells = Vec::with_capacity(well_count);
        for _ in 0..well_count {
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
        let gist_snap = HeadGistSnapshot {
            wells,
            total_merges,
            total_filtered_sinks,
            total_monopoly_releases,
        };

        let bridge_len = read_u32(&mut r)? as usize;
        let mut bridge = VecDeque::with_capacity(bridge_len);
        for _ in 0..bridge_len {
            bridge.push_back(read_window_entry(&mut r, head_dim)?);
        }

        let window_len = read_u32(&mut r)? as usize;
        let mut window = VecDeque::with_capacity(window_len);
        for _ in 0..window_len {
            window.push_back(read_window_entry(&mut r, head_dim)?);
        }

        let cb_count = read_u32(&mut r)? as usize;
        let cb_centroids = read_f32_vec(&mut r, cb_count * head_dim)?;
        let mut cb_last_active = Vec::with_capacity(cb_count);
        for _ in 0..cb_count {
            cb_last_active.push(read_u64(&mut r)?);
        }
        let cb_focus_ema = read_f32_vec(&mut r, cb_count)?;

        field.heads_mut()[h].restore_checkpoint_state(
            anchor,
            gist_snap,
            bridge,
            window,
            cb_count,
            cb_centroids,
            cb_last_active,
            cb_focus_ema,
            &rope,
        );
    }

    let evicted = read_u64(&mut r)?;
    let n_records = read_u32(&mut r)? as usize;
    for _ in 0..n_records {
        let id = read_u64(&mut r)?;
        let rec_true_pos = read_u64(&mut r)?;
        let rec_turn_id = read_u64(&mut r)?;
        let timestamp_day = read_i32(&mut r)?;
        let role_raw = read_u8(&mut r)?;
        let role = RecordRole::from_u8(role_raw).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid record role {role_raw} in checkpoint"),
            )
        })?;
        let ent_count = read_u32(&mut r)? as usize;
        let mut entities = Vec::with_capacity(ent_count);
        for _ in 0..ent_count {
            entities.push(read_str(&mut r)?);
        }
        let subject_key = read_opt_str(&mut r)?;
        let supersedes = read_opt_u64(&mut r)?;
        let superseded_by = read_opt_u64(&mut r)?;
        let last_used_turn = read_u64(&mut r)?;
        let is_summary = read_u8(&mut r)? != 0;
        let content_word_count = read_u32(&mut r)?;

        let payload = match read_u8(&mut r)? {
            0 => None,
            1 => {
                let statement = read_str(&mut r)?;
                let turn_text = read_str(&mut r)?;
                let prev_span = read_str(&mut r)?;
                let sig_len = read_u32(&mut r)? as usize;
                let key_sig = read_f32_vec(&mut r, sig_len)?;
                Some(RecordPayload {
                    statement,
                    turn_text,
                    prev_span,
                    key_sig,
                })
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid payload tag in checkpoint",
                ));
            }
        };

        let emb_len = read_u32(&mut r)? as usize;
        let emb = if emb_len > 0 {
            Some(read_f32_vec(&mut r, emb_len)?)
        } else {
            None
        };

        let meta = RecordMeta {
            id,
            true_pos: rec_true_pos,
            turn_id: rec_turn_id,
            timestamp_day,
            role,
            entities,
            subject_key,
            supersedes,
            superseded_by,
            last_used_turn,
            is_summary,
            content_word_count,
            disk_loc: None,
        };
        orbital.restore_checkpoint_record(meta, payload, emb.as_deref())?;
    }
    orbital.set_evicted_records(evicted);

    Ok(RestoredSessionMeta {
        turn_id,
        rehydrate_cache_hits,
        recent_query_terms,
    })
}
