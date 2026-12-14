//! Disk-paged orbital memory store with bounded RAM budget, inverted index,
//! entity graph, and supersede/update chain linking (§3.3).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Cold-pageable payload of one orbital record.
#[derive(Clone, Debug)]
pub struct RecordPayload {
    pub statement: String,
    pub turn_text: String,
    pub prev_span: String,
    /// Optional compact pre-RoPE key summary vector for model-native reranking.
    pub key_sig: Vec<f32>,
}

impl RecordPayload {
    pub fn approx_bytes(&self) -> usize {
        self.statement.len()
            + self.turn_text.len()
            + self.prev_span.len()
            + self.key_sig.len() * std::mem::size_of::<f32>()
    }

    fn encode(&self) -> Vec<u8> {
        let cap = 16 + self.approx_bytes();
        let mut buf = Vec::with_capacity(cap);
        write_str(&mut buf, &self.statement);
        write_str(&mut buf, &self.turn_text);
        write_str(&mut buf, &self.prev_span);
        buf.extend_from_slice(&(self.key_sig.len() as u32).to_le_bytes());
        for &v in &self.key_sig {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn decode(mut bytes: &[u8]) -> io::Result<Self> {
        let statement = read_str(&mut bytes)?;
        let turn_text = read_str(&mut bytes)?;
        let prev_span = read_str(&mut bytes)?;
        let sig_len = read_u32(&mut bytes)? as usize;
        if bytes.len() < sig_len * 4 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated orbital key_sig",
            ));
        }
        let mut key_sig = Vec::with_capacity(sig_len);
        for _ in 0..sig_len {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[..4]);
            bytes = &bytes[4..];
            key_sig.push(f32::from_le_bytes(b));
        }
        Ok(Self {
            statement,
            turn_text,
            prev_span,
            key_sig,
        })
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn read_u32(bytes: &mut &[u8]) -> io::Result<u32> {
    if bytes.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u32"));
    }
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[..4]);
    *bytes = &bytes[4..];
    Ok(u32::from_le_bytes(b))
}

fn read_str(bytes: &mut &[u8]) -> io::Result<String> {
    let len = read_u32(bytes)? as usize;
    if bytes.len() < len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated string",
        ));
    }
    let s = String::from_utf8(bytes[..len].to_vec())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    *bytes = &bytes[len..];
    Ok(s)
}

/// Compact always-resident index metadata for one orbital record.
#[derive(Clone, Debug)]
pub struct RecordMeta {
    pub id: u64,
    pub true_pos: u64,
    pub turn_id: u64,
    pub timestamp_day: i32,
    pub entities: Vec<String>,
    pub subject_key: Option<String>,
    pub supersedes: Option<u64>,
    pub superseded_by: Option<u64>,
    pub last_used_turn: u64,
    pub is_summary: bool,
    /// Number of indexed content words in this record (for Okapi BM25 length normalization).
    pub content_word_count: u32,
    /// On-disk location `(offset, byte_len)` once spilled.
    pub disk_loc: Option<(u64, u32)>,
}

/// Full record view (metadata + faulted-in payload).
#[derive(Clone, Debug)]
pub struct OrbitalRecord<'a> {
    pub meta: &'a RecordMeta,
    pub payload: &'a RecordPayload,
}

/// Disk-paged orbital record store with strict RAM and disk budgets.
pub struct OrbitalStore {
    ram_budget_bytes: usize,
    disk_budget_bytes: usize,
    next_id: u64,
    /// Compact always-resident metadata indexed by `record_id`.
    metas: Vec<RecordMeta>,
    /// Hot in-RAM payload cache (`record_id -> RecordPayload`).
    hot_payloads: HashMap<u64, RecordPayload>,
    hot_bytes: usize,
    /// Inverted index: content word -> `Vec<(record_id, term_freq)>`.
    inverted: HashMap<String, Vec<(u64, u16)>>,
    /// Entity adjacency index: entity -> `Vec<record_id>` for multi-hop expansion.
    entity_index: HashMap<String, Vec<u64>>,
    /// Latest active record per normalized subject key for update/supersede linking.
    subject_latest: HashMap<String, u64>,
    /// Optional disk spill file and path.
    spill_path: Option<PathBuf>,
    spill_file: Option<File>,
    disk_bytes_written: u64,
    /// Optional L2-normalized dense semantic embeddings indexed by `record_id`,
    /// always resident alongside the inverted index for hybrid semantic + BM25 recall.
    embeddings: Vec<Option<Vec<f32>>>,
    embedding_count: usize,
    embedding_bytes: usize,
    /// Running unnormalized sum of resident L2 embeddings for O(1) document-centroid hubness removal.
    embedding_sum: Vec<f64>,
    /// Running sum of `content_word_count` across all records for O(1) BM25 `avgdl`.
    total_content_words: u64,
}

impl OrbitalStore {
    /// Creates an orbital store. If `spill_path` is `Some`, cold payloads page to that file;
    /// if `None`, payloads remain in RAM (useful for ephemeral or unit-test runs).
    pub fn new(
        ram_budget_bytes: usize,
        disk_budget_bytes: usize,
        spill_path: Option<&Path>,
    ) -> io::Result<Self> {
        let (path_buf, file) = if let Some(p) = spill_path {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(p)?;
            (Some(p.to_path_buf()), Some(f))
        } else {
            (None, None)
        };

        Ok(Self {
            ram_budget_bytes: ram_budget_bytes.max(4096),
            disk_budget_bytes: disk_budget_bytes.max(65536),
            next_id: 0,
            metas: Vec::new(),
            hot_payloads: HashMap::new(),
            hot_bytes: 0,
            inverted: HashMap::new(),
            entity_index: HashMap::new(),
            subject_latest: HashMap::new(),
            spill_path: path_buf,
            spill_file: file,
            disk_bytes_written: 0,
            embeddings: Vec::new(),
            embedding_count: 0,
            embedding_bytes: 0,
            embedding_sum: Vec::new(),
            total_content_words: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.metas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }

    /// Mean indexed content-word length across stored records (`>= 1.0`) for Okapi BM25.
    pub fn avg_content_words(&self) -> f32 {
        if self.metas.is_empty() {
            1.0
        } else {
            (self.total_content_words as f32 / self.metas.len() as f32).max(1.0)
        }
    }

    pub fn metas(&self) -> &[RecordMeta] {
        &self.metas
    }

    pub fn meta(&self, id: u64) -> Option<&RecordMeta> {
        self.metas.get(id as usize)
    }

    pub fn inverted_postings(&self, term: &str) -> Option<&[(u64, u16)]> {
        self.inverted.get(term).map(Vec::as_slice)
    }

    pub fn entity_records(&self, entity: &str) -> Option<&[u64]> {
        self.entity_index.get(entity).map(Vec::as_slice)
    }

    pub fn spill_path(&self) -> Option<&Path> {
        self.spill_path.as_deref()
    }

    /// Returns true if at least one record carries a dense semantic embedding.
    pub fn has_embeddings(&self) -> bool {
        self.embedding_count > 0
    }

    /// Number of records currently carrying a dense semantic embedding.
    pub fn embedding_count(&self) -> usize {
        self.embedding_count
    }

    /// Returns the L2-normalized mean direction of all resident embeddings (for
    /// All-But-The-Top / document-centroid hubness removal), if at least 16 embeddings
    /// of uniform dimension are stored.
    pub fn embedding_centroid_unit(&self) -> Option<Vec<f32>> {
        if self.embedding_count < 16 || self.embedding_sum.is_empty() {
            return None;
        }
        let mean: Vec<f32> = self
            .embedding_sum
            .iter()
            .map(|&s| (s / self.embedding_count as f64) as f32)
            .collect();
        normalize_l2_vec(&mean)
    }

    /// Returns the L2-normalized dense semantic embedding for `id`, if present.
    pub fn embedding(&self, id: u64) -> Option<&[f32]> {
        self.embeddings
            .get(id as usize)
            .and_then(|opt| opt.as_deref())
    }

    /// Attaches or replaces the dense semantic embedding for an existing record `id`.
    /// Empty or zero-norm vectors clear any existing embedding on `id`.
    pub fn set_embedding(&mut self, id: u64, embedding: &[f32]) {
        let idx = id as usize;
        if idx >= self.embeddings.len() {
            return;
        }
        if let Some(prev) = self.embeddings[idx].take() {
            self.embedding_count = self.embedding_count.saturating_sub(1);
            self.embedding_bytes = self
                .embedding_bytes
                .saturating_sub(prev.len() * std::mem::size_of::<f32>());
            if self.embedding_sum.len() == prev.len() {
                for (acc, &v) in self.embedding_sum.iter_mut().zip(prev.iter()) {
                    *acc -= f64::from(v);
                }
            }
        }
        if let Some(normed) = normalize_l2_vec(embedding) {
            if self.embedding_count == 0 {
                self.embedding_sum = normed.iter().map(|&v| f64::from(v)).collect();
            } else if self.embedding_sum.len() == normed.len() {
                for (acc, &v) in self.embedding_sum.iter_mut().zip(normed.iter()) {
                    *acc += f64::from(v);
                }
            } else {
                // Mixed embedding dimensions: disable centroid tracking safely.
                self.embedding_sum.clear();
            }
            self.embedding_bytes += normed.len() * std::mem::size_of::<f32>();
            self.embedding_count += 1;
            self.embeddings[idx] = Some(normed);
        }
    }

    /// Inserts a new record together with an optional dense semantic embedding.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_with_embedding(
        &mut self,
        payload: RecordPayload,
        content_words: &[String],
        entities: Vec<String>,
        subject_key: Option<String>,
        true_pos: u64,
        turn_id: u64,
        timestamp_day: i32,
        is_summary: bool,
        embedding: Option<&[f32]>,
    ) -> u64 {
        let id = self.insert(
            payload,
            content_words,
            entities,
            subject_key,
            true_pos,
            turn_id,
            timestamp_day,
            is_summary,
        );
        if let Some(emb) = embedding {
            self.set_embedding(id, emb);
        }
        id
    }

    /// Inserts a new record, automatically linking `supersedes` / `superseded_by` when
    /// `subject_key` updates an earlier record.
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &mut self,
        payload: RecordPayload,
        content_words: &[String],
        entities: Vec<String>,
        subject_key: Option<String>,
        true_pos: u64,
        turn_id: u64,
        timestamp_day: i32,
        is_summary: bool,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;

        let supersedes = if let Some(ref sk) = subject_key {
            if let Some(&prev_id) = self.subject_latest.get(sk) {
                if let Some(prev_meta) = self.metas.get_mut(prev_id as usize) {
                    prev_meta.superseded_by = Some(id);
                }
                self.subject_latest.insert(sk.clone(), id);
                Some(prev_id)
            } else {
                self.subject_latest.insert(sk.clone(), id);
                None
            }
        } else {
            None
        };

        // Update inverted term index with per-record term frequency.
        let mut tf_map: HashMap<&str, u16> = HashMap::new();
        for w in content_words {
            *tf_map.entry(w.as_str()).or_insert(0) =
                tf_map.get(w.as_str()).copied().unwrap_or(0).saturating_add(1);
        }
        for (term, tf) in tf_map {
            self.inverted
                .entry(term.to_string())
                .or_default()
                .push((id, tf));
        }

        // Update entity graph index.
        for ent in &entities {
            self.entity_index.entry(ent.clone()).or_default().push(id);
        }

        let content_word_count = content_words.len().min(u32::MAX as usize) as u32;
        self.total_content_words = self.total_content_words.saturating_add(u64::from(content_word_count));

        self.hot_bytes += payload.approx_bytes();
        self.hot_payloads.insert(id, payload);
        self.metas.push(RecordMeta {
            id,
            true_pos,
            turn_id,
            timestamp_day,
            entities,
            subject_key,
            supersedes,
            superseded_by: None,
            last_used_turn: turn_id,
            is_summary,
            content_word_count,
            disk_loc: None,
        });
        self.embeddings.push(None);

        id
    }

    /// Pages least-recently-used hot payloads out to disk while over `ram_budget_bytes` (§3.3).
    pub fn enforce_ram_budget(&mut self) -> io::Result<usize> {
        if self.hot_bytes <= self.ram_budget_bytes || self.spill_file.is_none() {
            return Ok(0);
        }

        // Order hot IDs by oldest `last_used_turn`.
        let mut hot_ids: Vec<(u64, u64)> = self
            .hot_payloads
            .keys()
            .filter_map(|&id| self.metas.get(id as usize).map(|m| (id, m.last_used_turn)))
            .collect();
        hot_ids.sort_by_key(|&(_, turn)| turn);

        let mut paged = 0usize;
        for (id, _) in hot_ids {
            if self.hot_bytes <= self.ram_budget_bytes {
                break;
            }
            if self.disk_bytes_written as usize >= self.disk_budget_bytes {
                break;
            }
            let Some(payload) = self.hot_payloads.remove(&id) else {
                continue;
            };
            self.hot_bytes = self.hot_bytes.saturating_sub(payload.approx_bytes());

            // Only write to disk if this record has not already been spilled.
            if self.metas[id as usize].disk_loc.is_none() {
                let encoded = payload.encode();
                if let Some(ref mut file) = self.spill_file {
                    let offset = file.seek(SeekFrom::End(0))?;
                    file.write_all(&encoded)?;
                    let len = encoded.len() as u32;
                    self.metas[id as usize].disk_loc = Some((offset, len));
                    self.disk_bytes_written += u64::from(len);
                }
            }
            paged += 1;
        }
        Ok(paged)
    }

    /// Faults `id`'s payload back into RAM from disk if paged out (§3.3).
    pub fn ensure_loaded(&mut self, id: u64, current_turn: u64) -> io::Result<bool> {
        let Some(meta) = self.metas.get_mut(id as usize) else {
            return Ok(false);
        };
        meta.last_used_turn = current_turn;
        if self.hot_payloads.contains_key(&id) {
            return Ok(true);
        }
        let Some((offset, len)) = meta.disk_loc else {
            return Ok(false);
        };
        let Some(ref mut file) = self.spill_file else {
            return Ok(false);
        };
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len as usize];
        file.read_exact(&mut buf)?;
        let payload = RecordPayload::decode(&buf)?;
        self.hot_bytes += payload.approx_bytes();
        self.hot_payloads.insert(id, payload);
        Ok(true)
    }

    /// Returns a loaded record view (`ensure_loaded` must be called first for paged records).
    pub fn get_loaded(&self, id: u64) -> Option<OrbitalRecord<'_>> {
        let meta = self.metas.get(id as usize)?;
        let payload = self.hot_payloads.get(&id)?;
        Some(OrbitalRecord { meta, payload })
    }

    /// Resident RAM bytes used by hot payloads + index structures.
    pub fn resident_ram_bytes(&self) -> usize {
        let meta_bytes = self.metas.len() * std::mem::size_of::<RecordMeta>();
        let inv_bytes: usize = self
            .inverted
            .iter()
            .map(|(k, v)| k.len() + v.len() * std::mem::size_of::<(u64, u16)>())
            .sum();
        let ent_bytes: usize = self
            .entity_index
            .iter()
            .map(|(k, v)| k.len() + v.len() * std::mem::size_of::<u64>())
            .sum();
        self.hot_bytes + meta_bytes + inv_bytes + ent_bytes + self.embedding_bytes
    }

    /// Hot payload RAM bytes alone (bounded by `ram_budget_bytes`).
    pub fn hot_payload_bytes(&self) -> usize {
        self.hot_bytes
    }

    /// Total bytes written to the on-disk spill file.
    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes_written
    }
}

/// L2-normalizes `v` into a unit vector; returns `None` if empty or near-zero norm.
pub(crate) fn normalize_l2_vec(v: &[f32]) -> Option<Vec<f32>> {
    if v.is_empty() {
        return None;
    }
    let norm_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-24 {
        return None;
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    Some(v.iter().map(|&x| x * inv).collect())
}
