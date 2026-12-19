use std::io;

use narmer_core::{
    FrequencySketch, NarmerConfig, NarmerSession, OperatingMode, RehydrateJob, RehydratedToken,
    Rehydrator, RopeLayout, SlotKind,
};

struct MockRehydrator {
    kv_len: usize,
    called_ids: Vec<u64>,
}

impl Rehydrator for MockRehydrator {
    fn rehydrate(&mut self, job: &RehydrateJob) -> io::Result<Vec<RehydratedToken>> {
        self.called_ids.push(job.record_id);
        Ok(vec![RehydratedToken {
            k_post: vec![0.25; self.kv_len],
            v: vec![0.5; self.kv_len],
            rehydrate_pos: 12.0,
        }])
    }
}

fn small_config(mode: OperatingMode) -> NarmerConfig {
    NarmerConfig {
        mode,
        num_global_layers: 2,
        num_kv_heads: 2,
        head_dim: 16,
        rotary_dim: 12, // Partial RoPE (4 NOPE dims)
        rope_layout: RopeLayout::RotateHalf,
        anchor_cap: 8,
        frame_span: 191,
        gist_cap: 32,
        recalled_cap: 64,
        bridge_cap: 8,
        window_cap: 24,
        orbital_ram_budget_bytes: 512, // Tiny RAM cap to force disk paging
        orbital_disk_budget_bytes: 1024 * 1024,
        ..NarmerConfig::default()
    }
}

#[test]
fn constant_resident_memory_and_bounded_frame_over_long_stream() {
    let cfg = small_config(OperatingMode::FieldOnly);
    let mut session = NarmerSession::new(cfg.clone(), None).unwrap();
    session.register_sink_tokens(&[0, 1, 2]);

    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    for p in 0..8 {
        session.push_anchor_token(&vec![0.1; kv_len], &vec![0.2; kv_len], p as f32);
    }

    let mut mem_at_500 = 0usize;

    for t in 8..5000usize {
        let mut k = vec![0.0_f32; kv_len];
        let mut v = vec![0.0_f32; kv_len];
        for d in 0..kv_len {
            k[d] = ((t % 17) as f32 * 0.3 + d as f32 * 0.1).sin();
            v[d] = ((t % 13) as f32 * 0.2 + d as f32 * 0.05).cos();
        }
        // Inject periodic sink tokens to verify sink filtering.
        let tok_id = if t % 19 == 0 { 1 } else { (t as u32) + 100 };
        session.push_token(&k, &v, t as f32, tok_id);

        if t == 500 {
            session.flush_bridges();
            mem_at_500 = session.stats().field_resident_bytes_fp16;
        }
    }
    session.flush_bridges();
    let mem_at_5000 = session.stats().field_resident_bytes_fp16;

    // Resident memory after saturation must remain bounded and virtually flat (codebook cap).
    assert!(
        mem_at_5000 <= mem_at_500 + 8192,
        "resident memory grew unexpectedly: {mem_at_500} -> {mem_at_5000}"
    );

    let frame = session.materialize_head(0, 0);
    assert_eq!(frame.plan.query_pos, (8 + cfg.frame_span) as f32);
    assert!(frame.gist_count <= cfg.gist_cap);
    assert_eq!(
        frame
            .slot_kinds
            .iter()
            .filter(|&&s| s == SlotKind::Anchor)
            .count(),
        8
    );
    assert!(
        frame.attn_bias[frame.gist_offset..frame.gist_offset + frame.gist_count]
            .iter()
            .any(|&b| b > 0.0),
        "merged gist wells must carry positive log-mass attention bias"
    );

    // Dense frame mode pins query_pos == frame.len so dense causal engines see exact contiguous distances.
    let dense = session.materialize_head_dense(0, 0);
    assert_eq!(dense.plan.query_pos, dense.len as f32);
    assert_eq!(
        dense.plan.window_start + (cfg.window_cap as f32),
        dense.plan.query_pos
    );

    // Direct strided interleaved materialization must match per-head materialize_all_dense bit-for-bit.
    let all_dense = session.materialize_all_dense();
    let (n_slots, inter_k, inter_v) = session.materialize_layers_dense_interleaved();
    assert_eq!(n_slots, dense.len);
    let d = cfg.head_dim;
    let kv_heads = cfg.num_kv_heads;
    let row_w = kv_heads * d;
    for l in 0..cfg.num_global_layers {
        for slot in 0..n_slots {
            for h in 0..kv_heads {
                let f = &all_dense[l * kv_heads + h];
                let dst = slot * row_w + h * d;
                let src = slot * d;
                assert_eq!(&inter_k[l][dst..dst + d], &f.k_frame[src..src + d]);
                assert_eq!(&inter_v[l][dst..dst + d], &f.v_frame[src..src + d]);
            }
        }
    }
}

#[test]
fn disk_paged_orbital_recall_multihop_and_supersede() {
    let spill = std::env::temp_dir().join("narmer_test_orbital_paging.bin");
    let cfg = small_config(OperatingMode::FieldAndOrbital);
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let mut session = NarmerSession::new(cfg.clone(), Some(&spill)).unwrap();

    // Turn 1: initial quote + variable root
    let _ = session
        .commit_user_turn_memory(
            "Water heater quote: $1,100 from Acme Heating. Also VAR_X = 77421.",
            10,
            10,
            Some(&[4.2, 4.5, 5.1, 3.8]),
            false,
        )
        .unwrap();

    // Turn 2: multi-hop variable chain
    let _ = session
        .commit_user_turn_memory(
            "Assign VAR_Y = VAR_X and note that VAR_Z = VAR_Y for the lab ledger.",
            80,
            12,
            None,
            false,
        )
        .unwrap();

    // Flood 20 filler turns to force old payloads to page out to disk under the 512B RAM cap.
    for i in 0..20 {
        let filler = format!(
            "Routine maintenance note {i}: checked filter batch #{i}099 at station NORTH-{i} with pressure 42.{i} psi."
        );
        let _ = session
            .commit_user_turn_memory(&filler, 200 + i as u64 * 40, 20 + i, None, false)
            .unwrap();
    }

    // Turn 23: superseded water heater quote
    let _ = session
        .commit_user_turn_memory(
            "Water heater quote: $1,425 from Bluestone Plumbing and they can do it Monday.",
            1200,
            90,
            None,
            false,
        )
        .unwrap();

    // Advance field true_len past the live window so all earlier turns are eligible for recall.
    let k = vec![0.1_f32; kv_len];
    let v = vec![0.2_f32; kv_len];
    for t in 0..2000u64 {
        session.push_token(&k, &v, t as f32, 42);
    }

    let st = session.stats();
    assert!(
        st.orbital_disk_bytes > 0,
        "expected cold payloads to page out to disk under 512B RAM cap"
    );

    // 1. Multi-hop query on VAR_Z should fault records in from disk and pull VAR_X along with VAR_Z!
    let mut reh = MockRehydrator {
        kv_len,
        called_ids: Vec::new(),
    };
    let prep_vt = session
        .begin_user_turn("What numeric value does VAR_Z resolve to?", Some(&mut reh))
        .unwrap();
    let vt_text: String = prep_vt
        .recalled_jobs
        .iter()
        .map(|j| j.statement.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        vt_text.contains("VAR_Z") && vt_text.contains("77421"),
        "multi-hop recall should bring both VAR_Z link and VAR_X value, got: {vt_text}"
    );
    assert!(prep_vt.rehydrated_tokens > 0);
    assert!(!reh.called_ids.is_empty());

    // 2. Current update query should surface the updated Bluestone quote ($1,425).
    let prep_quote = session
        .begin_user_turn("What did the water heater quote end up costing?", None)
        .unwrap();
    assert!(
        prep_quote
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("$1,425") && !j.is_retired),
        "expected current $1,425 quote, got: {:?}",
        prep_quote.recalled_jobs
    );

    // 3. History query should still reach the retired $1,100 quote.
    let prep_hist = session
        .begin_user_turn(
            "What was the water heater quote originally before the new one?",
            None,
        )
        .unwrap();
    assert!(
        prep_hist
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("$1,100") && j.is_retired),
        "expected retired $1,100 quote to stay reachable, got: {:?}",
        prep_hist.recalled_jobs
    );

    // 4. Generic short follow-up should skip orbital recall.
    let prep_follow = session
        .begin_user_turn("Continue, tell me more.", None)
        .unwrap();
    assert!(prep_follow.recalled_jobs.is_empty());

    let _ = std::fs::remove_file(&spill);
}

#[test]
fn space_saving_frequency_sketch_recovers_heavy_hitters() {
    let mut sketch = FrequencySketch::new(32);
    for _ in 0..80 {
        sketch.ingest_text("quartzite basalt obsidian");
    }
    for i in 0..200 {
        sketch.ingest_text(&format!("rareword{i} noise{i}"));
    }
    let top = sketch.top_k(3);
    let words: Vec<&str> = top.iter().map(|(w, _)| w.as_str()).collect();
    assert!(words.contains(&"quartzite"));
    assert!(words.contains(&"basalt"));
    assert!(words.contains(&"obsidian"));
}

#[test]
fn residency_tier_parse_and_nvme_gist_spill_exact_parity() {
    use narmer_core::ResidencyTier;

    assert_eq!(ResidencyTier::parse("gpu").unwrap(), ResidencyTier::Gpu);
    assert_eq!(ResidencyTier::parse("VRAM").unwrap(), ResidencyTier::Gpu);
    assert_eq!(
        ResidencyTier::parse("sysmem").unwrap(),
        ResidencyTier::Sysmem
    );
    assert_eq!(
        ResidencyTier::parse("memory").unwrap(),
        ResidencyTier::Sysmem
    );
    assert_eq!(ResidencyTier::parse("nvme").unwrap(), ResidencyTier::Nvme);
    assert_eq!(ResidencyTier::parse("disk").unwrap(), ResidencyTier::Nvme);
    assert!(ResidencyTier::parse("tape").is_err());

    // Fail fast when gist_residency=nvme is requested without any spill path.
    let mut bad_cfg = small_config(OperatingMode::FieldOnly);
    bad_cfg.gist_residency = ResidencyTier::Nvme;
    assert!(NarmerSession::new(bad_cfg, None).is_err());

    // Compare sysmem baseline against NVMe gist spill/reload across multiple flushes.
    let pid = std::process::id();
    let spill_base = std::env::temp_dir().join(format!("narmer_test_gist_spill_{pid}.bin"));
    let gist_file = std::env::temp_dir().join(format!("narmer_test_gist_spill_{pid}.bin.gist"));
    let _ = std::fs::remove_file(&spill_base);
    let _ = std::fs::remove_file(&gist_file);

    let cfg_sys = small_config(OperatingMode::FieldOnly);
    let mut cfg_nvme = cfg_sys.clone();
    cfg_nvme.gist_residency = ResidencyTier::Nvme;

    let mut s_sys = NarmerSession::new(cfg_sys.clone(), None).unwrap();
    let mut s_nvme = NarmerSession::new(cfg_nvme, Some(&spill_base)).unwrap();

    let kv_len = cfg_sys.num_global_layers * cfg_sys.num_kv_heads * cfg_sys.head_dim;
    for p in 0..8 {
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((p * 3 + i) as f32 * 0.05).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((p * 5 + i) as f32 * 0.05).cos())
            .collect();
        s_sys.push_anchor_token(&k, &v, p as f32);
        s_nvme.push_anchor_token(&k, &v, p as f32);
    }

    // Round 1: fill past gist_cap, flush (triggers NVMe spill & RAM release), reload, verify exact.
    for t in 8..320usize {
        let cluster = (t / 16) % 7;
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((cluster * 11 + i) as f32 * 0.07 + t as f32 * 0.002).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((cluster * 13 + i) as f32 * 0.07 + t as f32 * 0.002).cos())
            .collect();
        s_sys.push_token(&k, &v, t as f32, (t + 10) as u32);
        s_nvme.push_token(&k, &v, t as f32, (t + 10) as u32);
    }
    s_sys.flush_bridges();
    s_nvme.flush_bridges();

    let st_spilled = s_nvme.stats();
    assert!(
        st_spilled.gist_spilled,
        "expected gist wells spilled after flush_bridges"
    );
    assert!(st_spilled.gist_spill_bytes > 0);
    assert!(
        st_spilled.field_resident_bytes_fp16 < s_sys.stats().field_resident_bytes_fp16,
        "spilled field should hold less RAM than sysmem baseline"
    );

    // Round 2: push more tokens while spilled (must auto-reload transparently!), flush again.
    for t in 320..512usize {
        let cluster = (t / 16) % 7;
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((cluster * 17 + i) as f32 * 0.07 + t as f32 * 0.003).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((cluster * 19 + i) as f32 * 0.07 + t as f32 * 0.003).cos())
            .collect();
        s_sys.push_token(&k, &v, t as f32, (t + 10) as u32);
        s_nvme.push_token(&k, &v, t as f32, (t + 10) as u32);
    }
    s_sys.flush_bridges();
    s_nvme.flush_bridges();
    assert!(s_nvme.stats().gist_spilled);

    s_nvme.ensure_gist_resident().unwrap();
    assert!(!s_nvme.stats().gist_spilled);

    let f_sys = s_sys.materialize_head(0, 0);
    let f_nvme = s_nvme.materialize_head(0, 0);
    assert_eq!(f_sys.len, f_nvme.len);
    assert_eq!(f_sys.gist_count, f_nvme.gist_count);
    let max_k = f_sys
        .k_frame
        .iter()
        .zip(&f_nvme.k_frame)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_v = f_sys
        .v_frame
        .iter()
        .zip(&f_nvme.v_frame)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_b = f_sys
        .attn_bias
        .iter()
        .zip(&f_nvme.attn_bias)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_k < 1e-4 && max_v < 1e-4 && max_b < 1e-5,
        "k={max_k} v={max_v} b={max_b}"
    );

    let _ = std::fs::remove_file(&spill_base);
    let _ = std::fs::remove_file(&gist_file);
}

#[test]
fn sysmem_orbital_zero_disk_and_dense_scorer_parity() {
    use narmer_core::{DenseScorer, ResidencyTier};
    use std::sync::{Arc, Mutex};

    struct CountingScorer {
        dim: usize,
        docs: Vec<Vec<f32>>,
        calls: Arc<Mutex<usize>>,
    }

    impl DenseScorer for CountingScorer {
        fn set_doc(&mut self, doc_id: usize, emb: &[f32]) -> std::io::Result<()> {
            if doc_id >= self.docs.len() {
                self.docs.resize(doc_id + 1, vec![0.0; self.dim]);
            }
            self.docs[doc_id] = emb.to_vec();
            Ok(())
        }

        fn score_batch(
            &mut self,
            queries: &[&[f32]],
            doc_count: usize,
        ) -> std::io::Result<Vec<f32>> {
            *self.calls.lock().unwrap() += 1;
            let mut out = vec![0.0_f32; queries.len() * doc_count];
            for (qi, q) in queries.iter().enumerate() {
                for d in 0..doc_count {
                    if let Some(doc) = self.docs.get(d) {
                        out[qi * doc_count + d] =
                            q.iter().zip(doc.iter()).map(|(a, b)| a * b).sum();
                    }
                }
            }
            Ok(out)
        }
    }

    let unused_spill = std::env::temp_dir().join(format!(
        "narmer_sysmem_should_not_exist_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&unused_spill);

    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_residency = ResidencyTier::Sysmem;
    cfg.orbital_store_all = true;

    let mut s_cpu = NarmerSession::new(cfg.clone(), Some(&unused_spill)).unwrap();
    cfg.orbital_residency = ResidencyTier::Gpu;
    let mut s_gpu = NarmerSession::new(cfg.clone(), None).unwrap();

    let calls = Arc::new(Mutex::new(0usize));
    s_gpu
        .attach_dense_scorer(Box::new(CountingScorer {
            dim: 8,
            docs: Vec::new(),
            calls: calls.clone(),
        }))
        .unwrap();
    assert!(s_gpu.has_dense_scorer());

    // Insert 20 passages (>= 16 triggers hubness centroid centering too).
    for i in 0..20usize {
        let mut emb = vec![0.0_f32; 8];
        emb[i % 8] = 1.0;
        emb[(i + 1) % 8] = 0.25;
        let text = if i == 3 {
            "Engineer living in Oaxaca named Clara keeps the cobalt ledger."
        } else {
            "Routine operations checklist item recorded without incident."
        };
        s_cpu
            .commit_passage(text, "", (i * 40) as u64, i as i32, Some(&emb))
            .unwrap();
        s_gpu
            .commit_passage(text, "", (i * 40) as u64, i as i32, Some(&emb))
            .unwrap();
    }

    // Sysmem orbital must not touch disk even when a spill path was supplied.
    assert_eq!(s_cpu.stats().orbital_disk_bytes, 0);
    assert!(!unused_spill.exists());

    // Advance true_len so all passages are outside the live recent window.
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let k = vec![0.1_f32; kv_len];
    let v = vec![0.2_f32; kv_len];
    for t in 0..1000usize {
        s_cpu.push_token(&k, &v, t as f32, t as u32);
        s_gpu.push_token(&k, &v, t as f32, t as u32);
    }

    let mut q_emb = vec![0.0_f32; 8];
    q_emb[3] = 1.0;
    q_emb[4] = 0.25;
    let p_cpu = s_cpu
        .begin_user_turn_with_embedding("Who visited Mexico?", Some(&q_emb), None)
        .unwrap();
    let p_gpu = s_gpu
        .begin_user_turn_with_embedding("Who visited Mexico?", Some(&q_emb), None)
        .unwrap();

    assert_eq!(
        *calls.lock().unwrap(),
        1,
        "DenseScorer should be invoked once per turn"
    );
    assert_eq!(p_cpu.recalled_jobs.len(), p_gpu.recalled_jobs.len());
    assert!(
        p_gpu
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("Clara"))
    );
    for (a, b) in p_cpu.recalled_jobs.iter().zip(&p_gpu.recalled_jobs) {
        assert_eq!(a.record_id, b.record_id);
        assert!((a.score - b.score).abs() < 1e-5);
    }
}

#[test]
fn turn_text_dedup_and_hard_disk_budget_eviction() {
    let pid = std::process::id();
    let spill = std::env::temp_dir().join(format!("narmer_test_disk_cap_{pid}.bin"));
    let _ = std::fs::remove_file(&spill);

    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_ram_budget_bytes = 512;
    cfg.orbital_disk_budget_bytes = 1024; // Tight 1 KiB disk ceiling
    cfg.orbital_store_all = true;
    let mut session = NarmerSession::new(cfg, Some(&spill)).unwrap();

    // Commit a large multi-statement turn; without turn_text dedup this would multiply N*size.
    let mut big_turn = String::new();
    for i in 0..40 {
        big_turn.push_str(&format!(
            "Sensor STATION-{i} reported voltage {i}.5V at rack {i}.\n"
        ));
    }
    let stored = session
        .commit_user_turn_memory(&big_turn, 0, 1, None, false)
        .unwrap();
    assert_eq!(stored, 40);

    let st = session.stats();
    assert!(
        st.orbital_disk_bytes <= 1024,
        "disk spill exceeded budget: {}",
        st.orbital_disk_bytes
    );
    assert!(
        st.orbital_hot_payload_bytes <= 512,
        "hot payload RAM exceeded hard cap after disk exhaustion: {}",
        st.orbital_hot_payload_bytes
    );
    assert!(
        st.orbital_evicted_records > 0,
        "expected cold evictions once disk budget filled"
    );

    let _ = std::fs::remove_file(&spill);
}

#[test]
fn entity_graph_expands_newest_active_mentions_past_16() {
    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_residency = narmer_core::ResidencyTier::Sysmem;
    cfg.recalled_cap = 192;
    cfg.frame_span = 512;
    cfg.recall_max_hops = 2;
    cfg.recall_max_records = 12;
    cfg.recalled_cap = 512;
    cfg.frame_span = 768;
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let mut session = NarmerSession::new(cfg, None).unwrap();

    // Create 24 early mentions of NEXUS so a naive .take(16) can never reach mention #25.
    for i in 0..24 {
        let line = format!("NEXUS daily check #{i} completed with status nominal {i}00.");
        session
            .commit_user_turn_memory(&line, (i * 20) as u64, i, None, false)
            .unwrap();
    }
    // Mention #25 links NEXUS to a newly introduced bridge entity HELIOS_KEY.
    session
        .commit_user_turn_memory(
            "NEXUS production secret is HELIOS_KEY = 99124.",
            600,
            25,
            None,
            false,
        )
        .unwrap();
    // Mention #26 links HELIOS_KEY to final query anchor ORION_GATE.
    session
        .commit_user_turn_memory(
            "ORION_GATE authenticates directly against NEXUS.",
            640,
            26,
            None,
            false,
        )
        .unwrap();

    let k = vec![0.1_f32; kv_len];
    let v = vec![0.2_f32; kv_len];
    for t in 0..1200u64 {
        session.push_token(&k, &v, t as f32, 7);
    }

    let prep = session
        .begin_user_turn("What secret does ORION_GATE use?", None)
        .unwrap();
    let joined: String = prep
        .recalled_jobs
        .iter()
        .map(|j| j.statement.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        joined.contains("99124"),
        "newest-first entity expansion should reach mention #25 past the first 16, got: {joined}"
    );
}

#[test]
fn bf16_gist_spill_reduces_size_and_preserves_accuracy() {
    use narmer_core::ResidencyTier;

    let pid = std::process::id();
    let p_f32 = std::env::temp_dir().join(format!("narmer_bf16_test_f32_{pid}.bin"));
    let p_bf16 = std::env::temp_dir().join(format!("narmer_bf16_test_bf16_{pid}.bin"));
    let g_f32 = std::env::temp_dir().join(format!("narmer_bf16_test_f32_{pid}.bin.gist"));
    let g_bf16 = std::env::temp_dir().join(format!("narmer_bf16_test_bf16_{pid}.bin.gist"));
    let _ = std::fs::remove_file(&p_f32);
    let _ = std::fs::remove_file(&p_bf16);
    let _ = std::fs::remove_file(&g_f32);
    let _ = std::fs::remove_file(&g_bf16);

    let mut cfg_f32 = small_config(OperatingMode::FieldOnly);
    cfg_f32.head_dim = 64;
    cfg_f32.rotary_dim = 64;
    cfg_f32.gist_residency = ResidencyTier::Nvme;
    cfg_f32.gist_spill_bf16 = false;

    let mut cfg_bf16 = cfg_f32.clone();
    cfg_bf16.gist_spill_bf16 = true;

    let mut s_f32 = NarmerSession::new(cfg_f32.clone(), Some(&p_f32)).unwrap();
    let mut s_bf16 = NarmerSession::new(cfg_bf16, Some(&p_bf16)).unwrap();

    let kv_len = cfg_f32.num_global_layers * cfg_f32.num_kv_heads * cfg_f32.head_dim;
    for t in 0..240usize {
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 11) as f32 * 0.2 + i as f32 * 0.03).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 9) as f32 * 0.17 + i as f32 * 0.02).cos())
            .collect();
        s_f32.push_token(&k, &v, t as f32, (t + 5) as u32);
        s_bf16.push_token(&k, &v, t as f32, (t + 5) as u32);
    }
    s_f32.flush_bridges();
    s_bf16.flush_bridges();

    let bytes_f32 = s_f32.stats().gist_spill_bytes;
    let bytes_bf16 = s_bf16.stats().gist_spill_bytes;
    assert!(
        bytes_bf16 * 10 < bytes_f32 * 6,
        "expected BF16 gist spill to be >40% smaller: bf16={bytes_bf16}, f32={bytes_f32}"
    );

    s_f32.ensure_gist_resident().unwrap();
    s_bf16.ensure_gist_resident().unwrap();
    let f1 = s_f32.materialize_head(0, 0);
    let f2 = s_bf16.materialize_head(0, 0);
    assert_eq!(f1.len, f2.len);
    let max_err = f1
        .k_frame
        .iter()
        .zip(&f2.k_frame)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 2e-2,
        "BF16 gist reload error too large: {max_err}"
    );

    let _ = std::fs::remove_file(&p_f32);
    let _ = std::fs::remove_file(&p_bf16);
    let _ = std::fs::remove_file(&g_f32);
    let _ = std::fs::remove_file(&g_bf16);
}

#[test]
fn conversational_roles_followup_enrichment_and_rehydrate_kv_cache() {
    use narmer_core::RecordRole;

    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_residency = narmer_core::ResidencyTier::Sysmem;
    cfg.recalled_cap = 192;
    cfg.frame_span = 512;
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let mut session = NarmerSession::new(cfg, None).unwrap();

    // Commit user, assistant, and tool memories.
    session
        .commit_user_turn_memory(
            "Cobalt Gateway listens on port 8443 behind Authelia.",
            10,
            1,
            None,
            false,
        )
        .unwrap();
    session
        .commit_assistant_turn_memory(
            "Agreed architecture: route Cobalt Gateway telemetry via TLS 1.3.",
            60,
            1,
            None,
        )
        .unwrap();
    session
        .commit_tool_output_memory("systemd status: Cobalt Gateway active pid 4821.", 110, 1)
        .unwrap();

    let k = vec![0.1_f32; kv_len];
    let v = vec![0.2_f32; kv_len];
    for t in 0..800u64 {
        session.push_token(&k, &v, t as f32, 9);
    }

    let mut reh = MockRehydrator {
        kv_len,
        called_ids: Vec::new(),
    };
    let p1 = session
        .begin_user_turn("How is Cobalt Gateway configured?", Some(&mut reh))
        .unwrap();
    assert!(p1.recalled_jobs.iter().any(|j| j.role == RecordRole::User));
    assert!(
        p1.recalled_jobs
            .iter()
            .any(|j| j.role == RecordRole::Assistant)
    );
    assert!(p1.recalled_jobs.iter().any(|j| j.role == RecordRole::Tool));
    let first_calls = reh.called_ids.len();
    assert!(first_calls >= 3);

    // Follow-up query omits "Cobalt Gateway" entirely — cross-turn enrichment + KV cache should hit!
    let p2 = session
        .begin_user_turn("What about that port?", Some(&mut reh))
        .unwrap();
    assert!(
        p2.recalled_jobs
            .iter()
            .any(|j| j.statement.contains("8443")),
        "follow-up query should recall Cobalt Gateway port via prior-turn enrichment, got: {:?}",
        p2.recalled_jobs
    );
    assert!(
        session.rehydrate_cache_hits() > 0,
        "re-selected records should hit cross-turn rehydrated KV cache"
    );
    assert_eq!(
        reh.called_ids.len(),
        first_calls,
        "cached records should not re-invoke Rehydrator"
    );

    // Pushing a new anchor token invalidates the rehydrate KV cache.
    session.push_anchor_token(&k, &v, 0.0);
    let _ = session
        .begin_user_turn("What port does Cobalt Gateway use?", Some(&mut reh))
        .unwrap();
    assert!(
        reh.called_ids.len() > first_calls,
        "anchor mutation should invalidate rehydrate KV cache"
    );
}

#[test]
fn statement_splitter_preserves_code_abbreviations_and_avoids_false_supersede() {
    use narmer_core::orbital::split_statements;

    let msg = "Dr. Vance reviewed e.g. the config.\n```rust\nfn port() -> u16 {\n    8443\n}\n```\nYesterday Tim checked port 8080.\nYesterday Tim checked disk 2.";
    let units = split_statements(msg, 64);
    assert_eq!(
        units.len(),
        4,
        "expected 4 units (sentence with abbrevs, atomic code block, 2 facts), got: {units:?}"
    );
    assert!(units[0].text.contains("Dr. Vance") && units[0].text.contains("e.g. the config."));
    assert!(units[1].text.starts_with("```rust") && units[1].text.ends_with("```"));
    assert!(units[1].subject_key.is_none());
    assert_ne!(
        units[2].subject_key, units[3].subject_key,
        "unrelated sentences sharing casual prefix 'Yesterday Tim checked' must not share subject_key"
    );
}

#[test]
fn session_checkpoint_save_and_cold_restore_exact_parity() {
    use narmer_core::{RecordRole, ResidencyTier};

    let pid = std::process::id();
    let spill_orig = std::env::temp_dir().join(format!("narmer_ckpt_orig_{pid}.bin"));
    let spill_rest = std::env::temp_dir().join(format!("narmer_ckpt_rest_{pid}.bin"));
    let ckpt_path = std::env::temp_dir().join(format!("narmer_ckpt_state_{pid}.nms1"));
    let _ = std::fs::remove_file(&spill_orig);
    let _ = std::fs::remove_file(&spill_rest);
    let _ = std::fs::remove_file(&ckpt_path);

    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_residency = ResidencyTier::Nvme;
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;

    let mut orig = NarmerSession::new(cfg.clone(), Some(&spill_orig)).unwrap();
    orig.register_sink_tokens(&[0, 1]);
    for p in 0..4 {
        orig.push_anchor_token(&vec![0.1 + p as f32 * 0.02; kv_len], &vec![0.2; kv_len], p as f32);
    }

    orig.commit_user_turn_memory(
        "Solar inverter quote: $4,200 from SunGrid.",
        10,
        1,
        None,
        false,
    )
    .unwrap();
    orig.commit_assistant_turn_memory(
        "Recommended panel layout: 18 panels on south roof.",
        40,
        1,
        None,
    )
    .unwrap();
    orig.commit_user_turn_memory(
        "Solar inverter quote: $4,850 from NorthStar Solar.",
        90,
        5,
        None,
        false,
    )
    .unwrap();
    let needle_emb = [0.0_f32, 0.95, 0.31, 0.0];
    orig.commit_passage(
        "Engineer living in Oaxaca named Clara keeps the vault keys.",
        "",
        150,
        6,
        Some(&needle_emb),
    )
    .unwrap();

    for t in 4..420usize {
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 13) as f32 * 0.25 + i as f32 * 0.04).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 11) as f32 * 0.19 + i as f32 * 0.03).cos())
            .collect();
        orig.push_token(&k, &v, t as f32, (t + 10) as u32);
    }
    orig.flush_bridges();

    let saved_bytes = orig.save_checkpoint(&ckpt_path).unwrap();
    assert!(saved_bytes > 0);
    let orig_frame = orig.materialize_head(0, 0);
    let orig_stats = orig.stats();

    // Remove the original spill file before restoring to prove checkpoint is 100% self-contained!
    drop(orig);
    let _ = std::fs::remove_file(&spill_orig);

    // Geometry mismatch must fail fast.
    let mut bad_cfg = cfg.clone();
    bad_cfg.head_dim = 32;
    assert!(NarmerSession::load_checkpoint(&ckpt_path, bad_cfg, Some(&spill_rest)).is_err());

    // Cold restore into a brand new session.
    let mut restored =
        NarmerSession::load_checkpoint(&ckpt_path, cfg, Some(&spill_rest)).unwrap();
    let rest_frame = restored.materialize_head(0, 0);
    let rest_stats = restored.stats();

    assert_eq!(rest_stats.true_len, orig_stats.true_len);
    assert_eq!(rest_stats.total_merges, orig_stats.total_merges);
    assert_eq!(rest_stats.orbital_records, orig_stats.orbital_records);
    assert_eq!(rest_frame.len, orig_frame.len);
    let max_k = orig_frame
        .k_frame
        .iter()
        .zip(&rest_frame.k_frame)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_v = orig_frame
        .v_frame
        .iter()
        .zip(&rest_frame.v_frame)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_k < 1e-5 && max_v < 1e-5, "k={max_k} v={max_v}");

    // Verify supersede recall, assistant role preservation, and dense embedding recall after restore.
    let p_quote = restored
        .begin_user_turn("What is the current solar inverter quote?", None)
        .unwrap();
    assert!(
        p_quote
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("$4,850") && !j.is_retired)
    );
    let p_asst = restored
        .begin_user_turn("What panel layout was recommended?", None)
        .unwrap();
    assert!(
        p_asst
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("18 panels") && j.role == RecordRole::Assistant)
    );
    let p_sem = restored
        .begin_user_turn_with_embedding("Who visited Mexico?", Some(&needle_emb), None)
        .unwrap();
    assert!(
        p_sem
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("Clara"))
    );

    let _ = std::fs::remove_file(&spill_rest);
    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn streaming_and_orbital_disables_gist_merging_while_preserving_recall() {
    let cfg = small_config(OperatingMode::StreamingAndOrbital);
    assert!(!cfg.mode.uses_gist_field());
    assert!(cfg.mode.uses_orbital());

    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let mut session = NarmerSession::new(cfg.clone(), None).unwrap();

    for pos in 0..4usize {
        let k = vec![0.25_f32; kv_len];
        let v = vec![0.50_f32; kv_len];
        session.push_anchor_token(&k, &v, pos as f32);
    }

    let stored = session
        .commit_user_turn_memory(
            "Remember the reactor access passkey is AMBER-FALCON-7491.",
            4,
            1,
            None,
            false,
        )
        .unwrap();
    assert!(stored >= 1);

    for t in 4..400usize {
        let k: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 11) as f32 * 0.2 + i as f32 * 0.03).sin())
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| ((t % 7) as f32 * 0.3 + i as f32 * 0.02).cos())
            .collect();
        session.push_token(&k, &v, t as f32, (t + 10) as u32);
    }
    session.flush_bridges();

    let st = session.stats();
    assert_eq!(st.total_merges, 0);
    assert_eq!(session.field().head(0, 0).gist_len(), 0);
    assert_eq!(session.field().head(0, 0).bridge_len(), 0);
    assert_eq!(session.field().head(0, 0).window_len(), cfg.window_cap);

    let prep = session
        .begin_user_turn("What is the reactor access passkey?", None)
        .unwrap();
    assert!(
        prep.recalled_jobs
            .iter()
            .any(|j| j.statement.contains("AMBER-FALCON-7491")),
        "orbital recall must remain active under StreamingAndOrbital"
    );
}

#[test]
fn tool_schema_subtoken_recall_survives_checkpoint_roundtrip() {
    let mut cfg = small_config(OperatingMode::FieldAndOrbital);
    cfg.orbital_residency = narmer_core::ResidencyTier::Sysmem;
    cfg.recalled_cap = 256;
    cfg.frame_span = 512;
    let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;

    let mut session = NarmerSession::new(cfg.clone(), None).unwrap();
    let k = vec![0.1_f32; kv_len];
    let v = vec![0.2_f32; kv_len];
    for pos in 0..4usize {
        session.push_anchor_token(&k, &v, pos as f32);
    }

    let overflow = r#"<tool_definitions>
{"function_declarations": [
  {"name": "deployContainerImage", "description": "Push build artifact.", "parametersJsonSchema": {"type": "object", "properties": {"targetClusterName": {"type": "string"}}}}
]}
</tool_definitions>"#;
    let n_records = session.commit_system_overflow(overflow, 4).unwrap();
    assert_eq!(n_records, 1);

    let ckpt = std::env::temp_dir().join(format!(
        "narmer_tool_ckpt_{}.nms1",
        std::process::id()
    ));
    session.save_checkpoint(&ckpt).unwrap();

    let mut restored = NarmerSession::load_checkpoint(&ckpt, cfg, None).unwrap();
    let _ = std::fs::remove_file(&ckpt);

    // Query using split camelCase sub-tokens ("cluster", "container") that only exist in the
    // inverted index if `restore_checkpoint_record` uses `extract_tool_content_words`.
    let prep = restored
        .begin_user_turn("Which tool accepts a cluster parameter for container builds?", None)
        .unwrap();
    assert!(
        prep.recalled_jobs
            .iter()
            .any(|j| j.statement.contains("deployContainerImage")),
        "expected ToolSchema sub-token recall after checkpoint restore, got: {:?}",
        prep.recalled_jobs
    );
}
