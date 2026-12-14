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
            "Engineer living in Calvinia named Mandy keeps the cobalt ledger."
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
        .begin_user_turn_with_embedding("Who visited South Africa?", Some(&q_emb), None)
        .unwrap();
    let p_gpu = s_gpu
        .begin_user_turn_with_embedding("Who visited South Africa?", Some(&q_emb), None)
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
            .any(|j| j.statement.contains("Mandy"))
    );
    for (a, b) in p_cpu.recalled_jobs.iter().zip(&p_gpu.recalled_jobs) {
        assert_eq!(a.record_id, b.record_id);
        assert!((a.score - b.score).abs() < 1e-5);
    }
}
