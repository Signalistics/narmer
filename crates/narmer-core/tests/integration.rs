use std::io;

use narmer_core::{
    FrequencySketch, NarmerConfig, NarmerSession, OperatingMode, RehydrateJob,
    RehydratedToken, Rehydrator, RopeLayout, SlotKind,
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
    let prep_follow = session.begin_user_turn("Continue, tell me more.", None).unwrap();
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
