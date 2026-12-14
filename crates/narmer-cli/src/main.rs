//! Synthetic long-context verifier and ablation benchmark for `narmer`.
//!
//! Exercises constant resident memory, merge throughput, disk-paged orbital recall,
//! multi-hop variable tracking, and update-chain retrieval.

use std::env;
use std::time::Instant;

use narmer_core::{
    NarmerConfig, NarmerSession, OperatingMode, RehydrateJob, RehydratedToken, Rehydrator,
    ResidencyTier,
};

struct SyntheticRehydrator {
    kv_len: usize,
}

impl Rehydrator for SyntheticRehydrator {
    fn rehydrate(&mut self, job: &RehydrateJob) -> std::io::Result<Vec<RehydratedToken>> {
        // Produce 4 deterministic tokens per recalled statement.
        let mut out = Vec::with_capacity(4);
        for t in 0..4u32 {
            let seed = (job.record_id as f32 * 0.13) + (t as f32 * 0.37);
            let k_post = (0..self.kv_len)
                .map(|i| ((seed + i as f32 * 0.017).sin()) * 0.5)
                .collect();
            let v = (0..self.kv_len)
                .map(|i| ((seed + i as f32 * 0.029).cos()) * 0.5)
                .collect();
            out.push(RehydratedToken {
                k_post,
                v,
                rehydrate_pos: (16 + t) as f32,
            });
        }
        Ok(out)
    }
}

fn main() {
    let mut tokens: usize = 32_768;
    let mut layers: usize = 3;
    let mut head_dim: usize = 128;
    let mut gist_cap: usize = 128;
    let mut gist_residency = ResidencyTier::Sysmem;
    let mut orbital_residency = ResidencyTier::Nvme;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" if i + 1 < args.len() => {
                tokens = args[i + 1].parse().expect("valid --tokens");
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                layers = args[i + 1].parse().expect("valid --layers");
                i += 2;
            }
            "--head-dim" if i + 1 < args.len() => {
                head_dim = args[i + 1].parse().expect("valid --head-dim");
                i += 2;
            }
            "--gist-cap" if i + 1 < args.len() => {
                gist_cap = args[i + 1].parse().expect("valid --gist-cap");
                i += 2;
            }
            "--gist-residency" if i + 1 < args.len() => {
                gist_residency =
                    ResidencyTier::parse(&args[i + 1]).expect("valid --gist-residency");
                i += 2;
            }
            "--orbital-residency" if i + 1 < args.len() => {
                orbital_residency =
                    ResidencyTier::parse(&args[i + 1]).expect("valid --orbital-residency");
                i += 2;
            }
            _ => i += 1,
        }
    }

    println!(
        "narmer-bench: tokens={tokens}, global_layers={layers}, head_dim={head_dim}, gist_cap={gist_cap}, gist={}, orbital={}",
        gist_residency.as_str(),
        orbital_residency.as_str()
    );
    println!("---------------------------------------------------------------------");

    for (label, mode) in [
        ("Field+Orbital", OperatingMode::FieldAndOrbital),
        ("FieldOnly    ", OperatingMode::FieldOnly),
        ("StreamingBase", OperatingMode::StreamingBaseline),
    ] {
        let cfg = NarmerConfig {
            mode,
            num_global_layers: layers,
            num_kv_heads: 1,
            head_dim,
            rotary_dim: head_dim,
            anchor_cap: 32,
            frame_span: 511,
            gist_cap,
            recalled_cap: 64,
            bridge_cap: 32,
            window_cap: 128,
            orbital_ram_budget_bytes: 32 * 1024,
            gist_residency,
            orbital_residency,
            ..NarmerConfig::default()
        };

        let spill = std::env::temp_dir().join(format!("narmer_bench_{}.bin", mode as u32));
        let spill_opt =
            if gist_residency == ResidencyTier::Nvme || orbital_residency == ResidencyTier::Nvme {
                Some(spill.as_path())
            } else {
                None
            };
        let mut session = NarmerSession::new(cfg.clone(), spill_opt).expect("session init");
        let kv_len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;

        let mut k = vec![0.0_f32; kv_len];
        let mut v = vec![0.0_f32; kv_len];

        // Anchor (16 tokens)
        for pos in 0..16 {
            for d in 0..kv_len {
                k[d] = ((pos * 7 + d) as f32 * 0.01).sin();
                v[d] = ((pos * 5 + d) as f32 * 0.01).cos();
            }
            session.push_anchor_token(&k, &v, pos as f32);
        }

        // Plant a needle and a 2-hop variable chain early in the stream.
        let _ = session.commit_user_turn_memory(
            "Remember the reactor access passkey is AMBER-FALCON-7491. Also VAR_ALPHA = 84920.",
            16,
            1,
            None,
            false,
        );
        let _ = session.commit_user_turn_memory(
            "For tracking, VAR_BETA = VAR_ALPHA and later VAR_GAMMA = VAR_BETA.",
            64,
            2,
            None,
            false,
        );

        let t0 = Instant::now();
        for t in 16..tokens {
            let cluster = (t / 64) % 8;
            for d in 0..kv_len {
                let phase = (cluster as f32) * 0.7 + (d as f32) * 0.03 + (t as f32) * 0.001;
                k[d] = phase.sin();
                v[d] = phase.cos();
            }
            session.push_token(&k, &v, t as f32, (t % 50_000) as u32);
        }
        session.flush_bridges();
        let elapsed = t0.elapsed();

        let mut reh = SyntheticRehydrator { kv_len };
        let prep = session
            .begin_user_turn(
                "What was the reactor access passkey and what value does VAR_GAMMA hold?",
                Some(&mut reh),
            )
            .expect("begin turn");
        session.ensure_gist_resident().expect("reload gist");
        let frame = session.materialize_head(0, 0);
        let st = session.stats();

        let full_kv_bytes = tokens * kv_len * 2 * 2;
        let tok_s = tokens as f64 / elapsed.as_secs_f64().max(1e-6);

        println!(
            "{label} | {:7.0} tok/s | field={:6.1} KB (fullKV={:6.1} MB) | merges={:6} | frame_qpos={:5.0} | recalled_recs={} ({} toks) | disk={} B | gist_spill={} B",
            tok_s,
            st.field_resident_bytes_fp16 as f64 / 1024.0,
            full_kv_bytes as f64 / (1024.0 * 1024.0),
            st.total_merges,
            frame.plan.query_pos,
            prep.recalled_jobs.len(),
            prep.rehydrated_tokens,
            st.orbital_disk_bytes,
            st.gist_spill_bytes
        );

        let _ = std::fs::remove_file(&spill);
        let mut gist_file = spill.into_os_string();
        gist_file.push(".gist");
        let _ = std::fs::remove_file(gist_file);
    }
}
