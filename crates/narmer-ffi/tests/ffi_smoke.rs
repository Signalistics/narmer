use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;

use narmer_ffi::*;

extern "C" fn test_rehydrate_cb(
    user_ctx: *mut c_void,
    _record_id: u64,
    _prev_span: *const c_char,
    stmt: *const c_char,
    _true_pos: u64,
    _day: i32,
    emit: NmEmitTokenFn,
    emitter_ctx: *mut c_void,
) -> i32 {
    let count = unsafe { &mut *(user_ctx as *mut usize) };
    let text = unsafe { CStr::from_ptr(stmt) }.to_str().unwrap_or("");
    if text.contains("AMBER-7491") {
        *count += 1;
    }
    // 1 global layer * 1 kv head * 16 head_dim = 16 floats
    let k = [0.5_f32; 16];
    let v = [0.25_f32; 16];
    emit(emitter_ctx, k.as_ptr(), v.as_ptr(), 8.0)
}

#[test]
fn c_abi_end_to_end_roundtrip() {
    unsafe {
        let mut cfg = std::mem::zeroed::<NmConfig>();
        assert_eq!(nm_config_default(&mut cfg), NmStatus::Ok);
        cfg.num_global_layers = 1;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 16;
        cfg.rotary_dim = 16;
        cfg.anchor_cap = 4;
        cfg.frame_span = 63;
        cfg.gist_cap = 16;
        cfg.recalled_cap = 8;
        cfg.bridge_cap = 4;
        cfg.window_cap = 12;

        let mut session: *mut NmSession = ptr::null_mut();
        assert_eq!(
            nm_session_create(&cfg, ptr::null(), &mut session),
            NmStatus::Ok
        );
        assert!(!session.is_null());

        let k = [0.1_f32; 16];
        let v = [0.2_f32; 16];
        assert_eq!(
            nm_session_push_anchor(session, k.as_ptr(), v.as_ptr(), 0.0),
            NmStatus::Ok
        );

        let fact = CString::new("Reactor vault passcode is AMBER-7491.").unwrap();
        let mut stored = 0usize;
        assert_eq!(
            nm_session_commit_turn_memory(
                session,
                fact.as_ptr(),
                1,
                1,
                ptr::null(),
                0,
                false,
                &mut stored
            ),
            NmStatus::Ok
        );
        assert_eq!(stored, 1);

        for pos in 1..120u32 {
            assert_eq!(
                nm_session_push_token(session, k.as_ptr(), v.as_ptr(), pos as f32, pos + 10),
                NmStatus::Ok
            );
        }
        assert_eq!(nm_session_flush_bridges(session), NmStatus::Ok);

        let query = CString::new("What is the reactor vault passcode?").unwrap();
        let mut hits = 0usize;
        let mut prep = NmTurnPrep::default();
        assert_eq!(
            nm_session_begin_turn(
                session,
                query.as_ptr(),
                Some(test_rehydrate_cb),
                (&mut hits as *mut usize).cast::<c_void>(),
                &mut prep
            ),
            NmStatus::Ok
        );
        assert_eq!(hits, 1);
        assert_eq!(prep.recalled_records, 1);
        assert_eq!(prep.rehydrated_tokens, 1);

        let max_slots = 64usize;
        let mut k_out = vec![0.0_f32; max_slots * 16];
        let mut v_out = vec![0.0_f32; max_slots * 16];
        let mut bias_out = vec![0.0_f32; max_slots];
        let mut kinds_out = vec![0u8; max_slots];
        let mut meta = NmFrameMeta::default();
        assert_eq!(
            nm_session_materialize_head(
                session,
                0,
                0,
                k_out.as_mut_ptr(),
                v_out.as_mut_ptr(),
                bias_out.as_mut_ptr(),
                kinds_out.as_mut_ptr(),
                max_slots,
                &mut meta
            ),
            NmStatus::Ok
        );
        assert!(meta.total_slots > 0 && meta.total_slots <= max_slots);
        assert_eq!(meta.query_pos, 64.0);

        let mut stats = NmStats::default();
        assert_eq!(nm_session_stats(session, &mut stats), NmStatus::Ok);
        assert_eq!(stats.true_len, 120);
        assert!(stats.total_merges > 0);
        assert!(!stats.gist_spilled);

        nm_session_destroy(session);
    }
}

#[test]
fn c_abi_nvme_gist_spill_and_reload() {
    unsafe {
        let mut cfg = std::mem::zeroed::<NmConfig>();
        assert_eq!(nm_config_default(&mut cfg), NmStatus::Ok);
        cfg.num_global_layers = 1;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 16;
        cfg.rotary_dim = 16;
        cfg.anchor_cap = 4;
        cfg.frame_span = 63;
        cfg.gist_cap = 16;
        cfg.recalled_cap = 8;
        cfg.bridge_cap = 4;
        cfg.window_cap = 12;
        cfg.gist_residency = 2; // NM_RESIDENCY_NVME
        cfg.orbital_residency = 1; // NM_RESIDENCY_SYSMEM

        let spill_path =
            std::env::temp_dir().join(format!("narmer_ffi_gist_{}.bin", std::process::id()));
        let gist_path =
            std::env::temp_dir().join(format!("narmer_ffi_gist_{}.bin.gist", std::process::id()));
        let c_spill = CString::new(spill_path.to_str().unwrap()).unwrap();

        let mut session: *mut NmSession = ptr::null_mut();
        assert_eq!(
            nm_session_create(&cfg, c_spill.as_ptr(), &mut session),
            NmStatus::Ok
        );
        let k = [0.25_f32; 16];
        let v = [0.5_f32; 16];
        for pos in 0..80u32 {
            assert_eq!(
                nm_session_push_token(session, k.as_ptr(), v.as_ptr(), pos as f32, pos + 1),
                NmStatus::Ok
            );
        }
        assert_eq!(nm_session_flush_bridges(session), NmStatus::Ok);

        let mut stats = NmStats::default();
        assert_eq!(nm_session_stats(session, &mut stats), NmStatus::Ok);
        assert!(stats.gist_spilled);
        assert!(stats.gist_spill_bytes > 0);
        assert_eq!(stats.orbital_disk_bytes, 0);

        // Materializing while gist wells are spilled must fail cleanly rather than returning 0 gist wells.
        let mut spilled_meta = std::mem::zeroed::<NmFrameMeta>();
        assert_eq!(
            nm_session_materialize_head(
                session,
                0,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut spilled_meta,
            ),
            NmStatus::ErrIo
        );

        assert_eq!(nm_session_ensure_gist_resident(session), NmStatus::Ok);
        assert_eq!(nm_session_stats(session, &mut stats), NmStatus::Ok);
        assert!(!stats.gist_spilled);

        // Unstructured prose profiling must NUL-terminate `out_buf` and report len=0.
        let prose = CString::new("Just a short unstructured prose sentence.").unwrap();
        let mut prof_buf = [b'X' as c_char; 16];
        let mut prof_len = 99usize;
        assert_eq!(
            nm_profile_structured_document(
                prose.as_ptr(),
                prof_buf.as_mut_ptr(),
                prof_buf.len(),
                &mut prof_len,
            ),
            NmStatus::Ok
        );
        assert_eq!(prof_len, 0);
        assert_eq!(prof_buf[0], 0);

        // Overflowing config dimensions must return ErrConfig cleanly rather than panicking.
        let mut bad_cfg = cfg;
        bad_cfg.num_global_layers = usize::MAX / 2;
        bad_cfg.num_kv_heads = 4;
        let mut bad_sess: *mut NmSession = ptr::null_mut();
        assert_eq!(
            nm_session_create(&bad_cfg, ptr::null(), &mut bad_sess),
            NmStatus::ErrConfig
        );
        assert!(bad_sess.is_null());

        let mut bytes = 0u64;
        assert_eq!(nm_session_spill_gist(session, &mut bytes), NmStatus::Ok);
        assert!(bytes > 0);

        nm_session_destroy(session);
        let _ = std::fs::remove_file(&spill_path);
        let _ = std::fs::remove_file(&gist_path);
    }
}

extern "C" fn collect_chunks_cb(
    user_ctx: *mut c_void,
    chunk_utf8: *const c_char,
    _chunk_len: usize,
) -> i32 {
    let out = unsafe { &mut *(user_ctx as *mut Vec<String>) };
    let s = unsafe { CStr::from_ptr(chunk_utf8) }
        .to_str()
        .unwrap_or("")
        .to_string();
    out.push(s);
    NmStatus::Ok as i32
}

#[test]
fn c_abi_planar_batch_hybrid_checkpoint_and_document_tools() {
    unsafe {
        let mut cfg = std::mem::zeroed::<NmConfig>();
        assert_eq!(nm_config_default(&mut cfg), NmStatus::Ok);
        cfg.num_global_layers = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 16;
        cfg.rotary_dim = 16;
        cfg.anchor_cap = 4;
        cfg.frame_span = 63;
        cfg.gist_cap = 16;
        cfg.recalled_cap = 16;
        cfg.bridge_cap = 4;
        cfg.window_cap = 12;
        cfg.orbital_residency = 1; // SYSMEM
        cfg.orbital_store_all = true;

        let mut session: *mut NmSession = ptr::null_mut();
        assert_eq!(
            nm_session_create(&cfg, ptr::null(), &mut session),
            NmStatus::Ok
        );

        // Role-tagged assistant turn + passage with dense embedding + summary.
        let asst = CString::new("Assistant plan: deploy Cobalt proxy on port 9443.").unwrap();
        let mut stored = 0usize;
        assert_eq!(
            nm_session_commit_turn_memory_with_role(
                session,
                asst.as_ptr(),
                1, // NM_ROLE_ASSISTANT
                1,
                1,
                ptr::null(),
                0,
                false,
                &mut stored,
            ),
            NmStatus::Ok
        );
        assert_eq!(stored, 1);

        let passage = CString::new("Engineer living in Oaxaca named Clara.").unwrap();
        let emb = [0.0_f32, 1.0, 0.0, 0.0];
        let mut rec_id = 0u64;
        assert_eq!(
            nm_session_commit_passage(
                session,
                passage.as_ptr(),
                ptr::null(),
                10,
                2,
                emb.as_ptr(),
                emb.len(),
                &mut rec_id,
            ),
            NmStatus::Ok
        );
        assert_ne!(rec_id, u64::MAX);

        // Planar batch push across 2 layers x 64 tokens.
        let count = 64usize;
        let l0_k = vec![0.15_f32; count * 16];
        let l1_k = vec![0.25_f32; count * 16];
        let l0_v = vec![0.35_f32; count * 16];
        let l1_v = vec![0.45_f32; count * 16];
        let layer_ks = [l0_k.as_ptr(), l1_k.as_ptr()];
        let layer_vs = [l0_v.as_ptr(), l1_v.as_ptr()];
        let pos: Vec<f32> = (0..count).map(|i| i as f32).collect();
        let toks: Vec<u32> = (0..count).map(|i| 100 + i as u32).collect();
        assert_eq!(
            nm_session_push_token_batch_planar(
                session,
                layer_ks.as_ptr(),
                layer_vs.as_ptr(),
                pos.as_ptr(),
                toks.as_ptr(),
                count,
            ),
            NmStatus::Ok
        );
        assert_eq!(nm_session_flush_bridges(session), NmStatus::Ok);

        // Parallel dense interleaved materialization.
        let max_slots = 64usize;
        let mut out_k0 = vec![0.0_f32; max_slots * 16];
        let mut out_k1 = vec![0.0_f32; max_slots * 16];
        let mut out_v0 = vec![0.0_f32; max_slots * 16];
        let mut out_v1 = vec![0.0_f32; max_slots * 16];
        let out_ks = [out_k0.as_mut_ptr(), out_k1.as_mut_ptr()];
        let out_vs = [out_v0.as_mut_ptr(), out_v1.as_mut_ptr()];
        let mut slots = 0usize;
        assert_eq!(
            nm_session_materialize_layers_dense_interleaved(
                session,
                out_ks.as_ptr(),
                out_vs.as_ptr(),
                max_slots,
                &mut slots,
            ),
            NmStatus::Ok
        );
        assert!(slots > 0 && slots <= max_slots);

        // Save checkpoint & restore cold into a second C session.
        let ckpt = std::env::temp_dir().join(format!("narmer_ffi_ckpt_{}.nms1", std::process::id()));
        let c_ckpt = CString::new(ckpt.to_str().unwrap()).unwrap();
        let mut ckpt_bytes = 0u64;
        assert_eq!(
            nm_session_save_checkpoint(session, c_ckpt.as_ptr(), &mut ckpt_bytes),
            NmStatus::Ok
        );
        assert!(ckpt_bytes > 0);
        nm_session_destroy(session);

        let mut restored: *mut NmSession = ptr::null_mut();
        assert_eq!(
            nm_session_load_checkpoint(c_ckpt.as_ptr(), &cfg, ptr::null(), &mut restored),
            NmStatus::Ok
        );
        assert!(!restored.is_null());

        // Hybrid embedding recall on restored session.
        let q = CString::new("Who visited Mexico?").unwrap();
        let mut prep = NmTurnPrep::default();
        assert_eq!(
            nm_session_begin_turn_with_embedding(
                restored,
                q.as_ptr(),
                emb.as_ptr(),
                emb.len(),
                None,
                ptr::null_mut(),
                &mut prep,
            ),
            NmStatus::Ok
        );
        assert!(prep.recalled_records >= 1);

        // Document breadcrumb chunker & structured table profiler via C ABI.
        let mut tbl = String::from("ID\tTeam\tScore\n");
        for i in 0..20 {
            let team = if i % 2 == 0 { "Alpha" } else { "Beta" };
            tbl.push_str(&format!("P{i}\t{team}\t{}\n", 80 + i));
        }
        let csv = CString::new(tbl).unwrap();
        let mut chunks: Vec<String> = Vec::new();
        assert_eq!(
            nm_chunk_document_with_breadcrumbs(
                csv.as_ptr(),
                64,
                0,
                Some(collect_chunks_cb),
                (&mut chunks as *mut Vec<String>).cast::<c_void>(),
            ),
            NmStatus::Ok
        );
        assert!(!chunks.is_empty());

        let mut prof_buf = vec![0 as c_char; 4096];
        let mut prof_len = 0usize;
        assert_eq!(
            nm_profile_structured_document(
                csv.as_ptr(),
                prof_buf.as_mut_ptr(),
                prof_buf.len(),
                &mut prof_len,
            ),
            NmStatus::Ok
        );
        assert!(prof_len > 0);
        let prof_str = CStr::from_ptr(prof_buf.as_ptr()).to_str().unwrap();
        assert!(prof_str.contains("Score") && prof_str.contains("Rows: 20"));

        nm_session_destroy(restored);
        let _ = std::fs::remove_file(&ckpt);
    }
}

#[test]
fn c_abi_system_overflow_and_tool_directory() {
    let mut cfg = std::mem::MaybeUninit::<NmConfig>::zeroed();
    let mut cfg = unsafe {
        assert_eq!(nm_config_default(cfg.as_mut_ptr()), NmStatus::Ok);
        cfg.assume_init()
    };
    cfg.num_global_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 16;
    cfg.rotary_dim = 8;
    cfg.anchor_cap = 128;
    cfg.gist_cap = 64;
    cfg.recalled_cap = 512;
    cfg.bridge_cap = 96;
    cfg.window_cap = 384;
    cfg.frame_span = 1536;
    cfg.orbital_residency = 1; // sysmem

    unsafe {
        let mut session: *mut NmSession = ptr::null_mut();
        assert_eq!(nm_session_create(&cfg, ptr::null(), &mut session), NmStatus::Ok);
        assert!(!session.is_null());

        let ov = CString::new(
            "# Rules\nNever emit localhost URLs.\n\n<tools>\n\
             {\"type\":\"function\",\"function\":{\"name\":\"comfyui_generate\",\"description\":\"Generate images locally.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\"}}}}}\n\
             </tools>",
        )
        .unwrap();
        let mut stored = 0usize;
        assert_eq!(
            nm_session_commit_system_overflow(session, ov.as_ptr(), 128, &mut stored),
            NmStatus::Ok
        );
        assert!(stored >= 2);

        let tool_name = CString::new("bash").unwrap();
        let tool_json = CString::new(
            "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Run shell commands.\",\"parameters\":{\"type\":\"object\"}}}",
        )
        .unwrap();
        let mut rec_id = u64::MAX;
        assert_eq!(
            nm_session_commit_tool_schema(
                session,
                tool_name.as_ptr(),
                tool_json.as_ptr(),
                256,
                ptr::null(),
                0,
                &mut rec_id,
            ),
            NmStatus::Ok
        );
        assert_ne!(rec_id, u64::MAX);

        let mut dir_buf = vec![0 as c_char; 512];
        let mut dir_len = 0usize;
        assert_eq!(
            nm_session_tool_directory(session, 512, dir_buf.as_mut_ptr(), dir_buf.len(), &mut dir_len),
            NmStatus::Ok
        );
        assert!(dir_len > 0);
        let dir_str = CStr::from_ptr(dir_buf.as_ptr()).to_str().unwrap();
        assert!(dir_str.contains("- comfyui_generate:"));
        assert!(dir_str.contains("- bash:"));

        let q = CString::new("Generate a picture with comfyui").unwrap();
        let mut prep = NmTurnPrep::default();
        assert_eq!(
            nm_session_begin_turn(session, q.as_ptr(), None, ptr::null_mut(), &mut prep),
            NmStatus::Ok
        );
        assert!(prep.recalled_records >= 1);

        nm_session_destroy(session);
    }
}
