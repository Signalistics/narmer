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

        assert_eq!(nm_session_ensure_gist_resident(session), NmStatus::Ok);
        assert_eq!(nm_session_stats(session, &mut stats), NmStatus::Ok);
        assert!(!stats.gist_spilled);

        let mut bytes = 0u64;
        assert_eq!(nm_session_spill_gist(session, &mut bytes), NmStatus::Ok);
        assert!(bytes > 0);

        nm_session_destroy(session);
        let _ = std::fs::remove_file(&spill_path);
        let _ = std::fs::remove_file(&gist_path);
    }
}
