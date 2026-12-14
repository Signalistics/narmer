use std::env;
use std::path::PathBuf;
use std::process::Command;

fn detect_local_rocm_arch() -> Option<String> {
    for bin in [
        "amdgpu-arch",
        "/opt/rocm/bin/amdgpu-arch",
        "/opt/rocm/lib/llvm/bin/amdgpu-arch",
    ] {
        if let Ok(output) = Command::new(bin).output()
            && output.status.success()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(arch) = stdout
                .lines()
                .map(str::trim)
                .find(|s| s.starts_with("gfx") && !s.contains('-'))
            {
                return Some(arch.to_string());
            }
        }
    }
    let output = Command::new("rocminfo").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Name:") {
            let name = rest.trim();
            if name.starts_with("gfx") && !name.contains('-') && name.len() >= 6 {
                return Some(name.to_string());
            }
        }
    }
    None
}

fn detect_local_cuda_arch() -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().next()?.trim();
    let mut parts = line.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some(format!("sm_{major}{minor}"))
}

fn main() {
    println!("cargo:rerun-if-changed=../../kernels/narmer_common.h");
    println!("cargo:rerun-if-changed=../../kernels/narmer_field.hip");
    println!("cargo:rerun-if-changed=../../kernels/narmer_field.cu");
    println!("cargo:rerun-if-env-changed=NARMER_HIP_ARCH");
    println!("cargo:rerun-if-env-changed=NARMER_CUDA_ARCH");

    if env::var("CARGO_FEATURE_ROCM").is_ok() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let hip_src = manifest_dir.join("../../kernels/narmer_field.hip");
        let arch = env::var("NARMER_HIP_ARCH")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(detect_local_rocm_arch)
            .unwrap_or_else(|| "gfx1201".to_string());
        let obj = out_dir.join("narmer_field_hip.o");
        let lib = out_dir.join("libnarmer_hip.a");

        let status = Command::new("hipcc")
            .args([
                &format!("--offload-arch={arch}"),
                "-O3",
                "-fPIC",
                "-c",
                hip_src.to_str().expect("utf8 path"),
                "-o",
                obj.to_str().expect("utf8 path"),
            ])
            .status()
            .expect("failed to execute hipcc (required for --features rocm)");
        assert!(status.success(), "hipcc compilation failed");

        let ar_status = Command::new("ar")
            .args([
                "rcs",
                lib.to_str().expect("utf8 path"),
                obj.to_str().expect("utf8 path"),
            ])
            .status()
            .expect("failed to execute ar");
        assert!(ar_status.success(), "ar archive failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native=/opt/rocm/lib");
        println!("cargo:rustc-link-lib=static=narmer_hip");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let cu_src = manifest_dir.join("../../kernels/narmer_field.cu");
        let arch = env::var("NARMER_CUDA_ARCH")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(detect_local_cuda_arch)
            .unwrap_or_else(|| "sm_121".to_string());

        if cfg!(target_os = "windows") {
            let obj = out_dir.join("narmer_field_cuda.obj");
            let lib = out_dir.join("narmer_cuda.lib");
            let status = Command::new("nvcc")
                .args([
                    &format!("-arch={arch}"),
                    "-O3",
                    "-Xcompiler",
                    "/MD",
                    "-c",
                    cu_src.to_str().expect("utf8 path"),
                    "-o",
                    obj.to_str().expect("utf8 path"),
                ])
                .status()
                .expect("failed to execute nvcc (required for --features cuda)");
            assert!(status.success(), "nvcc compilation failed");

            let lib_status = Command::new("lib")
                .args([
                    "/NOLOGO",
                    &format!("/OUT:{}", lib.to_str().expect("utf8 path")),
                    obj.to_str().expect("utf8 path"),
                ])
                .status()
                .expect("failed to execute MSVC lib.exe");
            assert!(lib_status.success(), "lib.exe archive failed");

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            if let Ok(cuda_path) = env::var("CUDA_PATH") {
                println!("cargo:rustc-link-search=native={cuda_path}\\lib\\x64");
            }
            println!("cargo:rustc-link-lib=static=narmer_cuda");
            println!("cargo:rustc-link-lib=dylib=cudart");
        } else {
            let obj = out_dir.join("narmer_field_cuda.o");
            let lib = out_dir.join("libnarmer_cuda.a");

            let status = Command::new("nvcc")
                .args([
                    &format!("-arch={arch}"),
                    "-O3",
                    "-Xcompiler",
                    "-fPIC",
                    "-c",
                    cu_src.to_str().expect("utf8 path"),
                    "-o",
                    obj.to_str().expect("utf8 path"),
                ])
                .status()
                .expect("failed to execute nvcc (required for --features cuda)");
            assert!(status.success(), "nvcc compilation failed");

            let ar_status = Command::new("ar")
                .args([
                    "rcs",
                    lib.to_str().expect("utf8 path"),
                    obj.to_str().expect("utf8 path"),
                ])
                .status()
                .expect("failed to execute ar");
            assert!(ar_status.success(), "ar archive failed");

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            if let Ok(cuda_path) = env::var("CUDA_PATH") {
                println!("cargo:rustc-link-search=native={cuda_path}/lib64");
            }
            println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
            println!("cargo:rustc-link-lib=static=narmer_cuda");
            println!("cargo:rustc-link-lib=dylib=cudart");
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
    }
}
