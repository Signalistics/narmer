use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../kernels/narmer_common.h");
    println!("cargo:rerun-if-changed=../../kernels/narmer_field.hip");
    println!("cargo:rerun-if-changed=../../kernels/narmer_field.cu");

    if env::var("CARGO_FEATURE_ROCM").is_ok() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let hip_src = manifest_dir.join("../../kernels/narmer_field.hip");
        let arch = env::var("NARMER_HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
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
    }

    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let cu_src = manifest_dir.join("../../kernels/narmer_field.cu");
        let arch = env::var("NARMER_CUDA_ARCH").unwrap_or_else(|_| "sm_121".to_string());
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
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=static=narmer_cuda");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
