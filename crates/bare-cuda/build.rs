use std::collections::BTreeSet;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

/// Every kernel is built for exactly this target: NVIDIA GB10 (DGX Spark), compute
/// capability 12.1 with the architecture-specific feature set ("a"). `prefill_mma.cu`'s
/// block-scaled `mma.sync ... block_scale` paths exist only under
/// `__CUDA_ARCH_FEAT_SM121_ALL` and would compile to `__trap()` on plain `sm_121`, so
/// there is deliberately no fallback target.
const GENCODE: &str = "-gencode=arch=compute_121a,code=sm_121a";

fn cuda_home() -> PathBuf {
    env::var_os("CUDA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
}

fn on_path(name: &Path) -> Option<PathBuf> {
    env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(name))
        .find(|path| {
            path.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
}

fn find_nvcc() -> PathBuf {
    let candidate = cuda_home().join("bin/nvcc");
    if candidate.is_file() {
        return candidate;
    }
    let default_nvcc = Path::new("/usr/local/cuda/bin/nvcc");
    if default_nvcc.is_file() {
        return default_nvcc.to_path_buf();
    }
    on_path(Path::new("nvcc")).unwrap_or_else(|| PathBuf::from("nvcc"))
}

fn track_toolchain(nvcc: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", nvcc.display());
    for key in ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"] {
        println!("cargo:rerun-if-env-changed={key}");
        let flags = env::var_os(key).unwrap_or_default();
        // NVCC depfiles omit options files and compiler overrides. These can
        // be nested, so avoid duplicating NVCC's argument parser. A missing
        // path makes Cargo rerun this script on every such build.
        if ["--options-file", "-optf", "--compiler-bindir", "-ccbin"]
            .iter()
            .any(|option| flags.to_string_lossy().contains(option))
        {
            println!(
                "cargo:rerun-if-changed={}",
                out_dir.join("untracked-nvcc-inputs").display()
            );
        }
    }
    // Even an absolute nvcc uses PATH to select its host preprocessor.
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    let host = env::var_os("NVCC_CCBIN")
        .filter(|s| !s.is_empty())
        .map_or_else(|| PathBuf::from("gcc"), PathBuf::from);
    let host = if host.is_dir() {
        host.join("gcc")
    } else if host.components().count() == 1 {
        on_path(&host).unwrap_or(host)
    } else {
        host
    };
    let bin = nvcc.parent().expect("missing nvcc directory");
    for path in [
        host,
        bin.join("nvcc.profile"),
        bin.join("ptxas"),
        bin.join("../nvvm/bin/cicc"),
        bin.join("../nvvm/libdevice"),
    ] {
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn compile_kernel(
    nvcc: &Path,
    src_rel: &str,
    cubin_name: &str,
    out_dir: &Path,
    inputs: &mut BTreeSet<String>,
) {
    let out = out_dir.join(cubin_name);
    let deps = out.with_extension("d");
    let status = Command::new(nvcc)
        .arg("-cubin")
        .arg(GENCODE)
        .arg("-O3")
        .args(["-MD", "-MT", cubin_name, "-MF"])
        .arg(&deps)
        .arg(src_rel)
        .arg("-o")
        .arg(&out)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "failed to run nvcc ({}): {e}\n\
                 BARE needs CUDA 12.9+ (13.0 recommended; sm_121 first shipped in 12.9) for NVIDIA GB10 sm_121a; \
                 set CUDA_HOME or put nvcc on PATH.",
                nvcc.display()
            )
        });
    if !status.success() {
        panic!(
            "nvcc {GENCODE} failed for {src_rel} ({status}).\n\
             BARE targets only NVIDIA GB10 (sm_121a) and needs CUDA 12.9+ / 13.0 (12.8 and older lack sm_121); \
             there is no sm_121 fallback because the block-scaled MMA kernels require the \
             architecture-specific feature set."
        );
    }

    // NVCC lists one prerequisite per continuation line, including toolkit
    // headers and transitive includes outside the local kernel directory.
    let rule = fs::read_to_string(deps).expect("missing nvcc dependency file");
    let (_, paths) = rule.split_once(':').expect("invalid nvcc dependency rule");
    for path in paths.lines() {
        let path = path.trim_end_matches('\\').trim();
        if !path.is_empty() {
            inputs.insert(path.replace("\\ ", " "));
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=BARE_CUDA_STUBS");
    // Cargo scans directories recursively. Track new and nested CUDA headers
    // too, since include_bytes! only sees the generated cubins.
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CPATH");
    println!("cargo:rerun-if-env-changed=CPLUS_INCLUDE_PATH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = find_nvcc();
    track_toolchain(&nvcc, &out_dir);

    let mut inputs = BTreeSet::new();
    for module in [
        "smoke",
        "inkling2",
        "fp8_dense",
        "prefill_mma",
        "qwen",
        "qwen35",
        "dspark",
        "dflash2",
        "vision",
        "muse_glimmer_vision",
        "qwen4",
        "lora",
        "muse_glimmer",
        "nemochonk",
        "pca_head",
    ] {
        compile_kernel(
            &nvcc,
            &format!("kernels/{module}.cu"),
            &format!("{module}.cubin"),
            &out_dir,
            &mut inputs,
        );
    }
    for input in inputs {
        println!("cargo:rerun-if-changed={input}");
    }

    // Headless CI (no GPU driver installed): link against the toolkit's libcuda.so stub.
    // The resulting binaries build and link but need a real driver to run.
    if env::var("BARE_CUDA_STUBS").is_ok_and(|v| v == "1") {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_home().join("lib64/stubs").display()
        );
        println!("cargo:rustc-link-search=native=/usr/local/cuda/targets/sbsa-linux/lib/stubs");
    }
    println!("cargo:rustc-link-search=native=/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-lib=cuda");
}
