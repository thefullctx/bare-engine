use std::{
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::Command,
};

use bare_model::{qwen35::MTP_FILE, ModelKind};

const INDEX: &str = "model.safetensors.index.json";
const MUSE_ASSISTANT_REPO: &str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
const MUSE_ASSISTANT_NAME: &str = "Muse-Glimmer-1.5-30B-NVFP4-assistant";

/// Cheap on-disk validation of a Muse Glimmer DFlash-2 assistant: the archive
/// config must carry `dflash_config` and at least one shard must exist.
pub(super) fn is_muse_assistant_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("model.safetensors").is_file() || dir.join(INDEX).is_file())
        && fs::read_to_string(dir.join("config.json"))
            .is_ok_and(|s| s.contains("dflash_config"))
}

/// Resolve `--drafter dflash2` without a network round trip. Local siblings
/// win over the HF cache so an offline, already-downloaded assistant is found
/// immediately (the production layout is `<target>-assistant`).
pub(super) fn muse_assistant_dir(target: &Path) -> Option<PathBuf> {
    for var in ["BARE_MUSE_GLIMMER_ASSISTANT", "MUSE_GLIMMER_ASSISTANT"] {
        if let Some(path) = env::var_os(var)
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty() && is_muse_assistant_dir(p))
        {
            return Some(path);
        }
    }
    let parent = target.parent();
    let mut candidates = Vec::new();
    if let Some(parent) = parent {
        candidates.push(parent.join(MUSE_ASSISTANT_NAME));
        if let Some(name) = target.file_name() {
            candidates.push(parent.join(format!("{}-assistant", name.to_string_lossy())));
        }
    }
    candidates.push(PathBuf::from(format!("{}-assistant", target.display())));
    for path in candidates {
        if is_muse_assistant_dir(&path) {
            return Some(path.canonicalize().unwrap_or(path));
        }
    }
    let slug = MUSE_ASSISTANT_REPO.replace('/', "--");
    let repo = hf_hub_dir().join(format!("models--{slug}"));
    for dir in snapshots(&repo).into_iter().rev() {
        if is_muse_assistant_dir(&dir) {
            return Some(dir);
        }
    }
    let flat = home_dir().join(".cache/bare/models").join(&slug);
    is_muse_assistant_dir(&flat).then_some(flat)
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| ".".into())
}

pub(super) fn hf_hub_dir() -> PathBuf {
    env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::var_os("HF_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| home_dir().join(".cache/huggingface"))
                .join("hub")
        })
}

fn index_shards(dir: &Path, text_only: bool) -> Option<Vec<String>> {
    let text = fs::read_to_string(dir.join(INDEX)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let mut shards: Vec<String> = v
        .get("weight_map")?
        .as_object()?
        .iter()
        .filter(|(k, _)| !text_only || bare_model::qwen35::is_text_tensor(k))
        .map(|(_, f)| {
            let name = f.as_str()?;
            bare_model::qwen35::is_relative_shard_path(name).then(|| name.to_owned())
        })
        .collect::<Option<_>>()?;
    shards.sort();
    shards.dedup();
    (!shards.is_empty()).then_some(shards)
}

fn target_files(dir: &Path, kind: ModelKind, need_spec: bool) -> Result<Vec<String>, String> {
    let mut files = vec!["config.json".into()];
    if kind == ModelKind::Qwen4Moe {
        files.push("generation_config.json".into());
        if let Some(json) = ["tokenizer-compat/tokenizer.json", "tokenizer.json"]
            .into_iter()
            .find(|name| dir.join(name).is_file())
        {
            files.push(json.into());
        } else {
            files.push("tiktoken.model".into());
            files.push("tokenizer_config.json".into());
        }
    } else {
        files.push("tokenizer.json".into());
    }
    // Only skip the sidecar if the runtime accepts the embedded declarations.
    let embedded_quant = kind == ModelKind::Qwen4Moe
        && !dir.join("hf_quant_config.json").is_file()
        && bare_model::Qwen4Config::from_dir(dir).is_ok();
    if kind != ModelKind::Qwen35 && !embedded_quant {
        files.push("hf_quant_config.json".into());
    }
    match kind {
        ModelKind::MuseGlimmer => {
            files.push("generation_config.json".into());
            files.push(INDEX.into());
            files.extend(bare_model::MuseGlimmerConfig::text_shards(dir)?);
        }
        ModelKind::Qwen3Moe | ModelKind::Qwen4Moe | ModelKind::Qwen35 => {
            files.push(INDEX.into());
            if kind == ModelKind::Qwen35 {
                files.push("chat_template.jinja".into());
            }
            files.extend(
                index_shards(dir, kind == ModelKind::Qwen35)
                    .ok_or_else(|| format!("{INDEX} has no valid shards"))?,
            );
        }
        ModelKind::Inkling => {
            files.push("model-00001-of-00001.safetensors".into());
            if need_spec {
                files.push("mtp.safetensors".into());
            }
        }
        ModelKind::NemoChonk => {
            return Err("NemoChonk engine not yet wired".into());
        }
    }
    Ok(files)
}

fn cached_target(dir: &Path, need_spec: bool) -> Option<ModelKind> {
    let kind = ModelKind::detect(dir).ok()?;
    target_files(dir, kind, need_spec)
        .ok()?
        .iter()
        .all(|f| {
            dir.join(f).is_file()
                || (matches!(kind, ModelKind::Qwen3Moe | ModelKind::Inkling)
                    && f == "tokenizer.json"
                    && ["tokenizer.json", "tiktoken.model", "tokenizer-compat/tokenizer.json"]
                        .iter().any(|name| dir.join(name).is_file()))
        })
        .then_some(kind)
}

#[test]
fn muse_glimmer_cache_files() {
    let dir = std::env::temp_dir().join(format!("muse-cache-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), r#"{"model_type":"muse_glimmer"}"#).unwrap();
    fs::write(dir.join(INDEX), r#"{"weight_map":{"lm_head.weight":"text.safetensors","model.vision_tower.x":"vision.safetensors"}}"#).unwrap();
    for file in ["tokenizer.json", "generation_config.json", "hf_quant_config.json"] {
        fs::write(dir.join(file), "{}").unwrap();
    }
    assert_eq!(cached_target(&dir, false), None);
    fs::write(dir.join("text.safetensors"), "text").unwrap();
    assert_eq!(cached_target(&dir, false), Some(ModelKind::MuseGlimmer));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn muse_assistant_discovers_sibling_without_download() {
    env::remove_var("BARE_MUSE_GLIMMER_ASSISTANT");
    env::remove_var("MUSE_GLIMMER_ASSISTANT");
    let root = std::env::temp_dir().join(format!("muse-assistant-{}", std::process::id()));
    let target = root.join("Muse-Glimmer-1.5-30B-NVFP4");
    let assistant = root.join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
    fs::create_dir_all(&target).unwrap();
    fs::create_dir_all(&assistant).unwrap();
    fs::write(
        assistant.join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16}}"#,
    )
    .unwrap();
    fs::write(assistant.join("model.safetensors"), "stub").unwrap();
    assert!(is_muse_assistant_dir(&assistant));
    assert_eq!(
        muse_assistant_dir(&target),
        Some(assistant.canonicalize().unwrap())
    );
    // `<target>-assistant` also resolves when the sibling name differs.
    let other = root.join("other");
    let renamed = other.join("target");
    fs::create_dir_all(&renamed).unwrap();
    let suffix = other.join("target-assistant");
    fs::create_dir_all(&suffix).unwrap();
    fs::write(
        suffix.join("config.json"),
        r#"{"dflash_config":{"block_size":16}}"#,
    )
    .unwrap();
    fs::write(suffix.join("model.safetensors"), "stub").unwrap();
    assert_eq!(
        muse_assistant_dir(&renamed),
        Some(suffix.canonicalize().unwrap())
    );
    fs::remove_dir_all(root).unwrap();
}

fn ready(dir: &Path, need_spec: bool, mtp: bool) -> bool {
    cached_target(dir, need_spec)
        .is_some_and(|kind| !mtp || kind != ModelKind::Qwen35 || dir.join(MTP_FILE).is_file())
}

fn offline() -> bool {
    env::var("HF_HUB_OFFLINE")
        .is_ok_and(|v| matches!(v.to_ascii_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE"))
}

fn curl() -> Command {
    let mut cmd = Command::new("curl");
    cmd.arg("-fL");
    if let Some(token) = env::var("HF_TOKEN").ok().filter(|s| !s.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
    }
    cmd
}

// LoRA adapters still use the flat cache; model snapshots supply their pinned revision.
pub(super) fn download_hf_file(spec: &str, dir: &Path, name: &str) -> Result<(), String> {
    let dst = dir.join(name);
    if dst.is_file() {
        return Ok(());
    }
    let part = dir.join(format!("{name}.part"));
    download(spec, "main", name, &part)?;
    fs::rename(&part, &dst).map_err(|e| format!("failed to finalize {}: {e}", dst.display()))
}

fn download(spec: &str, revision: &str, name: &str, part: &Path) -> Result<(), String> {
    let url = format!("https://huggingface.co/{spec}/resolve/{revision}/{name}");
    eprintln!("Downloading {url} -> {}", part.display());
    let status = curl()
        .args(["--progress-bar", "--retry", "5", "--retry-all-errors", "--retry-delay", "2", "-C", "-", "-o"])
        .arg(part)
        .arg(&url)
        .status()
        .map_err(|e| format!("failed to invoke curl for {url}: {e}"))?;
    if !status.success() {
        return Err(format!("curl download failed for {url} (exit {status})"));
    }
    Ok(())
}

fn commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn remote_main(spec: &str) -> Result<String, String> {
    if offline() {
        return Err(format!("no cached revision for {spec} (HF_HUB_OFFLINE)"));
    }
    let url = format!("https://huggingface.co/api/models/{spec}/revision/main");
    let out = curl()
        .args(["-sS", &url])
        .output()
        .map_err(|e| format!("{url}: {e}"))?;
    if !out.status.success() {
        return Err(format!("failed to resolve {url} ({})", out.status));
    }
    let info: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("{url}: {e}"))?;
    info["sha"]
        .as_str()
        .filter(|s| commit_sha(s))
        .map(str::to_owned)
        .ok_or_else(|| format!("no commit SHA in {url}"))
}

/// Never put revision-bound files or resumable transfers in the old flat cache.
struct Snapshot<'a> {
    spec: &'a str,
    revision: &'a str,
    hub: PathBuf,
    dir: PathBuf,
    parts: PathBuf,
}

impl<'a> Snapshot<'a> {
    fn new(spec: &'a str, revision: &'a str, bare: &Path, repo: &Path) -> Self {
        Self {
            spec,
            revision,
            dir: bare.join("snapshots").join(revision),
            hub: repo.join("snapshots").join(revision),
            parts: bare.join("partial").join(revision),
        }
    }

    fn file(&self, name: &str) -> Result<(), String> {
        let dst = self.dir.join(name);
        if dst.is_file() {
            return Ok(());
        }
        let src = self.hub.join(name);
        let part = self.parts.join(name);
        for path in [&dst, &part] {
            fs::create_dir_all(path.parent().unwrap())
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        if src.is_file() {
            // Hub snapshots often symlink into ../../blobs. Link the blob itself.
            let blob = src
                .canonicalize()
                .map_err(|e| format!("{}: {e}", src.display()))?;
            if fs::hard_link(&blob, &dst).is_ok() {
                return Ok(());
            }
            fs::copy(blob, &part).map_err(|e| format!("{}: {e}", src.display()))?;
        } else {
            if offline() {
                return Err(format!("missing {} (HF_HUB_OFFLINE)", src.display()));
            }
            download(self.spec, self.revision, name, &part)?;
        }
        fs::rename(&part, &dst).map_err(|e| format!("failed to finalize {}: {e}", dst.display()))
    }

    fn target(&self, need_spec: bool) -> Result<ModelKind, String> {
        self.file("config.json")?;
        let kind = ModelKind::detect(&self.dir)?;
        if kind != ModelKind::Inkling {
            self.file(INDEX)?;
        }
        // Historical downloads include this file; a pre-existing HF target
        // can run without it.
        if kind == ModelKind::Qwen3Moe && cached_target(&self.hub, need_spec).is_none() {
            self.file("tokenizer_config.json")?;
        }
        for file in target_files(&self.dir, kind, need_spec)? {
            self.file(&file)?;
        }
        Ok(kind)
    }
}

fn same_file(left: &Path, right: &Path) -> io::Result<bool> {
    let mut a = fs::File::open(left)?;
    let mut b = fs::File::open(right)?;
    let mut remaining = a.metadata()?.len();
    if remaining != b.metadata()?.len() {
        return Ok(false);
    }
    let (mut x, mut y) = (vec![0; 128 * 1024], vec![0; 128 * 1024]);
    while remaining > 0 {
        let n = remaining.min(x.len() as u64) as usize;
        a.read_exact(&mut x[..n])?;
        b.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
        remaining -= n as u64;
    }
    Ok(true)
}

fn matches_legacy(legacy: &Path, snapshot: &Path, files: &[String]) -> bool {
    files
        .iter()
        .all(|f| same_file(&legacy.join(f), &snapshot.join(f)).unwrap_or(false))
}

fn snapshots(repo: &Path) -> Vec<PathBuf> {
    let root = repo.join("snapshots");
    let mut dirs: Vec<_> = fs::read_dir(&root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    if let Ok(revision) = fs::read_to_string(repo.join("refs/main")) {
        let main = root.join(revision.trim());
        if let Some(i) = dirs.iter().position(|dir| *dir == main) {
            dirs.swap(0, i);
        }
    }
    dirs
}

fn read_pin(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(s) if commit_sha(s.trim()) => Ok(Some(s.trim().to_owned())),
        Ok(_) => Err(format!("invalid cached revision in {}", path.display())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn write_pin(path: &Path, revision: &str) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, revision)
        .and_then(|()| fs::rename(tmp, path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn snapshot_revision(dir: &Path) -> Result<String, String> {
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| commit_sha(s))
        .map(str::to_owned)
        .ok_or_else(|| {
            format!(
                "cannot resolve {}: snapshot has no commit SHA",
                dir.join(MTP_FILE).display()
            )
        })
}

// Called with the per-repo lock held. A pending revision names the transfer
// to resume; only the verified pin is visible to ordinary target lookups.
fn upgrade_legacy_mtp(
    spec: &str,
    bare: &Path,
    repo: &Path,
    pin: &Path,
    files: &[String],
) -> Result<PathBuf, String> {
    let pending = bare.join(".bare-pending-revision");
    let mut matched_locally = false;
    let revision = if let Some(rev) = read_pin(&pending)? {
        rev
    } else {
        let mut dirs = snapshots(repo);
        dirs.sort_by_key(|dir| !dir.join(MTP_FILE).is_file());
        let rev = if let Some(dir) = dirs.iter().find(|p| matches_legacy(bare, p, files)) {
            matched_locally = true;
            snapshot_revision(dir)?
        } else if offline() {
            return Err(format!(
                "no cached snapshot matches legacy target {} (HF_HUB_OFFLINE)",
                bare.display()
            ));
        } else {
            remote_main(spec)?
        };
        write_pin(&pending, &rev)?;
        rev
    };

    let snapshot = Snapshot::new(spec, &revision, bare, repo);
    for file in files {
        snapshot.file(file)?;
        if !matched_locally
            && !same_file(&bare.join(file), &snapshot.dir.join(file))
                .map_err(|e| format!("comparing {file} against {spec}@{revision}: {e}"))?
        {
            fs::remove_file(&pending).map_err(|e| format!("{}: {e}", pending.display()))?;
            return Err(format!("legacy target {} differs from {spec}@{revision}; pass an explicit matching snapshot", bare.display()));
        }
    }
    fs::rename(&pending, pin).map_err(|e| format!("{}: {e}", pin.display()))?;
    snapshot.file(MTP_FILE)?;
    Ok(snapshot.dir)
}

pub(super) fn resolve_model_dir(spec: &str, need_spec: bool, mtp: bool) -> Result<PathBuf, String> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_owned());
    }
    if spec.starts_with(['/', '.']) || spec.matches('/').count() != 1 {
        return Err(format!("model directory not found: {spec}"));
    }

    let slug = spec.replace('/', "--");
    let bare = home_dir().join(".cache/bare/models").join(&slug);
    let repo = hf_hub_dir().join(format!("models--{slug}"));
    let pin = bare.join(".bare-revision");
    let managed = bare.join("snapshots");
    let existing_pin = read_pin(&pin)?;
    if let Some(rev) = &existing_pin {
        let dir = managed.join(rev);
        if ready(&dir, need_spec, mtp) {
            return Ok(dir);
        }
    }

    let mut candidate = None;
    let mut legacy_check = None;
    if existing_pin.is_none() {
        if let Some(kind) = cached_target(&bare, need_spec) {
            if !mtp || kind != ModelKind::Qwen35 {
                return Ok(bare);
            }
            legacy_check = Some(target_files(&bare, kind, need_spec)?);
        } else {
            candidate = snapshots(&repo)
                .into_iter()
                .find(|p| cached_target(p, need_spec).is_some());
            if let Some(dir) = candidate.as_ref().filter(|p| ready(p, need_spec, mtp)) {
                return Ok(dir.to_owned());
            }
        }
    }

    // Serialize the initial revision choice, partial-file resumes and atomic
    // publication. A terminated process releases the OS lock automatically.
    fs::create_dir_all(&bare).map_err(|e| format!("{}: {e}", bare.display()))?;
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(bare.join(".bare-lock"))
        .map_err(|e| format!("{}: {e}", bare.display()))?;
    lock.lock()
        .map_err(|e| format!("locking {}: {e}", bare.display()))?;

    let revision = if let Some(rev) = read_pin(&pin)? {
        rev
    } else if let Some(files) = legacy_check {
        return upgrade_legacy_mtp(spec, &bare, &repo, &pin, &files);
    } else {
        let rev = match candidate {
            Some(dir) => snapshot_revision(&dir)?,
            None => remote_main(spec)?,
        };
        write_pin(&pin, &rev)?;
        rev
    };

    let snapshot = Snapshot::new(spec, &revision, &bare, &repo);
    let kind = snapshot.target(need_spec)?;
    if mtp && kind == ModelKind::Qwen35 {
        snapshot.file(MTP_FILE)?;
    }
    Ok(snapshot.dir)
}
