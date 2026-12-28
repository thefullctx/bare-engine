//! Tests of the Muse Glimmer routes. The ignored ones run the real 30B checkpoint.
use super::*;

struct TestDir(PathBuf);

impl TestDir {
    fn new(prefix: &str) -> Self {
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        for i in 0..1024 {
            let path = std::env::temp_dir().join(format!("{prefix}-{}-{i}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create {}: {e}", path.display()),
            }
        }
        panic!("no free test directory for {prefix}")
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn wide_trees_report_accepted_tokens_per_round() {
    let mut stats = draft_stats(63 * 10, 24, 10);
    assert_eq!((stats.mean_k, stats.accepted_per_round), (Some(63.), Some(2.4)));
    let line = draft_line(&stats).unwrap();
    assert_eq!(line, "DFlash-2   : 3.8% of drafts accepted, 63.0 per round, 2.40 accepted/round");
    stats.accepted_per_round = None;
    assert_eq!(draft_line(&stats).unwrap(), "DFlash-2   : 3.8% of drafts accepted, 63.0 per round");
    // Every proposal rejected is zero; no round at all is unknown.
    assert_eq!(draft_stats(63, 0, 1).accepted_per_round, Some(0.));
    let none = draft_stats(0, 0, 0);
    assert_eq!((none.accept_rate_pct, none.mean_k, none.accepted_per_round), (None, None, None));
    assert!(draft_line(&none).is_none());
}

#[test]
fn muse_adapter_flags() {
    use crate::{chat_cli, is_local_engine_flag, run_bench, run_inference, run_inspect, run_serve};

    assert!(is_local_engine_flag("--adapter"));
    let mut engine = crate::EngineOptions::default();
    let args = ["--adapter".into(), "my edit.safetensors".into()];
    let mut i = 0;
    assert!(engine.parse_flag(&args, &mut i).unwrap());
    assert_eq!(i, 1);
    assert_eq!(
        engine.muse.adapter.as_deref(),
        Some(Path::new("my edit.safetensors"))
    );
    assert!(chat_cli::run(&args).unwrap_err().contains("standalone"));
    assert!(run_bench(&args).unwrap_err().contains("Live-server"));

    let fixture = TestDir::new("muse-flags");
    let dir = &fixture.0;
    let config = dir.join("config.json");
    let model = dir.to_str().unwrap();
    let missing = dir.join("missing.safetensors");
    let edit = missing.to_str().unwrap();
    let routes = [
        run_inspect,
        run_inference,
        run_bench,
        chat_cli::run,
        run_serve,
    ];
    for route in routes {
        let error = |args: &[&str]| {
            route(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap_err()
        };
        for invalid in [
            &["--adapter"][..],
            &["--adapter", ""],
            &["--adapter", "--mode", "fast"],
            &["--adapter", "-h"],
            &["--adapter", edit, "--adapter", edit],
        ] {
            assert!(error(invalid).contains("--adapter"));
        }
        std::fs::write(&config, r#"{"model_type":"qwen3_5"}"#).unwrap();
        let err = error(&[model, "--adapter", edit]);
        assert!(
            err.contains("--adapter") && err.contains("Muse Glimmer"),
            "{err}"
        );
        std::fs::write(&config, r#"{"model_type":"muse_glimmer"}"#).unwrap();
        for lora in [
            &["--lora", "unused"][..],
            &["--default-lora", "unused"],
            &["--lora-scale", "1.5"],
            &["--lora-merge"],
        ] {
            let err = error(&[&[model, "--adapter", edit][..], lora].concat());
            assert_eq!(err, format!("Muse Glimmer does not support {}", lora[0]));
        }
        let err = error(&["--adapter", edit, model]);
        assert!(err.contains(edit), "{err}");
    }
}

#[test]
fn muse_adapter_execution() {
    let options = MuseOptions {
        adapter: Some("private/edit.safetensors".into()),
        ..Default::default()
    };
    let mut id = [0; 32];
    id[..6].copy_from_slice(&[0xd7, 0xda, 0x0a, 0xb5, 0xa3, 0xbc]);
    let label = options.execution_label(Some(id));
    assert!(label.contains("adapter=d7da0ab5a3bc"));
    assert!(!label.contains("safetensors"));
    assert_eq!(
        options.execution_label(None),
        "mode=exact; dense=nvfp4; reordered-ops=none"
    );
    let report = with_execution("BARE_BENCH_JSON {}\n".into(), &label, ExecMode::Exact);
    let value: Value =
        serde_json::from_str(report.strip_prefix("BARE_BENCH_JSON ").unwrap()).unwrap();
    assert_eq!(value["execution"]["label"], label);
}

#[test]
#[ignore = "requires MUSE_GLIMMER_DIR tokenizer"]
fn muse_glimmer_default_chat_request() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let tok = tokenizer(Path::new(&dir)).unwrap();
    let mut p = prompt("Hello".into(), true, None, None, 128);
    // Both interactive chat and HTTP enable this server-side option by default.
    p.refusal_guard = true;
    let request_ids = |p: &GenerateParams, capacity| {
        request_prompt(&tok, p, None, capacity, &load_image).map(|prompt| prompt.ids)
    };
    let ids = request_ids(&p, DEFAULT_CONTEXT).unwrap();
    assert_eq!(ids.first(), Some(&200000));
    assert!(tok.decode(&ids, false).unwrap().contains("Current date: "));
    assert!(request_ids(&p, ids.len() - 1).is_err());
    p.reasoning_effort = 0.;
    assert!(request_ids(&p, DEFAULT_CONTEXT).is_err());
    p.reasoning_effort = 0.2;
    let nameless = json!({"type":"function"});
    p.tools = Some(vec![nameless]);
    assert!(request_ids(&p, DEFAULT_CONTEXT).is_err());
    p.tools = Some(vec![json!({"type":"function","function":{"name":"lookup","parameters":{}}})]);
    let with_tools = request_ids(&p, DEFAULT_CONTEXT).unwrap();
    assert!(tok.decode(&with_tools, false).unwrap().contains(r#"{"name": "lookup""#));
    p.tool_choice = Some(json!({"type":"function","function":{"name":"other"}}));
    assert!(request_ids(&p, DEFAULT_CONTEXT).is_err());
    p.tool_choice = Some(json!("none"));
    let without = request_ids(&p, DEFAULT_CONTEXT).unwrap();
    assert!(!tok.decode(&without, false).unwrap().contains("lookup"));
    p.tools = None;
    p.tool_choice = Some(json!("required"));
    assert!(request_ids(&p, DEFAULT_CONTEXT).is_err());
    p.tool_choice = None;
    p.image_urls = vec!["https://example.com/a.png".into()];
    assert!(request_ids(&p, DEFAULT_CONTEXT).unwrap_err().contains("data URI"));
}

#[test]
fn muse_glimmer_prefill_chunk_env_is_clamped() {
    assert_eq!(clamp_prefill_chunk(1), 32);
    assert_eq!(clamp_prefill_chunk(31), 32);
    assert_eq!(clamp_prefill_chunk(1024), 1024);
    assert_eq!(clamp_prefill_chunk(4096), 4096);
    assert_eq!(clamp_prefill_chunk(999_999), 4096);
    for (value, chunk) in [("1024", Some(1024)), (" 1 ", Some(32)), ("", None), ("auto", None)] {
        assert_eq!(parse_prefill_chunk(value), chunk);
    }
    let options = MuseOptions {
        prefill_chunk: clamp_prefill_chunk(2),
        ..Default::default()
    };
    assert_eq!(options.prefill_chunk, 32);
    assert!(options.validate().is_ok());
    for (slots, ok) in [(Some(0), false), (Some(1), true), (Some(4), true), (None, true)] {
        let options = MuseOptions { prefix_slots: slots, ..Default::default() };
        assert_eq!(options.validate().is_ok(), ok);
    }
    let fast = MuseOptions {
        exec_mode: ExecMode::Fast,
        ..Default::default()
    };
    assert_eq!(fast.execution_label(None), "mode=fast; dense=nvfp4; reordered-ops=muse_w4a16_mma,muse_nvfp4_mlp_mma,muse_flash_prefill");
}

#[test]
fn muse_glimmer_bench_json_reports_execution_mode() {
    let report = "Output Hash: abc\nBARE_BENCH_JSON {\"output_hash\":\"abc\"}\n";
    let patched = with_execution(report.to_owned(), "mode=exact; dense=nvfp4; reordered-ops=none", ExecMode::Exact);
    let line = patched.lines().find(|l| l.starts_with("BARE_BENCH_JSON ")).unwrap();
    let v: serde_json::Value = serde_json::from_str(line["BARE_BENCH_JSON ".len()..].trim()).unwrap();
    assert_eq!(v["execution_mode"], "exact");
    assert_eq!(v["execution"]["mode"], "exact");
    assert_eq!(v["execution"]["dense"], "nvfp4");
    assert_eq!(v["execution"]["reordered_ops"].as_array().unwrap().len(), 0);
    assert_eq!(v["output_hash"], "abc");
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_serving_reports_drafts_per_request() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let draft = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let steps = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let observed = steps.clone();
    let _subscription = startup::observe(
        false,
        |n| n.to_string(),
        move |event| {
            if let Event::Step(step) = event {
                observed.borrow_mut().push(step);
            }
        },
    );
    let options = MuseOptions {
        context: Some(64),
        ..Default::default()
    };
    let mut backend = Backend::load(
        Path::new(&dir),
        String::new(),
        options,
        Some((PathBuf::from(&draft), 4)),
    )
    .unwrap();
    let mut prompt = vec![954, 7963, 323, 11698, 373];
    let mut p = GenerateParams {
        prompt_ids: Some(prompt.clone()),
        max_tokens: 16,
        ..Default::default()
    };
    let (gen, stats) = backend
        .generate(&p, None, &SamplingParams::default(), &|| false, &mut |_| true)
        .unwrap();
    let (proposed, accepted) = backend.engine.dflash2_counts();
    assert!(accepted > 0);
    assert_eq!(
        stats.accept_rate_pct,
        Some(100. * accepted as f64 / proposed as f64)
    );
    assert!(matches!(stats.mean_k, Some(k) if k > 0. && k <= 4.));
    let rounds = backend.engine.dflash2_rounds();
    assert_eq!(stats.accepted_per_round, Some(accepted as f64 / rounds as f64));
    assert_eq!(
        *steps.borrow(),
        [Step::Plan, Step::Weights, Step::Dflash, Step::Cache]
    );
    prompt.extend_from_slice(&gen.token_ids);
    p.prompt_ids = Some(prompt);
    p.max_tokens = 2;
    let (_, next) = backend
        .generate(&p, None, &SamplingParams::default(), &|| false, &mut |_| true)
        .unwrap();
    assert!(next.cached_tokens > 0);
    assert_eq!((next.accept_rate_pct, next.mean_k, next.accepted_per_round), (None, None, None));
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_cancel_prefill() {
    cancel_prefill(None);
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR, MUSE_GLIMMER_ASSISTANT and MUSE_GLIMMER_ADAPTER"]
fn muse_adapter_resume() {
    let adapter = PathBuf::from(std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap());
    cancel_prefill(Some(adapter.clone()));

    let ssd = TestDir::new("muse-adapter");
    let options = |adapter| MuseOptions {
        ssd_cache: Some(SsdCacheConfig::new(&ssd.0, 1 << 30)),
        ..resume_options(adapter)
    };
    let mut p = GenerateParams {
        prompt_ids: Some((0..257).map(|i| 43 + 131 * i).collect()),
        max_tokens: 8,
        ..Default::default()
    };
    let mut backend = load(true, options(Some(adapter.clone())));
    assert!(backend.execution_label().contains("adapter=d7da0ab5a3bc"));
    let first = turn(&mut backend, &p);
    assert!(backend.after_turn());
    drop(backend);
    let prompt = p.prompt_ids.as_mut().unwrap();
    prompt.extend(first.ids);
    prompt.push(42);
    let base = turn(&mut load(true, options(None)), &p);
    assert!(!base.stats.ssd_restored);
    assert_eq!(base.stats.cached_tokens, 0);
    let cold = turn(&mut load(false, resume_options(Some(adapter.clone()))), &p);
    let restored = turn(&mut load(true, options(Some(adapter))), &p);
    assert!(restored.stats.ssd_restored);
    assert!(restored.stats.cached_tokens >= 257);
    assert_eq!(restored.ids, cold.ids);
}

fn resume_options(adapter: Option<PathBuf>) -> MuseOptions {
    MuseOptions {
        adapter,
        prefill_chunk: DEFAULT_PREFILL_CHUNK,
        mem_cfg: MemoryGuardConfig {
            max_mem_bytes: Some(64 * GIB),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cancel_prefill(adapter: Option<PathBuf>) {
    use bare_cuda::ffi::{CUresult, CUstream, CUDA_SUCCESS};
    unsafe extern "C" {
        fn cuStreamQuery(stream: CUstream) -> CUresult;
    }

    let chunk = DEFAULT_PREFILL_CHUNK;
    // Callback rejection with a one-token tail; server cancellation with a full final chunk.
    for (len, by_flag) in [(2 * chunk + 1, false), (2048, true)] {
        let prompt: Vec<u32> = (0..len as u32).map(|i| (43 + 131 * i) % 190111).collect();
        let p = GenerateParams {
            prompt_ids: Some(prompt.clone()),
            max_tokens: 8,
            ..Default::default()
        };
        let stop = if by_flag { len / 2 } else { chunk };
        let sampling = super::super::sampling_params(&p);
        // Bypass the backend chunk loop for the target-only reference.
        let reference = bare_model::generate_stream(
            &mut load(false, resume_options(adapter.clone())).engine,
            &prompt,
            p.max_tokens,
            &sampling,
            &mut |_| true,
        )
        .unwrap();
        for draft in [false, true] {
            let mut backend = load(draft, resume_options(adapter.clone()));
            let stream = backend.engine.stream().raw();
            let mut progress = 0;
            let cancelled = std::cell::Cell::new(false);
            let result = backend.generate_cancellable(&p, &|| cancelled.get(), &mut |ev| {
                if let StreamEvent::PrefillTokens(n) = ev {
                    // SAFETY: the backend owns this stream for the entire call.
                    assert_eq!(
                        unsafe { cuStreamQuery(stream) },
                        CUDA_SUCCESS,
                        "progress before GPU completion"
                    );
                    progress += n;
                    if progress == stop {
                        cancelled.set(by_flag);
                        return by_flag;
                    }
                }
                true
            });
            assert!(matches!(result, Err(e) if e.contains("cancelled")));
            assert_eq!(progress, stop);
            assert_eq!(backend.engine.resident(), &prompt[..progress]);
            let (resumed, stats) = backend
                .generate(&p, None, &sampling, &|| false, &mut |ev| {
                    if let StreamEvent::PrefillTokens(n) = ev {
                        progress += n;
                    }
                    true
                })
                .unwrap();
            assert_eq!(stats.cached_tokens, stop);
            assert_eq!(progress, len);
            assert_eq!(resumed.token_ids, reference.token_ids);
        }
    }
}

fn load(draft: bool, options: MuseOptions) -> Backend {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").expect("MUSE_GLIMMER_DIR");
    let draft = draft.then(|| (PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap()), 0));
    let options = MuseOptions { context: Some(options.context.unwrap_or(4096)), ..options };
    Backend::load(Path::new(&dir), "muse".into(), options, draft).unwrap()
}

#[derive(Debug, Default)]
struct Turn {
    ids: Vec<u32>,
    content: String,
    reasoning: String,
    calls: Vec<(String, String, String)>,
    stats: GenerateStats,
}

fn turn(backend: &mut Backend, p: &GenerateParams) -> Turn {
    let mut out = Turn::default();
    let (gen, stats) = backend
        .generate(p, None, &super::super::sampling_params(p), &|| false, &mut |ev| {
            match ev {
                StreamEvent::Content(text) => out.content.push_str(&text),
                StreamEvent::Reasoning(text) => out.reasoning.push_str(&text),
                StreamEvent::ToolCall { id, name, arguments, .. } => out.calls.push((id, name, arguments)),
                _ => {}
            }
            true
        })
        .unwrap();
    eprintln!(
        "{}+{} tokens ({} cached), {:.1} tok/s, {}: {:?} {:?}",
        stats.prompt_tokens,
        gen.token_ids.len(),
        stats.cached_tokens,
        gen.decode_tok_s,
        stats.finish_reason,
        out.content,
        out.calls
    );
    (out.ids, out.stats) = (gen.token_ids, stats);
    out
}

fn low_effort(text: &str, max_tokens: usize) -> GenerateParams {
    let mut p = prompt(text.into(), true, None, Some(0.2), max_tokens);
    p.repetition_penalty = 1.;
    p.top_p = 1.;
    p
}

/// EXACT reproduces the pinned tokens, and DFlash-2 changes speed but no token in either mode.
#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_e2e_dflash2_is_lossless_and_faster_in_both_modes() {
    let mut runs = Vec::new();
    for draft in [false, true] {
        let mut backend = load(draft, MuseOptions::default());
        for mode in [ExecMode::Exact, ExecMode::Fast] {
            backend.engine.set_exec_mode(mode).unwrap();
            for nvfp4_kv in [false, true] {
                backend.engine.set_nvfp4_kv(nvfp4_kv).unwrap();
                let mut p = prompt("The capital of France is".into(), false, None, None, 512);
                (p.top_p, p.repetition_penalty) = (1., 1.);
                let out = turn(&mut backend, &p);
                if mode == ExecMode::Exact && !nvfp4_kv {
                    let hash = |n: usize| format!("{:016x}", crate::fnv1a_tokens(&out.ids[..n]));
                    assert_eq!((hash(32).as_str(), hash(512).as_str()), ("3e6fceddff6aade1", "b564c84f2ab56665"));
                }
                runs.push((draft, mode, nvfp4_kv, out.ids, out.stats.decode_tok_s.unwrap()));
            }
        }
    }
    let (plain, drafted) = runs.split_at(4);
    for (a, b) in plain.iter().zip(drafted) {
        assert!(a.3 == b.3, "DFlash-2 changed tokens: {:?} nvfp4_kv={}", a.1, a.2);
        assert!(b.4 > 2. * a.4, "{:?}: {:.1} vs {:.1} tok/s", a.1, b.4, a.4);
    }
}

/// A prefix cache without SSD tier.
fn cold_cache(engine: &MuseGlimmerEngine) -> MusePrefixCache {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let id = MuseCacheIdentity::from_engine(Path::new(&dir), engine, ExecMode::Exact, false, None).unwrap();
    MusePrefixCache::new(1, engine, &MemoryGuard::new(Default::default()), id, None).unwrap()
}

fn png(rgb: [u8; 3]) -> String {
    // Emit a P6 PPM so bare-cli tests avoid linking the image crate directly.
    let mut bytes = b"P6\n336 224\n255\n".to_vec();
    bytes.reserve(336 * 224 * 3);
    for _ in 0..(336 * 224) {
        bytes.extend_from_slice(&rgb);
    }
    data_uri(&bytes)
}

/// Images reach the decoder through every route, and the prefix cache never confuses them.
#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_e2e_images_with_dflash2() {
    let options = MuseOptions {
        exec_mode: ExecMode::Fast,
        prefill_chunk: prefill_chunk_size(ExecMode::Fast),
        ..Default::default()
    };
    let mut backend = load(true, options.clone());
    let question = "What is the single colour of this image? Answer with one word.";
    turn(&mut backend, &low_effort("Say hi.", 64));
    assert!(backend.vision.is_none(), "text-only serving must not load the encoder");
    let mut p = low_effort(question, 256);
    p.image_urls = vec![png([230, 10, 10])];
    let red = turn(&mut backend, &p);
    assert!(red.content.to_lowercase().contains("red"), "{}", red.content);
    assert!(red.stats.accept_rate_pct.is_some());
    // The same request resumes at its last token; another image shares only the text before it.
    let again = turn(&mut backend, &p);
    assert_eq!((again.stats.cached_tokens, &again.ids), (red.stats.prompt_tokens - 1, &red.ids));
    let mut other = low_effort(question, 256);
    let parts = json!([{"type":"image_url","image_url":{"url":png([10, 10, 230])}},{"type":"text","text":question}]);
    other.messages = vec![json!({"role":"user","content":parts})];
    other.image_urls = vec![png([10, 10, 230])];
    let blue = turn(&mut backend, &other);
    assert!(blue.content.to_lowercase().contains("blue"), "{}", blue.content);
    assert_eq!(blue.stats.prompt_tokens, red.stats.prompt_tokens);
    assert!(blue.stats.cached_tokens < blue.stats.prompt_tokens - 96);
    // Text after a request with images is not affected by them.
    let cached = turn(&mut backend, &low_effort("What is 2+3? Answer with the number.", 128));
    assert!(cached.content.contains('5'), "{}", cached.content);
    // Without an assistant the same tokens follow from the same prefix, and when the image spans chunks.
    drop(backend);
    let mut plain = load(false, options);
    turn(&mut plain, &low_effort("Say hi.", 64));
    assert_eq!(turn(&mut plain, &p).ids, red.ids);
    plain.engine.reset_caches().unwrap();
    plain.options.prefill_chunk = 64;
    let chunked = turn(&mut plain, &p);
    assert!(chunked.content.to_lowercase().contains("red"), "{}", chunked.content);
}

/// A stored prompt is only found if every token of it starts the next one, so leaving out the
/// reasoning must not change how its end is split into tokens.
#[test]
#[ignore = "requires MUSE_GLIMMER_DIR tokenizer (CPU only)"]
fn a_prompt_without_the_reasoning_still_starts_with_the_last_one() {
    let tok = tokenizer(Path::new(&std::env::var("MUSE_GLIMMER_DIR").unwrap())).unwrap();
    let ids = |p: &GenerateParams| request_prompt(&tok, p, None, 4096, &load_image).unwrap().ids;
    let tool = json!({"type":"function","function":{"name":"add","description":"Add","parameters":{
        "type":"object","properties":{"a":{"type":"integer"}}}}});
    for tools in [None, Some(vec![tool])] {
        let mut p = low_effort("What is 2+3?", 64);
        p.tools = tools.clone();
        let first = ids(&p);
        let mut replies = vec![json!({"role":"assistant","content":"5"})];
        if tools.is_some() {
            replies.push(json!({"role":"assistant","content":"","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"add","arguments":"{\"a\":2}"}}]}));
        }
        for reply in replies {
            let mut next = GenerateParams { messages: p.messages.clone(), ..low_effort("", 64) };
            next.tools = tools.clone();
            next.messages.push(reply);
            next.messages.push(json!({"role":"user","content":"And 3+4?"}));
            let next = ids(&next);
            assert!(next.len() > first.len() && next.starts_with(&first));
        }
    }
}

/// After a restart, a client that drops the reasoning finds the end of the last prompt on SSD.
#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_e2e_ssd_restart_without_the_reasoning() {
    let ssd = TestDir::new("muse-e2e-boundary");
    let options = || MuseOptions { ssd_cache: Some(SsdCacheConfig::new(&ssd.0, 4 << 30)), ..Default::default() };
    let mut p = low_effort("What is 17*23? Think first, then answer with the number.", 512);
    let mut backend = load(true, options());
    let first = turn(&mut backend, &p);
    assert!(first.stats.reasoning_tokens.is_some());
    assert!(backend.after_turn());
    drop(backend);
    p.messages.push(json!({"role":"assistant","content":first.content}));
    p.messages.push(json!({"role":"user","content":"Now add 9."}));
    let mut backend = load(true, options());
    let next = turn(&mut backend, &p);
    assert!(next.stats.ssd_restored);
    assert_eq!(next.stats.cached_tokens, first.stats.prompt_tokens);
    // The same tokens follow without any cache.
    drop(backend);
    assert_eq!(turn(&mut load(true, MuseOptions::default()), &p).ids, next.ids);
}

/// A tool call, a server restart, and the tool's answer on the conversation restored from SSD.
#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_e2e_tools_json_and_ssd_restore() {
    let ssd = TestDir::new("muse-e2e");
    for nvfp4_kv in [false, true] {
        let options = || MuseOptions {
            ssd_cache: Some(SsdCacheConfig::new(&ssd.0, 4 << 30)),
            nvfp4_kv,
            ..Default::default()
        };
        let mut p = low_effort("What is the weather in Paris right now, in celsius?", 512);
        p.tools = Some(vec![json!({"type":"function","function":{
            "name":"get_weather","description":"Current weather of a city",
            "parameters":{"type":"object","properties":{
                "city":{"type":"string"},"days":{"type":"integer"},"units":{"type":"string","enum":["c","f"]}},
                "required":["city","days","units"]}}})]);
        let mut backend = load(true, options());
        let call = turn(&mut backend, &p);
        assert_eq!(call.stats.finish_reason, "tool_calls");
        let (id, name, arguments) = &call.calls[0];
        let args: Value = serde_json::from_str(arguments).unwrap();
        assert_eq!((name.as_str(), &args["city"], args["days"].is_i64()), ("get_weather", &json!("Paris"), true));
        assert!(backend.after_turn(), "the turn must reach SSD");
        drop(backend);

        let mut backend = load(true, options());
        p.messages.push(json!({
            "role":"assistant","content":call.content,"reasoning_content":call.reasoning,
            "tool_calls":[{"id":id,"type":"function","function":{"name":name,"arguments":arguments}}]}));
        p.messages.push(json!({"role":"tool","tool_call_id":id,"content":"18 degrees, sunny"}));
        let answer = turn(&mut backend, &p);
        assert!(answer.stats.ssd_restored);
        let turn_len = call.stats.prompt_tokens + call.ids.len();
        assert!(answer.stats.cached_tokens + 2 >= turn_len, "{} of {turn_len}", answer.stats.cached_tokens);
        assert!(answer.content.contains("18"), "{}", answer.content);
        // The restored state is the cold state: both continue with the same tokens.
        backend.engine.reset_caches().unwrap();
        backend.unsaved = false;
        let restored_cache = std::mem::replace(&mut backend.cache, cold_cache(&backend.engine));
        let v2_store = backend.v2_store.take();
        assert_eq!(turn(&mut backend, &p).ids, answer.ids);
        backend.cache = restored_cache;
        backend.v2_store = v2_store;

        // A client that drops the reasoning still reuses everything before it.
        p.messages[1].as_object_mut().unwrap().remove("reasoning_content");
        let stripped = turn(&mut backend, &p);
        assert!(stripped.stats.cached_tokens + 1 >= call.stats.prompt_tokens);

        let mut p = low_effort("Give the capital and population in millions of France.", 512);
        p.response_format = ResponseFormat::JsonSchema(json!({
            "type":"object","additionalProperties":false,"required":["capital","millions"],
            "properties":{"capital":{"type":"string"},"millions":{"type":"number"}}}));
        let reply = turn(&mut backend, &p);
        let value: Value = serde_json::from_str(&reply.content).unwrap();
        assert_eq!((value["capital"].as_str(), value["millions"].is_number()), (Some("Paris"), true));
        assert_eq!(reply.stats.finish_reason, "stop");

        // A forced call overrides a prompt that needs none.
        let mut p = low_effort("Say hello.", 512);
        p.tools = Some(vec![json!({"type":"function","function":{
            "name":"wave","description":"Wave at the user","parameters":{"type":"object","properties":{}}}})]);
        p.tool_choice = Some(json!("required"));
        let forced = turn(&mut backend, &p);
        assert_eq!(
            (
                forced.calls[0].1.as_str(),
                forced.stats.finish_reason.as_str()
            ),
            ("wave", "tool_calls")
        );
    }
}

/// Prompt work and replies of two lanes, against one lane that serves the same requests.
mod fused {
    use super::*;
    use bare_model::muse_glimmer::cache::{LaneGate, MuseLanes};
    use bare_model::{generate_guided_stream, muse_glimmer::vision::Patches};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    const CONTEXT: usize = 4096;

    struct Ask {
        ids: Vec<u32>,
        rows: Vec<VisualRows>,
        tokens: usize,
        sampling: SamplingParams,
    }
    /// A reply, and the bits of the distribution after it.
    #[derive(PartialEq)]
    struct Output(Vec<u32>, Vec<u32>);

    fn text(ids: &[u32], tokens: usize) -> Ask {
        Ask { ids: ids.to_vec(), rows: Vec::new(), tokens, sampling: SamplingParams::default() }
    }
    fn sampled(ask: Ask, seed: u64) -> Ask {
        let sampling = SamplingParams { temperature: 0.9, top_p: 0.95, top_k: 40, seed: Some(seed), ..Default::default() };
        Ask { sampling, ..ask }
    }
    fn rows(ask: &Ask) -> Vec<VisualRows> {
        let copy = |r: &VisualRows| VisualRows { pos: r.pos, rows: r.rows, features: r.features.clone() };
        ask.rows.iter().map(copy).collect()
    }

    fn reply(model: &mut dyn BareModelEngine, ask: &Ask, seen: &AtomicUsize) -> Output {
        let first = argmax(model.logits());
        // Sampled replies draw their first token from the same logits.
        let history = ask.sampling.history(&ask.ids);
        let mut count = |ids: &[u32]| {
            seen.fetch_add(ids.len(), SeqCst);
            true
        };
        let out = generate_guided_stream(
            model, history, first, ask.tokens, &ask.sampling, None, &mut count, Instant::now(),
        )
        .unwrap();
        model.decode_step(*out.token_ids.last().unwrap()).unwrap();
        Output(out.token_ids, model.logits().iter().map(|l| l.to_bits()).collect())
    }
    fn argmax(xs: &[f32]) -> u32 {
        bare_model::engine::argmax_f32(xs) as u32
    }

    fn engine(mode: ExecMode, nvfp4: bool) -> (MuseGlimmerEngine, MemoryGuard, BareTokenizer) {
        let dir = PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
        let assistant = PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(Default::default());
        let mut e = MuseGlimmerEngine::load_with_dflash2(&dir, ctx, &guard, CONTEXT, &assistant, 0).unwrap();
        e.set_exec_mode(mode).unwrap();
        e.set_nvfp4_kv(nvfp4).unwrap();
        (e, guard, tokenizer(&dir).unwrap())
    }
    fn split(e: MuseGlimmerEngine, guard: &MemoryGuard) -> LaneGate<MuseLanes> {
        let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
        let assistant = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
        let (mode, nvfp4) = (e.exec_mode(), e.nvfp4_kv());
        let id = MuseCacheIdentity::from_engine(Path::new(&dir), &e, mode, nvfp4, Some(Path::new(&assistant))).unwrap();
        LaneGate::new(MuseLanes::new(e, 2, guard, id, 1, None).unwrap())
    }

    fn start(e: &mut MuseGlimmerEngine, ask: &Ask) -> Result<(), String> {
        e.reset_caches()?;
        e.set_visual_rows(rows(ask))
    }
    fn alone(e: &mut MuseGlimmerEngine, ask: &Ask) -> Output {
        start(e, ask).unwrap();
        e.prefill(&ask.ids).unwrap();
        reply(e, ask, &AtomicUsize::new(0))
    }

    /// A prompt chunk in a round, or on its own.
    #[derive(Clone, Copy, Debug)]
    enum Part {
        Fused(usize),
        Alone(usize),
    }

    /// Lane 0 streams `a` while lane 1 runs the prompt of `b` in `parts`, over and over, and
    /// then replies. `b` starts once `a` has `after` tokens.
    fn overlap(gate: &LaneGate<MuseLanes>, a: &Ask, b: &Ask, parts: &[Part], after: usize) -> [Output; 2] {
        let seen = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let first = s.spawn(|| {
                let prompt = |e: &mut MuseLanes| e.with_lane(0, |e, _| start(e, a).and_then(|()| e.prefill(&a.ids)));
                let (_, mut model) = gate.turn().decode(0, prompt).unwrap();
                reply(&mut model, a, &seen)
            });
            while seen.load(SeqCst) < after {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let turn = gate.turn();
            turn.run(|e| e.with_lane(1, |e, _| start(e, b))).unwrap();
            let mut left = &b.ids[..];
            let mut parts = parts.iter().cycle();
            let mut model = loop {
                let (size, fuse) = match parts.next().unwrap() {
                    Part::Fused(n) => (*n, true),
                    Part::Alone(n) => (*n, false),
                };
                if fuse {
                    if let Some((n, model)) = turn.fuse(1, left, |_| size, |_| Ok(())).unwrap() {
                        left = &left[n..];
                        match model {
                            Some(((), model)) => break model,
                            None => continue,
                        }
                    }
                }
                if left.len() <= size {
                    break turn.decode(1, |e| e.with_lane(1, |e, _| e.prefill(left))).unwrap().1;
                }
                let (chunk, rest) = left.split_at(size);
                turn.run(|e| e.with_lane(1, |e, _| e.prefill_tokens_no_logits(chunk))).unwrap();
                left = rest;
            };
            let second = reply(&mut model, b, &AtomicUsize::new(0));
            drop(model);
            [first.join().unwrap(), second]
        })
    }

    fn sources(tok: &BareTokenizer) -> Vec<u32> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/muse_glimmer_cli.rs");
        tok.encode(&std::fs::read_to_string(path).unwrap(), false).unwrap()
    }

    fn check_exact(nvfp4: bool) {
        use Part::{Alone, Fused};
        let (mut e, guard, tok) = engine(ExecMode::Exact, nvfp4);
        let ids = sources(&tok);
        // Long enough for the slowest of the prompts below.
        let greedy = text(&ids[..300], 260);
        let random = sampled(text(&ids[5000..5200], 260), 7);
        // Leaves in the middle of a prompt.
        let brief = text(&ids[7000..7100], 36);
        let long = text(&ids[1000..3400], 40);
        let replies = [greedy, random, brief].map(|ask| (alone(&mut e, &ask), ask));
        let [greedy, random, brief] = &replies;
        type Case<'a> = (&'a str, &'a (Output, Ask), Ask, Vec<Part>);
        let mut cases: Vec<Case> = vec![
            // Crosses the wrap of the local rings, and ends in a round.
            ("long", greedy, text(&ids[1000..3400], 40), vec![Fused(240)]),
            ("long, sampled", random, sampled(long, 11), vec![Fused(368)]),
            ("widest", greedy, text(&ids[2000..4100], 24), vec![Fused(1008)]),
            ("odd sizes", random, text(&ids[3000..3700], 24), vec![Fused(33), Fused(1), Fused(129), Fused(16)]),
            ("fused and alone", greedy, text(&ids[4000..6500], 24), vec![Fused(240), Alone(512), Alone(45), Fused(97)]),
            ("ends alone", random, text(&ids[4000..4500], 24), vec![Fused(240), Alone(300)]),
            ("neighbor leaves", brief, text(&ids[1500..4000], 24), vec![Fused(112)]),
        ];
        // The next turns of chats.
        for n in [1, 2, 15, 16, 17, 100, 299] {
            let neighbor = if n % 2 == 0 { greedy } else { random };
            cases.push(("short", neighbor, text(&ids[6000..6000 + n], 24), vec![Fused(368)]));
        }
        let want: Vec<Output> = cases.iter().map(|(_, _, b, _)| alone(&mut e, b)).collect();
        let gate = split(e, &guard);
        for ((name, a, b, parts), want) in cases.iter().zip(&want) {
            let before = gate.peek(|e| e.rounds());
            let got = overlap(&gate, &a.1, b, parts, 8);
            let after = gate.peek(|e| e.rounds());
            let (rounds, tokens) = (after.fused - before.fused, after.fused_prompt - before.fused_prompt);
            let label = format!("nvfp4={nvfp4} {name}, {} prompt tokens", b.ids.len());
            for (lane, got, want) in [("A", &got[0], &a.0), ("B", &got[1], want)] {
                let same = got.0.iter().zip(&want.0).take_while(|(x, y)| x == y).count();
                assert!(got.0 == want.0, "{label}: {lane} differs after {same} tokens");
                assert!(got.1 == want.1, "{label}: {lane} ends with other logits");
            }
            println!("EXACT {label}: both replies identical, {tokens} prompt tokens in {rounds} fused rounds");
            assert!(rounds > 0, "{label}: nothing was fused");
            let every = parts.iter().all(|p| matches!(p, Fused(_)));
            let leaves = std::ptr::eq(*a, brief);
            assert_eq!(tokens == b.ids.len(), every && !leaves, "{label}");
        }
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_fused_prefill_is_lossless_in_exact_mode() {
        check_exact(false);
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_fused_prefill_is_lossless_in_exact_mode_with_nvfp4_kv() {
        check_exact(true);
    }

    /// FAST passes differ in the last bits. After the same tokens, those of fused rounds must be
    /// as close to EXACT as those of one lane.
    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_fused_prefill_keeps_fast_distributions() {
        let cosine = |a: &[f32], b: &[f32]| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
        };
        for nvfp4 in [false, true] {
            let (mut e, guard, tok) = engine(ExecMode::Fast, nvfp4);
            let ids = sources(&tok);
            let (a, b) = (&ids[..300], &ids[1000..3100]);
            e.reset_caches().unwrap();
            e.prefill(b).unwrap();
            let want_b = e.logits().to_vec();
            e.reset_caches().unwrap();
            let mut tokens = vec![e.prefill(a).unwrap()];
            let mut lone = Vec::new();
            for i in 0..120 {
                tokens.push(e.decode_step(tokens[i]).unwrap());
                lone.push(e.logits().to_vec());
            }
            e.set_exec_mode(ExecMode::Exact).unwrap();
            e.prefill(a).unwrap();
            let mut exact = Vec::new();
            for &token in &tokens[..120] {
                e.decode_step(token).unwrap();
                exact.push(e.logits().to_vec());
            }
            e.set_exec_mode(ExecMode::Fast).unwrap();
            let gate = split(e, &guard);
            let prompt = |e: &mut MuseLanes| e.with_lane(0, |e, _| e.reset_caches().and_then(|()| e.prefill(a)));
            let (_, mut model) = gate.turn().decode(0, prompt).unwrap();
            let (fused, last) = std::thread::scope(|s| {
                let other = s.spawn(|| {
                    let turn = gate.turn();
                    let mut left = b;
                    while let Some((n, reply)) = turn.fuse(1, left, |_| 320, |_| Ok(())).unwrap() {
                        left = &left[n..];
                        if let Some((_, model)) = reply {
                            return Some(model.logits().to_vec());
                        }
                    }
                    None
                });
                let mut fused = Vec::new();
                for &token in &tokens[..120] {
                    model.decode_step(token).unwrap();
                    fused.push(model.logits().to_vec());
                }
                drop(model);
                (fused, other.join().unwrap().expect("the reply ended before the prompt"))
            });
            let prompt = cosine(&last, &want_b);
            // Mean and largest distance from EXACT.
            let error = |got: &[Vec<f32>]| {
                let all: Vec<f64> = got.iter().zip(&exact).map(|(a, b)| 1. - cosine(a, b)).collect();
                (all.iter().sum::<f64>() / all.len() as f64, all.into_iter().fold(0., f64::max))
            };
            let (fused, lone) = (error(&fused), error(&lone));
            println!("FAST nvfp4={nvfp4}: 1 - cosine to EXACT (mean, max) {fused:.6?} fused, {lone:.6?} alone; prompt {prompt:.6}");
            assert!(fused.0 < 1.5 * lone.0 && fused.1 < 2. * lone.1);
            assert!(prompt > 0.9999 && argmax(&last) == argmax(&want_b));
        }
    }

    /// The image of one lane reaches its prompt rows, not those of the lane that decodes.
    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_fused_prefill_places_images() {
        let (mut e, guard, tok) = engine(ExecMode::Exact, false);
        let dir = PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
        let vision = MuseGlimmerVisionEncoder::load(&dir, &guard).unwrap();
        let a = text(&sources(&tok)[..300], 200);
        let mut p = low_effort("What is the single colour of this image? Answer with one word.", 96);
        p.image_urls = vec![png([230, 10, 10])];
        let Prompt { ids, images } = request_prompt(&tok, &p, None, CONTEXT, &load_image).unwrap();
        let images: &[(usize, Patches)] = &images;
        let b = Ask { rows: visual_rows(&vision, &e, &guard, images, 0).unwrap(), ..text(&ids, 60) };
        let want = [alone(&mut e, &a), alone(&mut e, &b)];
        let blind = alone(&mut e, &Ask { rows: Vec::new(), ids: ids.iter().map(|&id| id.min(200_000)).collect(), ..text(&[], 60) });
        assert!(blind.0 != want[1].0, "the image must matter");
        let hash = |o: &Output| format!("{:016x}", crate::fnv1a_tokens(&o.0));
        let gate = split(e, &guard);
        for size in [368, 64, 37] {
            let got = overlap(&gate, &a, &b, &[Part::Fused(size)], 8);
            assert!(gate.peek(|e| e.rounds()).fused > 0);
            println!("EXACT image, chunks of {size}: A {} = {}, B {} = {}", hash(&got[0]), hash(&want[0]), hash(&got[1]), hash(&want[1]));
            assert!(got == want, "chunks of {size}");
        }
        println!("{}", tok.decode(&want[1].0, false).unwrap());
    }
}

/// `.bssd` v2 checkpoints without a GPU: a fake engine with real files.
mod checkpoints {
    use super::super::v2::*;
    use super::*;
    use bare_model::muse_glimmer::v2_adapter::{
        invalidate_page_meta_from_pos, muse_compat_spec, HybridPageSource, MuseV2Layout,
    };
    use bare_model::prefix_cache::ssd_cache::{
        format::{
            quant_flags, BareCompatSpec, CkptId, ExecModeWire, FormatError, GuaranteeTier, KvFormat, RngAlgo,
        },
        index::IndexError,
        lock::LockError,
        page_state::{PageBackingState, PageStateError, ScopedPageId},
        sampler_bridge::{runtime_build_sha256, sampler_from_wire},
        v2_store::{StoreError, V2RestoreReport, V2Selector},
    };
    use bare_model::sampling::Rng;
    use CheckpointTierDto::{BitwiseContinuation, ContextOnly, KvRestore};

    fn identity(options: &MuseOptions, drafter: Option<&str>) -> MuseCacheIdentity {
        MuseCacheIdentity {
            checkpoint: [7; 16],
            max_seq_len: 4096,
            local_capacity: 2175,
            exec_mode: options.exec_mode,
            nvfp4_kv: options.nvfp4_kv,
            drafter: drafter.map(str::to_owned),
        }
    }

    fn options(nvfp4_kv: bool, exec_mode: ExecMode) -> MuseOptions {
        MuseOptions { nvfp4_kv, exec_mode, ..Default::default() }
    }

    fn spec(options: &MuseOptions) -> BareCompatSpec {
        let layout = MuseV2Layout {
            vocab_size: 11,
            num_global_layers: 2,
            num_local_layers: 3,
            local_capacity: 100,
            kv_heads: 2,
            head_dim: 16,
            page_size: MUSE_V2_PAGE_TOKENS,
            nvfp4_kv: options.nvfp4_kv,
            drafter: None,
        };
        muse_compat_spec(&layout, &compat_identity(&identity(options, None), options)).unwrap()
    }

    /// An engine whose pages and state are functions of its tokens.
    struct Fake {
        compat: BareCompatSpec,
        tokens: Vec<u32>,
        table: PageMetaTable,
        sampler: Option<SamplerWire>,
        /// Pages copied out so far.
        gathered: std::cell::Cell<usize>,
        scattered: Vec<Vec<u8>>,
    }

    impl Fake {
        fn new(options: &MuseOptions, tokens: Vec<u32>) -> Self {
            Self {
                compat: spec(options),
                tokens,
                table: PageMetaTable::new(64),
                sampler: None,
                gathered: 0.into(),
                scattered: Vec::new(),
            }
        }
        fn page(&self, page: usize) -> Vec<u8> {
            let tokens = &self.tokens[page * MUSE_V2_PAGE_TOKENS..][..MUSE_V2_PAGE_TOKENS];
            let mut bytes: Vec<u8> =
                tokens.iter().cycle().map(|&t| t as u8).take(self.compat.raw_page_bytes as usize).collect();
            bytes.resize(self.compat.stored_page_bytes as usize, 0);
            bytes
        }
        /// The segment of each full page, or `None` if it is not on disk.
        fn segments(&self) -> Vec<Option<u128>> {
            let segment = |page| match self.table.backing(self.table.current_id(page as u32).unwrap()).unwrap() {
                PageBackingState::Backed { seg_uid, .. } => Some(seg_uid),
                PageBackingState::Unbacked => None,
            };
            (0..self.full_page_count()).map(segment).collect()
        }
        fn extend(&mut self, tokens: impl IntoIterator<Item = u32>) {
            self.tokens.extend(tokens);
        }
    }

    impl HybridPageSource for Fake {
        fn compat_spec(&self) -> BareCompatSpec {
            self.compat.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.tokens
        }
        fn full_page_count(&self) -> usize {
            self.tokens.len() / MUSE_V2_PAGE_TOKENS
        }
        fn tail_kv_tokens(&self) -> u16 {
            (self.tokens.len() % MUSE_V2_PAGE_TOKENS) as u16
        }
        fn scoped_page_id(&self, page: usize) -> Result<ScopedPageId, String> {
            self.table.current_id(page as u32).map_err(|e| e.to_string())
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.table
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.table
        }
        fn gather_full_page(&self, page: usize, _: ScopedPageId, dst: &mut [u8]) -> Result<(), String> {
            self.gathered.set(self.gathered.get() + 1);
            dst.copy_from_slice(&self.page(page));
            Ok(())
        }
        fn mutable_state_bytes(&self) -> usize {
            5000
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            dst.fill(self.tokens.len() as u8);
            Ok(())
        }
        fn export_sampler(&self) -> Option<SamplerWire> {
            self.sampler.clone()
        }
        fn begin_restore(
            &mut self,
            tokens: &[u32],
            pages: usize,
            _: u16,
            sampler: Option<&SamplerWire>,
        ) -> Result<Vec<ScopedPageId>, String> {
            self.table.reset_all();
            self.tokens = tokens.to_vec();
            self.sampler = sampler.cloned();
            (0..pages).map(|page| self.scoped_page_id(page)).collect()
        }
        fn scatter_full_page(&mut self, _: usize, _: ScopedPageId, src: &[u8]) -> Result<(), String> {
            self.scattered.push(src.to_vec());
            Ok(())
        }
        fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
            Ok(())
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn abort_and_invalidate(&mut self) {
            self.table.reset_all();
            self.tokens.clear();
        }
    }

    fn open(dir: &TestDir, options: &MuseOptions, lanes: usize) -> V2Cache {
        let cfg = SsdCacheConfig::new(&dir.0, 1 << 30);
        V2Cache::open(&cfg, compat_identity(&identity(options, None), options), spec(options), lanes).unwrap()
    }

    /// Wait until the spills of `lane` are on disk.
    fn settle(cache: &mut V2Cache, lane: usize) {
        for _ in 0..2000 {
            // Asking for another lane reports whether anything is still being written.
            if cache.ready_for(lane + 1).unwrap() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the spill never finished");
    }

    fn save(tag: Option<&str>, tier: CheckpointTierDto) -> SaveCheckpointRequest {
        SaveCheckpointRequest { tag: tag.map(str::to_owned), tier, pin: true }
    }

    fn greedy(prompt: &[u32]) -> Option<SamplerWire> {
        turn_sampler(&SamplingParams::default(), &SamplingParams::default(), prompt, &[])
    }

    #[test]
    fn identities_follow_the_kv_format_and_mode() {
        for nvfp4 in [false, true] {
            for (mode, wire) in [(ExecMode::Exact, ExecModeWire::Exact), (ExecMode::Fast, ExecModeWire::Fast)] {
                let options = options(nvfp4, mode);
                let id = compat_identity(&identity(&options, None), &options);
                assert_eq!(id.quant_flags, if nvfp4 { quant_flags::NVFP4_KV } else { 0 });
                assert_eq!((id.exec_mode, id.sm_arch_code), (wire, 1210));
                assert_eq!((id.model_fingerprint, id.adapter_fp, id.drafter_fp), ([7; 16], [0; 16], [0; 16]));
                assert_eq!(id.runtime_build_sha256, runtime_build_sha256());
                assert_eq!(id, compat_identity(&identity(&options, None), &options));
                let format = if nvfp4 { KvFormat::Nvfp4 } else { KvFormat::Bf16 };
                assert_eq!(spec(&options).kv_format, format);
            }
        }
        // A drafter keeps rings of its own.
        let options = options(true, ExecMode::Exact);
        let with = |drafter| compat_identity(&identity(&options, Some(drafter)), &options);
        assert_eq!(with("a").quant_flags, quant_flags::NVFP4_KV | quant_flags::HAS_DRAFTER);
        assert_ne!(with("a").drafter_fp, [0; 16]);
        assert_ne!(with("a").drafter_fp, with("b").drafter_fp);
        assert_eq!(with("a"), with("a"));
    }

    #[test]
    fn tiers_convert_both_ways() {
        for (dto, tier) in [
            (ContextOnly, GuaranteeTier::ContextOnly),
            (KvRestore, GuaranteeTier::KvRestore),
            (BitwiseContinuation, GuaranteeTier::BitwiseContinuation),
        ] {
            assert_eq!((tier_from_dto(dto), tier_to_dto(tier)), (tier, dto));
        }
    }

    #[test]
    fn selectors_reject_id_zero_and_bad_tags() {
        for dto in [CheckpointSelectorDto::Id(1), CheckpointSelectorDto::Id(u64::MAX), CheckpointSelectorDto::Tag("a b".into())] {
            assert_eq!(selector_to_dto(selector_from_dto(&dto).unwrap()), dto);
        }
        let error = |dto| selector_from_dto(&dto).unwrap_err();
        assert!(matches!(error(CheckpointSelectorDto::Id(0)), CheckpointError::NotFound(_)));
        for tag in ["", " a", "a/b", "..", "a\0", &"a".repeat(48)] {
            let error = error(CheckpointSelectorDto::Tag(tag.into()));
            assert!(matches!(error, CheckpointError::InvalidTag(_)), "{tag:?}: {error}");
        }
    }

    #[test]
    fn every_store_error_has_a_checkpoint_error() {
        let io = || std::io::Error::other("disk");
        let kind = |e: StoreError| {
            let (text, error) = (e.to_string(), checkpoint_error(e));
            let (kind, message) = match error {
                CheckpointError::Unsupported => ("unsupported", String::new()),
                CheckpointError::InvalidTag(m) => ("tag", m),
                CheckpointError::NotFound(m) => ("missing", m),
                CheckpointError::Incompatible(m) => ("incompatible", m),
                CheckpointError::Integrity(m) => ("integrity", m),
                CheckpointError::Io(m) => ("io", m),
                CheckpointError::Busy(m) => ("busy", m),
            };
            assert_eq!(message, text);
            kind
        };
        for (error, expected) in [
            (LockError::AlreadyLocked("state.lock".into()), "busy"),
            (LockError::Io(io()), "busy"),
        ] {
            assert_eq!(kind(error.into()), expected);
        }
        for (error, expected) in [
            (IndexError::StoreLocked, "busy"),
            (IndexError::NeedsRecovery, "busy"),
            (IndexError::CommitOutcomeUnknown("x".into()), "busy"),
            (IndexError::SegmentInUse(1), "busy"),
            (IndexError::CorruptLog("x".into()), "integrity"),
            (IndexError::DurableManifestInvalid { ckpt_id: 1, reason: "x".into() }, "integrity"),
            (IndexError::CheckpointNotFound, "missing"),
            (IndexError::InvalidTag("x".into()), "tag"),
            (IndexError::InvalidState("x".into()), "io"),
            (IndexError::Io(io()), "io"),
        ] {
            assert_eq!(kind(error.into()), expected);
        }
        for (error, expected) in [
            (FormatError::BadMagic, "integrity"),
            (FormatError::UnsupportedVersion, "integrity"),
            (FormatError::NonZeroReserved, "integrity"),
            (FormatError::Truncated, "integrity"),
            (FormatError::TrailingBytes, "integrity"),
            (FormatError::InvalidField("x"), "integrity"),
            (FormatError::CrcMismatch, "integrity"),
            (FormatError::Sha256Mismatch, "integrity"),
            (FormatError::Incompatible { reason: "x".into() }, "incompatible"),
            (FormatError::Io(io()), "io"),
        ] {
            assert_eq!(kind(error.into()), expected);
        }
        assert_eq!(kind(PageStateError::ZeroSegUid.into()), "io");
        assert_eq!(kind(io().into()), "io");
        assert_eq!(kind(StoreError::Source("x".into())), "io");
        assert_eq!(kind(StoreError::Invalid("x")), "integrity");
    }

    #[test]
    fn cut_and_replaced_pages_expire() {
        let backed = || {
            let mut table = PageMetaTable::new(4);
            for slot in 0..4 {
                table.mark_backed(table.current_id(slot).unwrap(), 64, 64, 9, slot, 0).unwrap();
            }
            table
        };
        let kept = |table: &PageMetaTable| -> Vec<bool> {
            let live = |slot| {
                let id = table.current_id(slot).unwrap();
                let backed = table.backing(id).unwrap() != PageBackingState::Unbacked;
                // A page keeps its generation exactly if it keeps its copy.
                assert_eq!(id.gen == 1, backed);
                backed
            };
            (0..4).map(live).collect()
        };
        for (pos, expected) in [
            (0, [false; 4]),
            (63, [false; 4]),
            (64, [true, false, false, false]),
            (130, [true, true, false, false]),
            (256, [true; 4]),
            (9999, [true; 4]),
        ] {
            let mut table = backed();
            invalidate_page_meta_from_pos(&mut table, pos);
            assert_eq!(kept(&table), expected, "{pos}");
        }
        let held: Vec<u32> = (0..256).collect();
        let mut other = held.clone();
        other[130] = 7;
        for (now, expected) in [
            (&held[..], [true; 4]),
            (&[&held[..], &[1, 2]].concat(), [true; 4]),
            (&held[..200], [true, true, true, false]),
            (&other, [true, true, false, false]),
            (&[], [false; 4]),
        ] {
            let mut table = backed();
            expire_replaced(&mut table, &held, now);
            assert_eq!(kept(&table), expected);
        }
    }

    #[test]
    fn checkpoints_are_saved_listed_verified_and_unpinned() {
        for nvfp4 in [false, true] {
            let (dir, options) = (TestDir::new("muse-v2"), options(nvfp4, ExecMode::Exact));
            let mut cache = open(&dir, &options, 1);
            assert_eq!(cache.list(), Ok(vec![]));
            let mut source = Fake::new(&options, (0..150).collect());
            // Without a sampler there is nothing to continue bit for bit.
            let error = cache.save_from(0, &mut source, &save(None, BitwiseContinuation)).unwrap_err();
            assert!(matches!(error, CheckpointError::Incompatible(_)), "{error}");
            let error = cache.save_from(0, &mut source, &save(Some("a/b"), KvRestore)).unwrap_err();
            assert!(matches!(error, CheckpointError::InvalidTag(_)), "{error}");
            source.sampler = greedy(&source.tokens);
            let first = cache.save_from(0, &mut source, &save(Some("main"), BitwiseContinuation)).unwrap();
            let c = first.checkpoint.clone();
            assert_eq!((c.id > 0, c.parent_id, c.tag.as_deref()), (true, None, Some("main")));
            assert_eq!((c.tier, c.committed_tokens, c.pinned), (BitwiseContinuation, 150, true));
            let pages = 2 * u64::from(source.compat.stored_page_bytes);
            assert!(c.stored_bytes > pages && first.written_bytes > pages);
            assert_eq!(source.gathered.get(), 2);

            // The next turn writes only its new page. Both checkpoints count the shared ones.
            source.extend(150..200);
            let second = cache.save_from(0, &mut source, &save(None, KvRestore)).unwrap();
            assert_eq!(source.gathered.get(), 3);
            assert_eq!((second.checkpoint.tag.as_deref(), second.checkpoint.tier), (None, KvRestore));
            assert!(second.checkpoint.stored_bytes > 3 * pages / 2);
            assert_eq!(cache.list(), Ok(vec![c.clone(), second.checkpoint.clone()]));

            let tag = |tag: &str| CheckpointSelectorDto::Tag(tag.into());
            let ok = cache.verify(&tag("main")).unwrap();
            assert_eq!((ok.id, ok.valid, ok.pages_checked, ok.error), (c.id, true, 2, None));
            assert_eq!(ok.bytes_checked, c.stored_bytes);
            for selector in [tag("other"), CheckpointSelectorDto::Id(0), CheckpointSelectorDto::Id(99)] {
                assert!(matches!(cache.verify(&selector), Err(CheckpointError::NotFound(_))), "{selector:?}");
                assert!(matches!(cache.unpin(&selector), Err(CheckpointError::NotFound(_))), "{selector:?}");
            }

            cache.unpin(&tag("main")).unwrap();
            assert_eq!(cache.list(), Ok(vec![second.checkpoint.clone()]));
            assert!(matches!(cache.verify(&tag("main")), Err(CheckpointError::NotFound(_))));

            // All of it survives a restart, and damage is reported rather than failing.
            drop(cache);
            let cache = open(&dir, &options, 1);
            let id = CheckpointSelectorDto::Id(second.checkpoint.id);
            assert!(cache.verify(&id).unwrap().valid);
            for file in std::fs::read_dir(dir.0.join("seg")).unwrap() {
                let path = file.unwrap().path();
                let mut bytes = std::fs::read(&path).unwrap();
                let last = bytes.len() - source.compat.stored_page_bytes as usize;
                bytes[last] ^= 1;
                std::fs::write(&path, bytes).unwrap();
            }
            let bad = cache.verify(&id).unwrap();
            assert!(!bad.valid && bad.error.is_some(), "{bad:?}");
            std::fs::remove_dir_all(dir.0.join("seg")).unwrap();
            let bad = cache.verify(&id).unwrap();
            assert!(!bad.valid && bad.error.is_some(), "{bad:?}");
        }
    }

    #[test]
    fn fast_mode_has_no_bitwise_checkpoints() {
        let (dir, options) = (TestDir::new("muse-v2-fast"), options(false, ExecMode::Fast));
        let mut source = Fake::new(&options, (0..70).collect());
        source.sampler = greedy(&source.tokens);
        let mut cache = open(&dir, &options, 1);
        let error = cache.save_from(0, &mut source, &save(None, BitwiseContinuation)).unwrap_err();
        assert!(error.to_string().contains("--mode exact"), "{error}");
        cache.save_from(0, &mut source, &save(None, KvRestore)).unwrap();
    }

    #[test]
    fn turns_spill_only_new_pages_and_are_found_after_a_restart() {
        let (dir, options) = (TestDir::new("muse-v2-lru"), options(false, ExecMode::Exact));
        let mut cache = open(&dir, &options, 1);
        let mut source = Fake::new(&options, (0..130).collect());
        assert!(cache.spill_from(0, &mut source).unwrap());
        settle(&mut cache, 0);
        assert_eq!(source.segments(), [None, None], "the lane learns of it with its next spill");
        source.extend(130..200);
        assert!(cache.spill_from(0, &mut source).unwrap());
        assert_eq!(source.gathered.get(), 3);
        settle(&mut cache, 0);
        // Spills are not checkpoints.
        assert_eq!(cache.list(), Ok(vec![]));
        let prompt: Vec<u32> = (0..300).collect();
        for _ in 0..2 {
            let hit = cache.lookup(&prompt, 0).unwrap();
            assert_eq!((hit.matched_tokens, hit.ckpt_id, hit.lru_id.is_some()), (200, None, true));
            assert!(cache.lookup(&prompt, 200).is_none(), "memory already has as much");
            assert_eq!(cache.lookup(&prompt[..150], 0).unwrap().matched_tokens, 130);
            // At least one token has to run.
            assert!(cache.lookup(&prompt[..130], 0).is_none());
            drop(cache);
            cache = open(&dir, &options, 1);
        }
        drop(cache);
        // Another format shares the directory but not the entries.
        let other = MuseOptions { nvfp4_kv: true, ..options };
        assert!(open(&dir, &other, 1).lookup(&prompt, 0).is_none());
    }

    /// The end of the prompt of a [`Fake`] turn, as `MusePromptSource` presents it.
    struct Boundary<'a>(&'a mut Fake, Vec<u32>);

    impl HybridPageSource for Boundary<'_> {
        fn compat_spec(&self) -> BareCompatSpec {
            self.0.compat_spec()
        }
        fn committed_tokens(&self) -> &[u32] {
            &self.1
        }
        fn full_page_count(&self) -> usize {
            self.1.len() / MUSE_V2_PAGE_TOKENS
        }
        fn tail_kv_tokens(&self) -> u16 {
            (self.1.len() % MUSE_V2_PAGE_TOKENS) as u16
        }
        fn scoped_page_id(&self, page: usize) -> Result<ScopedPageId, String> {
            self.0.scoped_page_id(page)
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            &self.0.table
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            &mut self.0.table
        }
        fn gather_full_page(&self, page: usize, id: ScopedPageId, dst: &mut [u8]) -> Result<(), String> {
            self.0.gather_full_page(page, id, dst)
        }
        fn mutable_state_bytes(&self) -> usize {
            self.0.mutable_state_bytes()
        }
        fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
            dst.fill(self.1.len() as u8);
            Ok(())
        }
        fn begin_restore(
            &mut self,
            _: &[u32],
            _: usize,
            _: u16,
            _: Option<&SamplerWire>,
        ) -> Result<Vec<ScopedPageId>, String> {
            unreachable!()
        }
        fn scatter_full_page(&mut self, _: usize, _: ScopedPageId, _: &[u8]) -> Result<(), String> {
            unreachable!()
        }
        fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
            unreachable!()
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            unreachable!()
        }
        fn abort_and_invalidate(&mut self) {}
    }

    /// A client may send the reasoning back or leave it out. Either prompt continues something
    /// on disk after a restart, and the pages that both share are there once.
    #[test]
    fn a_reasoning_turn_and_its_prompt_are_both_found_after_a_restart() {
        const PROMPT: usize = 150;
        const TURN: usize = 290;
        let (dir, options) = (TestDir::new("muse-v2-boundary"), options(false, ExecMode::Exact));
        let mut cache = open(&dir, &options, 1);
        let mut source = Fake::new(&options, (0..TURN as u32).collect());
        assert!(cache.spill_from(0, &mut source).unwrap());
        assert_eq!(cache.landed(0, true), Ok(true));
        assert_eq!(source.gathered.get(), TURN / MUSE_V2_PAGE_TOKENS);
        let segment_bytes = || -> u64 {
            let files = walk(&dir.0).into_iter().filter(|p| p.parent().is_some_and(|d| d.ends_with("seg")));
            files.map(|p| p.metadata().unwrap().len()).sum()
        };
        let written = segment_bytes();
        assert!(written >= 4 * u64::from(source.compat.stored_page_bytes), "{written}");
        let prompt = source.tokens[..PROMPT].to_vec();
        assert!(cache.spill_from(0, &mut Boundary(&mut source, prompt.clone())).unwrap());
        assert_eq!(cache.landed(0, true), Ok(true));
        assert_eq!(source.gathered.get(), TURN / MUSE_V2_PAGE_TOKENS, "the prompt's pages were copied again");
        assert_eq!(segment_bytes(), written);
        assert!(source.segments()[..PROMPT / MUSE_V2_PAGE_TOKENS].iter().all(Option::is_some));
        drop(cache);

        let mut cache = open(&dir, &options, 1);
        let kept = [&source.tokens[..], &[7, 8, 9]].concat();
        let stripped = [&prompt[..], &[1000, 1001, 1002]].concat();
        for (next, matched) in [(&kept, TURN), (&stripped, PROMPT)] {
            let hit = cache.lookup(next, 0).unwrap();
            assert_eq!((hit.matched_tokens, hit.lru_id.is_some()), (matched, true));
            let mut target = Fake::new(&options, Vec::new());
            cache.restore_hit_into(&mut target, &hit).unwrap();
            assert_eq!(target.tokens, next[..matched]);
            let pages: Vec<_> = (0..matched / MUSE_V2_PAGE_TOKENS).map(|page| source.page(page)).collect();
            assert!(target.scattered == pages);
        }
    }

    fn walk(dir: &Path) -> Vec<PathBuf> {
        let entries = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
        entries.flat_map(|p| if p.is_dir() { walk(&p) } else { vec![p] }).collect()
    }

    /// The store marks pages by slot and generation, which are the same in every lane.
    #[test]
    fn lanes_never_take_over_the_pages_of_another_one() {
        let (dir, options) = (TestDir::new("muse-v2-lanes"), options(false, ExecMode::Exact));
        let mut cache = open(&dir, &options, 2);
        let mut lanes = [Fake::new(&options, (0..130).collect()), Fake::new(&options, (1000..1130).collect())];
        for round in 0..3 {
            for (i, lane) in lanes.iter_mut().enumerate() {
                assert!(cache.spill_from(i, lane).unwrap(), "{round}");
                let next = lane.tokens[0] + lane.tokens.len() as u32;
                lane.extend(next..next + 64);
            }
        }
        settle(&mut cache, 1);
        for (i, lane) in lanes.iter_mut().enumerate() {
            cache.spill_from(i, lane).unwrap();
        }
        settle(&mut cache, 1);
        let segments = lanes.each_ref().map(Fake::segments);
        assert!(segments[0][0].is_some() && segments[1][0].is_some());
        assert!(segments[0].iter().flatten().all(|uid| !segments[1].contains(&Some(*uid))));
        // Each page was copied about once, and what a checkpoint gathers is the lane's own.
        for (i, lane) in lanes.iter_mut().enumerate() {
            assert!(lane.gathered.get() <= 2 * lane.full_page_count(), "{}", lane.gathered.get());
            let id = cache.save_from(i, lane, &save(None, KvRestore)).unwrap().checkpoint.id;
            assert!(cache.verify(&CheckpointSelectorDto::Id(id)).unwrap().valid);
        }
        drop(cache);
        let store = bare_model::prefix_cache::ssd_cache::v2_store::V2Store::open(&dir.0).unwrap();
        for (id, lane) in [1, 2].into_iter().zip(&lanes) {
            let mut target = Fake::new(&options, Vec::new());
            let tier = GuaranteeTier::KvRestore;
            store.restore_by_selector(V2Selector::Id(CkptId(id)), &mut target, tier, false).unwrap();
            assert_eq!(target.tokens, lane.tokens);
            let pages: Vec<_> = (0..lane.full_page_count()).map(|page| lane.page(page)).collect();
            assert!(target.scattered == pages, "checkpoint {id} holds foreign pages");
        }
    }

    #[test]
    fn a_page_replaced_during_its_spill_stays_unmarked() {
        let (dir, options) = (TestDir::new("muse-v2-stale"), options(false, ExecMode::Exact));
        let mut cache = open(&dir, &options, 1);
        let mut source = Fake::new(&options, (0..130).collect());
        assert!(cache.spill_from(0, &mut source).unwrap());
        // The next prompt drops the second page.
        let held = source.tokens.clone();
        source.tokens.truncate(100);
        source.extend(500..530);
        expire_replaced(&mut source.table, &held, &source.tokens);
        settle(&mut cache, 0);
        assert!(cache.spill_from(0, &mut source).unwrap());
        assert_eq!(source.gathered.get(), 3);
        assert_eq!((source.segments()[0].is_some(), source.segments()[1]), (true, None));
    }

    #[test]
    fn restore_reports_tell_what_was_prefilled() {
        let report = |tier, restored_tokens| V2RestoreReport {
            ckpt_id: CkptId(3),
            achieved_tier: tier,
            restored_tokens,
            restored_pages: 0,
            tail_kv_tokens: 0,
            committed_tokens: vec![1; 99],
            sampler: None,
        };
        let r = restore_response(&report(GuaranteeTier::KvRestore, 99));
        assert_eq!((r.id, r.tier, r.restored_tokens, r.reprefill_tokens), (3, KvRestore, 99, 0));
        let r = restore_response(&report(GuaranteeTier::ContextOnly, 0));
        assert_eq!((r.id, r.tier, r.restored_tokens, r.reprefill_tokens), (3, ContextOnly, 0, 99));
        assert_eq!(check_reprefill(&[1; 99], 99), Ok(()));
        for (tokens, capacity) in [(&[][..], 99), (&[1; 100], 99), (&[1, 0x8000_0001], 99)] {
            assert!(matches!(check_reprefill(tokens, capacity), Err(CheckpointError::Incompatible(_))));
        }
    }

    /// Picking the last token again from the saved sampler gives the same token and leaves the
    /// generator where it was.
    #[test]
    fn a_saved_sampler_picks_the_last_token_again() {
        const VOCAB: usize = 50;
        let logits = |n: usize| -> Vec<f32> { (0..VOCAB).map(|i| ((i * 31 + n * 17) % 23) as f32 / 5.).collect() };
        let prompt = [3, 4, 5];
        for seed in [Some(42), None] {
            for (temperature, repetition_penalty) in [(0.8, 1.0), (0.8, 1.2), (0.0, 1.2)] {
                let sampling = SamplingParams { temperature, repetition_penalty, seed, ..Default::default() };
                let seeded = fixed_seed(&sampling);
                assert!(seeded.seed.is_some());
                let (mut rng, mut history) = (Rng::from_seed(seeded.seed), sampling.history(&prompt));
                let mut reply = Vec::new();
                for n in 0..12 {
                    reply.push(seeded.sample(&logits(n), VOCAB, &history, &mut rng));
                    history.push(reply[n]);
                }
                // The engine never ran the last token.
                let pos = prompt.len() + reply.len() - 1;
                let wire = reply_sampler(&sampling, &seeded, &prompt, &reply, false, pos).unwrap();
                assert_eq!((wire.initial_seed, wire.prompt_len, wire.rng_algo), (seed, 3, RngAlgo::SplitMix64));
                let restored = sampler_from_wire(&wire).unwrap();
                let mut again = restored.rng.unwrap();
                let last = restored.params.sample(&logits(11), VOCAB, &restored.history, &mut again);
                assert_eq!((last, again.raw_state()), (reply[11], rng.raw_state()));
                // A constraint or a reply that ended elsewhere cannot be continued.
                assert!(reply_sampler(&sampling, &seeded, &prompt, &reply, true, pos).is_none());
                assert!(reply_sampler(&sampling, &seeded, &prompt, &reply, false, pos + 1).is_none());
            }
        }
        assert_eq!(greedy(&prompt).unwrap().rng_algo, RngAlgo::GreedyNone);
    }

    #[test]
    fn run_rejects_checkpoints_that_cannot_work_before_loading() {
        let p = prompt("hi".into(), true, None, None, 8);
        let ssd = MuseOptions { ssd_cache: Some(SsdCacheConfig::new("/x", 1)), ..options(false, ExecMode::Exact) };
        let ask = |save: Option<&str>, restore: Option<&str>| RunCheckpoints {
            save_checkpoint: save.map(str::to_owned),
            restore_checkpoint: restore.map(str::to_owned),
        };
        let none = options(false, ExecMode::Exact);
        assert_eq!(RunCheckpoints::default().check(&none, &p), Ok(None));
        assert!(ask(Some("a"), None).check(&none, &p).unwrap_err().contains("--ssd-cache-dir"));
        assert_eq!(ask(Some("a"), None).check(&ssd, &p), Ok(None));
        assert_eq!(ask(None, Some("id:7")).check(&ssd, &p), Ok(Some(CheckpointSelectorDto::Id(7))));
        assert_eq!(ask(Some("a"), Some("b")).check(&ssd, &p), Ok(Some(CheckpointSelectorDto::Tag("b".into()))));
        for bad in [ask(Some("a/b"), None), ask(None, Some("id:0")), ask(None, Some("a/b")), ask(None, Some(""))] {
            bad.check(&ssd, &p).unwrap_err();
        }
        let fast = MuseOptions { exec_mode: ExecMode::Fast, ..ssd.clone() };
        assert!(ask(Some("a"), None).check(&fast, &p).unwrap_err().contains("--mode exact"));
        assert!(ask(None, Some("a")).check(&fast, &p).is_ok());
        let json = GenerateParams { response_format: ResponseFormat::JsonObject, ..p };
        assert!(ask(Some("a"), None).check(&ssd, &json).unwrap_err().contains("constrained"));
    }
}
