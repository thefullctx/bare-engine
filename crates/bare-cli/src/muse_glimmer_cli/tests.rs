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
        backend.unsaved = None;
        let restored_cache = std::mem::replace(&mut backend.cache, cold_cache(&backend.engine));
        assert_eq!(turn(&mut backend, &p).ids, answer.ids);
        backend.cache = restored_cache;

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
