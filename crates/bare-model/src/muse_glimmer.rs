//! Muse Glimmer 1.5 30B ModelOpt text decoder. Vision-only shards are not needed.
use crate::qwen35::TextIndex;
use crate::qwen3_moe::{bind_nvfp4, expect, Nvfp4Names, ShardedSafetensors};
use crate::safetensors::DType;
use serde_json::Value;
use std::path::Path;

mod adapter;
pub mod cache;
mod engine;
pub mod guide;
pub mod protocol;
pub mod v2_adapter;
pub mod vision;
pub use adapter::MuseAdapter;
pub use engine::{DraftLayout, KvLayout, MuseGlimmerEngine, VisualRows, DEFAULT_SHORTLIST};

const H: usize = 6656;
const I: usize = 19968;
const Q: usize = 4096;
const KV: usize = 256;
const V: usize = 202048;
const L: usize = 52;
const WINDOW: usize = 2048;
const ROOT: &str = "model.language_model";
const PROJS: [&str; 8] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn read_json(path: &Path) -> Result<Value, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub max_position_embeddings: usize,
    theta: [f32; L],
}

impl Default for MuseGlimmerConfig {
    fn default() -> Self {
        Self {
            max_position_embeddings: 1 << 20,
            theta: std::array::from_fn(|i| if i % 4 == 3 { 0. } else { 500000. }),
        }
    }
}

impl MuseGlimmerConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let config = read_json(&dir.join("config.json"))?;
        let t = config.get("text_config").unwrap_or(&config);
        let mut cfg = Self::default();
        for (field, expected) in [
            ("hidden_size", H),
            ("intermediate_size", I),
            ("vocab_size", V),
            ("num_hidden_layers", L),
            ("num_attention_heads", 32),
            ("num_key_value_heads", 2),
            ("head_dim", 128),
            ("sliding_window", WINDOW),
            ("bos_token_id", 200000),
            ("eos_token_id", 200001),
        ] {
            if t[field] != expected {
                return Err(format!("Muse Glimmer: expected {field}={expected}"));
            }
        }
        for (field, expected) in [
            ("qk_scale_factor", 3.87_f32),
            ("output_multiplier", 0.19611613),
            ("final_logit_softcapping", 20.),
            ("rms_norm_eps", 1e-5),
            ("post_norm_eps", 1e-8),
        ] {
            if t[field].as_f64().map(|x| x as f32) != Some(expected) {
                return Err(format!("unsupported Muse Glimmer {field}"));
            }
        }
        if t["model_type"] != "muse_glimmer_text"
            || t["attention_bias"] != false
            || t["hidden_activation"] != "silu"
            || t["rope_parameters"]["rope_type"] != "default"
            || t["rope_parameters"]["rope_theta"].as_f64() != Some(500000.)
            || t["tie_word_embeddings"] != false
        {
            return Err("unsupported Muse Glimmer text architecture".into());
        }
        cfg.max_position_embeddings = t["max_position_embeddings"]
            .as_u64()
            .filter(|n| (1..=1 << 20).contains(n))
            .ok_or("invalid Muse Glimmer max_position_embeddings")?
            as usize;
        if ["layer_types", "layer_rope_theta"]
            .iter()
            .any(|k| t[*k].as_array().map(Vec::len) != Some(L))
        {
            return Err("invalid Muse Glimmer layer arrays".into());
        }
        for (i, &theta) in cfg.theta.iter().enumerate() {
            let kind = if theta == 0. {
                "full_attention"
            } else {
                "sliding_attention"
            };
            if t["layer_types"][i] != kind
                || t["layer_rope_theta"][i].as_f64() != Some(theta as f64)
            {
                return Err(format!("unsupported Muse Glimmer attention at layer {i}"));
            }
        }
        let gen_cfg = read_json(&dir.join("generation_config.json"))?;
        if gen_cfg["bos_token_id"] != 200000
            || gen_cfg["eos_token_id"] != serde_json::json!([200001, 200008])
        {
            return Err("unexpected Muse Glimmer generation tokens".into());
        }
        let quant = read_json(&dir.join("hf_quant_config.json"))?;
        let q = &quant["quantization"];
        if q["quant_algo"] != "MIXED_PRECISION" || !q["kv_cache_quant_algo"].is_null() {
            return Err("expected Muse Glimmer mixed-precision NVFP4 with BF16 KV".into());
        }
        let check = |name: &str, algo: &str| {
            let entry = &q["quantized_layers"][name];
            if entry["quant_algo"] != algo || entry["group_size"] != 16 {
                return Err(format!("expected {algo} group size 16 for {name}"));
            }
            Ok(())
        };
        check("lm_head", "W4A16_NVFP4")?;
        check("model.language_model.embed_tokens", "W4A16_NVFP4")?;
        for i in 0..L {
            for name in PROJS {
                check(
                    &format!("{ROOT}.layers.{i}.{name}"),
                    if name.starts_with("mlp.") {
                        "NVFP4"
                    } else {
                        "W4A16_NVFP4"
                    },
                )?;
            }
        }
        Ok(cfg)
    }

    pub fn text_shards(dir: &Path) -> Result<Vec<String>, String> {
        let files = TextIndex::read(dir)?.text_shards()?;
        if files.is_empty() {
            return Err("no Muse Glimmer text shards".into());
        }
        Ok(files)
    }

    pub fn open_weights(&self, dir: &Path) -> Result<ShardedSafetensors, String> {
        TextIndex::read(dir)?.open(dir, false)
    }
}

#[derive(Debug)]
pub struct MuseGlimmerLayerNames {
    norms: [String; 4],
    projections: Vec<Nvfp4Names>,
    inputs: [f32; 3],
}
#[derive(Debug)]
pub struct MuseGlimmerBinding {
    pub layers: Vec<MuseGlimmerLayerNames>,
    embed: Nvfp4Names,
    head: Nvfp4Names,
    norm: String,
}

fn scalar(st: &ShardedSafetensors, name: &str) -> Result<f32, String> {
    let (_, v) = st.get(name)?;
    if v.meta.dtype != DType::F32 || !matches!(v.meta.shape.as_slice(), [] | [1]) {
        return Err(format!("{name}: expected F32 scalar"));
    }
    let x = f32::from_le_bytes(
        v.data
            .try_into()
            .map_err(|_| format!("{name}: invalid scalar"))?,
    );
    if !x.is_finite() || x <= 0. {
        return Err(format!("{name}: expected positive finite scale"));
    }
    Ok(x)
}

impl MuseGlimmerBinding {
    pub fn bind(cfg: &MuseGlimmerConfig, st: &ShardedSafetensors) -> Result<Self, String> {
        let linear = |name: &str, n, k| {
            let names = bind_nvfp4(st, name, n, k)?;
            scalar(st, &names.weight_scale_2)?;
            Ok::<_, String>(names)
        };
        let mut layers = Vec::with_capacity(L);
        for i in 0..cfg.theta.len() {
            let p = format!("{ROOT}.layers.{i}");
            let input = |name: &str| scalar(st, &format!("{p}.mlp.{name}_proj.input_scale"));
            let inputs = [input("gate")?, input("up")?, input("down")?];
            let norms = [
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ]
            .map(|s| format!("{p}.{s}_layernorm.weight"));
            for name in &norms {
                expect(st, name, DType::BF16, &[H])?;
            }
            let dims = [
                (Q, H),
                (KV, H),
                (KV, H),
                (Q, H),
                (H, Q),
                (I, H),
                (I, H),
                (H, I),
            ];
            let projections = PROJS
                .iter()
                .zip(dims)
                .map(|(name, (n, k))| linear(&format!("{p}.{name}"), n, k))
                .collect::<Result<_, _>>()?;
            layers.push(MuseGlimmerLayerNames {
                norms,
                projections,
                inputs,
            });
        }
        let norm = format!("{ROOT}.norm.weight");
        expect(st, &norm, DType::BF16, &[H])?;
        Ok(Self {
            layers,
            norm,
            embed: linear(&format!("{ROOT}.embed_tokens"), V, H)?,
            head: linear("lm_head", V, H)?,
        })
    }
}

#[derive(Default)]
pub struct MuseGlimmerChatOptions<'a> {
    pub reasoning_effort: Option<&'a str>,
    pub current_date: Option<&'a str>,
}

fn escape(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn text(message: &Value) -> Result<String, String> {
    if !message["function_call"].is_null()
        || !message["tool_calls"].is_null()
            && !message["tool_calls"].as_array().is_some_and(Vec::is_empty)
    {
        return Err("Muse Glimmer tools are unsupported".into());
    }
    let content = match &message["content"] {
        Value::Null if message["role"] == "assistant" => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part["type"].as_str() {
                Some("text" | "input_text" | "output_text") => {
                    part["text"].as_str().ok_or("missing text")
                }
                _ => Err("Muse Glimmer only supports text messages"),
            })
            .collect::<Result<String, _>>()?,
        _ => return Err("expected Muse Glimmer text content".into()),
    };
    Ok(escape(&content))
}

pub fn render_muse_glimmer_chat(
    messages: &[Value],
    opts: &MuseGlimmerChatOptions<'_>,
) -> Result<String, String> {
    let strength = match opts.reasoning_effort.unwrap_or("xhigh") {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        s => return Err(format!("invalid Muse Glimmer reasoning effort: {s}")),
    };
    let mut out = String::from(concat!(
        "<|begin_of_text|><|start|>system<|message|>",
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "\n\nKnowledge cutoff: 2026-02-28."
    ));
    if let Some(date) = opts.current_date {
        if !date.bytes().all(|c| c.is_ascii_digit() || c == b'-') {
            return Err("invalid current date".into());
        }
        out.push_str(&format!("\n\nCurrent date: {date}."));
    }
    let mut rest = messages;
    if let Some((first, tail)) = messages.split_first() {
        if matches!(first["role"].as_str(), Some("system" | "developer")) {
            let instructions = text(first)?
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            if !instructions.is_empty() {
                out.push_str("\n\n");
                out.push_str(&instructions);
            }
            rest = tail;
        }
    }
    if !out.to_ascii_lowercase().contains("reasoning strength:") {
        out.push_str(&format!("\n\nReasoning strength: {strength}."));
    }
    out.push_str(concat!("\n\nUse the appropriate recipient for each message:\n\n",
        "- \"self\": private reasoning and tool planning.\n",
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
        "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));
    for msg in rest {
        let body = text(msg)?;
        match msg["role"].as_str() {
            Some("assistant") => {
                let reasoning = ["reasoning_content", "reasoning"]
                    .into_iter()
                    .filter_map(|k| msg[k].as_str())
                    .find(|s| !s.is_empty());
                if let Some(s) = reasoning {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&escape(s));
                    out.push_str("<|eom|>");
                }
                let recipient = msg["recipient"].as_str().unwrap_or("user");
                let end = match recipient {
                    "user" => "<|eot|>",
                    "self" | "commentary" => "<|eom|>",
                    _ => return Err("unsupported Muse Glimmer recipient".into()),
                };
                if !body.is_empty() || reasoning.is_none() {
                    out.push_str(&format!(
                        "<|start|>assistant to={recipient}<|message|>{body}{end}"
                    ));
                }
            }
            Some(role @ ("user" | "system" | "developer")) => {
                out.push_str(&format!("<|start|>{role}<|message|>"));
                if role == "user" && msg["render_timestamp"] == true {
                    if let Some(ts) = msg["timestamp"].as_str().filter(|s| !s.is_empty()) {
                        let ts = escape(ts).replace(['\r', '\n'], " ");
                        out.push_str(&format!("[{ts}] "));
                    }
                }
                out.push_str(&body);
                out.push_str("<|eot|>");
            }
            _ => return Err("unsupported Muse Glimmer message role".into()),
        }
    }
    out.push_str("<|start|>assistant");
    Ok(out)
}
