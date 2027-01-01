pub mod codrafter;
pub mod config;
pub mod dflash2;
pub mod dspark;
pub mod engine;
pub mod inkling2_v2;
pub mod exec_mode;
pub mod gpu_weights;
pub mod kv_slab;
pub mod lookup;
pub mod lora;
pub mod model_engine;
pub mod muse_glimmer;
pub mod nemochonk_batch;
pub mod nemochonk_batch_sched;
pub mod nemochonk_cache;
pub mod nemochonk_codrafter;
pub mod nemochonk_config;
pub mod nemochonk_cuda;
pub mod nemochonk_engine;
pub mod nemochonk_kv;
pub mod nemochonk_mtp;
pub mod nemochonk_mxfp8;
pub mod nemochonk_protocol;
pub mod nemochonk_ref;
pub mod nemochonk_v2;
pub mod nemochonk_weights;
pub mod pca_head;
pub mod prefix_cache;
pub mod qwen3_moe;
pub mod qwen3_moe_v2;
pub mod qwen35;
pub mod qwen4_batch;
pub mod qwen4_cache;
pub mod qwen4_config;
pub mod qwen4_cuda_backend;
pub mod qwen4_engine;
pub mod qwen4_protocol;
pub mod qwen4_shortlist;
pub mod qwen4_spec;
pub mod qwen4_v2;
pub mod qwen4_weights;
pub mod safetensors;
pub mod sampling;
pub mod startup;
pub mod structured;
pub mod tekken;
pub mod tokenizer;
pub mod vision;
pub mod weights;
pub mod xray;

pub use bare_runtime::comm::ShardConfig;
pub use config::{
    ExpertQuantKind, InklingModelConfig, LoopConfig, MtpConfig, QuantConfig, TextConfig,
    VisionConfig,
};
pub use dflash2::{DFlash2Config, DFlash2Engine, SpecDrafter, SpecSnapshot};
pub use dspark::{
    generate_speculative_greedy, generate_speculative_multimodal_stream,
    generate_speculative_sampled_stream, generate_speculative_stream,
    generate_speculative_structured_stream, generate_speculative_with_lookup_history,
    prewarm_speculative_graphs, DraftLenController, DsparkEngine, SpecGenOutput,
    StructuredGenOutput, DRAFT_STEPS_AUTO,
};
pub use engine::paged_batch::{InklingBatchEngine, PagedKvPool, DEFAULT_POOL_TOKENS, MAX_LANES};
pub use exec_mode::{ExecMode, MUSE_FAST_OPS};
pub use engine::{EngineSnapshot, GenOutput, InklingEngine, DEFAULT_PREFILL_B, MAX_PREFILL_B, MAX_VERIFY_B};
pub use lookup::SuffixLookup;
pub use lora::{
    compute_adapter_fingerprint, inspect_lora_dir, AdapterFingerprint, LoraAdapterInfo,
    LoraAdapterSpec, BASE_ADAPTER_FP, MAX_LORA_RANK,
};
pub use model_engine::{
    generate_guided_stream, generate_stream, generate_stream_after, BareModelEngine, ModelKind, SpecTargetEngine,
    TapSink, TokenGuide,
};
pub use muse_glimmer::{
    render_muse_glimmer_chat, MuseGlimmerBinding, MuseGlimmerChatOptions, MuseGlimmerConfig, MuseGlimmerEngine,
    MuseGlimmerLayerNames,
};
pub use nemochonk_batch::{NemoChonkMultiLaneEngine, NemoChonkMultiLaneOptions};
pub use nemochonk_batch_sched::{
    estimate_multilane_state_bytes, BatchPolicy, BatchStep, LaneGeometry, LaneId, LaneSpecStep,
    LaneState, NemoChonkBatchScheduler,
};
pub use nemochonk_cache::{
    checkpoint_fingerprint as nemochonk_checkpoint_fingerprint, NemoChonkCacheStats, NemoChonkPrefixCache,
    NemoChonkSnapshot,
};
pub use nemochonk_codrafter::{NemoChonkCoDrafter, NemoChonkCoDrafterConfig, NemoChonkCoDrafterStats};
pub use nemochonk_config::{
    is_nemochonk_dir, parse_hybrid_layer_pattern, NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig,
    NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkInspect, NemoChonkMixerKind, NemoChonkMoeConfig,
    NemoChonkMtpConfig, NemoChonkQuantConfig, NemoChonkWeightBytes, NemoChonkWideResidualConfig,
};
pub use nemochonk_cuda::{NemoChonkCudaEngine, NemoChonkCudaOptions};
pub use nemochonk_engine::{NemoChonkEngine, NemoChonkEngineOptions, NemoChonkMtpStats};
pub use nemochonk_mtp::NemoChonkMtpDrafter;
pub use nemochonk_protocol::{
    dumps_python, render_nemochonk_prompt_tokens, sampling_defaults, NemoChonkChatMessage, NemoChonkChatOptions,
    NemoChonkReasoningEffort, NemoChonkStreamEvent, NemoChonkStreamParser, NemoChonkToolCall,
};
pub use nemochonk_kv::{
    dsa_kv_row_bytes, indexer_k_row_bytes, NemoChonkGdpSnapshot, NemoChonkGdpStates, NemoChonkKvLayout,
    NemoChonkKvSlabs, NEMOCHONK_PAGE_TOKENS,
};
pub use nemochonk_mxfp8::{
    dequantize_mxfp8_to_bf16, estimate_mxfp8_trunk_savings, mxfp8_scale_exponents,
    pack_scales_for_sm121_mma, quantize_activations_mxfp8_dynamic, quantize_bf16_weight_to_mxfp8,
    unpack_scales_from_sm121_mma, MxFp8MatrixHost,
};
pub use nemochonk_v2::{
    nemochonk_compat_spec, nemochonk_mutable_state_bytes, nemochonk_raw_page_bytes, NemoChonkCompatIdentity,
    NemoChonkGpuDevice, NemoChonkHybridAdapter, NemoChonkStateDevice,
};
pub use nemochonk_weights::{
    FfnViews, MixerViews, NemoChonkDenseFfnViews, NemoChonkDsaViews, NemoChonkExpertViews, NemoChonkGdpViews,
    NemoChonkMoeViews, NemoChonkMtpViews, NemoChonkTopLevelViews, NemoChonkWeightMap,
};
pub use prefix_cache::{PrefixCache, PrefixLru, PrefixPick, PrefixStore, QwenPrefixCache};
pub use qwen3_moe::{
    render_qwen_chat, Qwen3MoeConfig, Qwen3MoeEngine, QwenBinding, QwenSnapshot, ShardedSafetensors,
};
pub use qwen4_cache::{
    checkpoint_fingerprint, Qwen4CacheMetadata, Qwen4CacheUse, Qwen4DeviceStateView,
    Qwen4PrefixCache, Qwen4Snapshot,
};
pub use qwen4_config::{
    is_qwen4_dir, reject_multimodal_inputs, Qwen4Config, Qwen4DrafterInspect, Qwen4Inspect,
    Qwen4LayerKind, Qwen4TensorGroup,
};
pub use qwen4_protocol::{
    Qwen4ChatEncoder, Qwen4StreamEvent, Qwen4StreamParser, Qwen4Tokenizer,
};
pub use qwen4_shortlist::DraftShortlist;
pub use qwen4_weights::{
    DenseFormat, DenseMatrix, Qwen4HcWeights, Qwen4LayerWeights, Qwen4MoeWeights,
    Qwen4PleWeights, Qwen4StageWeights, Qwen4UploadStats, Qwen4Weights,
};
pub use safetensors::{DType, MmapFile, SafetensorsArchive, TensorMeta, TensorView};
pub use sampling::{
    apply_penalties, apply_top_k, find_stop_suffix, logits_to_probs, penalized_argmax, sample_from_probs, Rng,
    SamplingParams, TokenHistory,
};
pub use tekken::{TekkenStreamDecoder, TekkenTokenizer, TEKKEN_V15_PATTERN};
pub use tokenizer::{
    format_chat_prompt, parse_reasoning_effort, parse_reasoning_effort_str, render_chat_prompt,
    BareTokenizer, InklingStreamParser, ParsedDelta,
};
pub use vision::{
    image_content_token_id, image_placeholder_token_id, load_image_source, preprocess_image_bytes,
    VisionEngine,
};
pub use weights::{DsparkWeights, InklingTextWeights};

#[cfg(test)]
pub(crate) fn load_or_skip_for_headroom<T>(result: Result<T, String>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error)
            if error.contains("insufficient unified memory headroom")
                || error.contains("exceed Anti-Zombie hard ceiling") =>
        {
            eprintln!("skipping: {error}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}
