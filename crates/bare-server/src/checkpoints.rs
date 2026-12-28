//! Checkpoint request / response types for the optional [`crate::InferenceBackend`]
//! checkpoint methods. Wire types only: storage lives in the backend.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Longest checkpoint tag, in UTF-8 bytes.
pub const MAX_CHECKPOINT_TAG_BYTES: usize = 47;

/// Accepts tags of 1 to 47 UTF-8 bytes that are safe to use as a file name component.
pub fn validate_checkpoint_tag(tag: &str) -> Result<(), CheckpointError> {
    let reason = if tag.is_empty() {
        "tag is empty"
    } else if tag.len() > MAX_CHECKPOINT_TAG_BYTES {
        "tag is longer than 47 bytes"
    } else if tag.contains('/') {
        "tag contains '/'"
    } else if tag.contains('\0') {
        "tag contains a NUL byte"
    } else if tag.contains("..") {
        "tag contains \"..\""
    } else if tag.trim() != tag {
        "tag has leading or trailing whitespace"
    } else {
        return Ok(());
    };
    Err(CheckpointError::InvalidTag(reason.to_owned()))
}

/// What a restored checkpoint guarantees, weakest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointTierDto {
    /// Only the token history is reused; the KV state is prefilled again.
    ContextOnly,
    /// The saved KV state is restored.
    KvRestore,
    /// Continuing is bit-for-bit identical to never having stopped.
    BitwiseContinuation,
}

/// `{"id": 7}` or `{"tag": "before-refactor"}`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointSelectorDto {
    Id(u64),
    Tag(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSummaryDto {
    pub id: u64,
    /// `None` for a root checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    pub tier: CheckpointTierDto,
    pub created_unix_ms: u64,
    pub committed_tokens: u32,
    /// Bytes on disk, counting pages shared with other checkpoints.
    pub stored_bytes: u64,
    pub pinned: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaveCheckpointRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// The strongest guarantee the saved checkpoint must support.
    pub tier: CheckpointTierDto,
    /// Protects the checkpoint from eviction until it is unpinned.
    #[serde(default)]
    pub pin: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveCheckpointResponse {
    pub checkpoint: CheckpointSummaryDto,
    /// Bytes this save wrote; pages already on disk are not counted.
    pub written_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectorCheckpointRequest {
    pub selector: CheckpointSelectorDto,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreCheckpointRequest {
    pub selector: CheckpointSelectorDto,
    pub min_tier: CheckpointTierDto,
    /// Lets an incompatible `kv_restore` fall back to `context_only`. Never applies to
    /// `bitwise_continuation`.
    #[serde(default)]
    pub allow_context_fallback: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreCheckpointResponse {
    pub id: u64,
    /// The guarantee actually achieved.
    pub tier: CheckpointTierDto,
    /// Tokens whose KV state was restored.
    pub restored_tokens: u32,
    /// Tokens that still have to be prefilled.
    pub reprefill_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyCheckpointResponse {
    pub id: u64,
    pub valid: bool,
    pub pages_checked: u32,
    pub bytes_checked: u64,
    /// The first integrity failure when `valid` is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "code", content = "message", rename_all = "snake_case")]
pub enum CheckpointError {
    /// The backend has no checkpoint storage.
    Unsupported,
    InvalidTag(String),
    NotFound(String),
    /// The checkpoint is intact but was made under a different model or runtime.
    Incompatible(String),
    /// The stored bytes are damaged.
    Integrity(String),
    Io(String),
    Busy(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("checkpoints are unavailable on this backend"),
            Self::InvalidTag(m) => write!(f, "invalid checkpoint tag: {m}"),
            Self::NotFound(m) => write!(f, "checkpoint not found: {m}"),
            Self::Incompatible(m) => write!(f, "incompatible checkpoint: {m}"),
            Self::Integrity(m) => write!(f, "checkpoint integrity failure: {m}"),
            Self::Io(m) => write!(f, "checkpoint I/O error: {m}"),
            Self::Busy(m) => write!(f, "checkpoint storage is busy: {m}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

#[cfg(test)]
mod tests {
    use serde::de::DeserializeOwned;
    use serde_json::{json, Value};

    use super::*;

    fn round_trip<T>(value: T, wire: Value)
    where
        T: Serialize + DeserializeOwned + PartialEq + fmt::Debug,
    {
        assert_eq!(serde_json::to_value(&value).unwrap(), wire);
        let text = serde_json::to_string(&value).unwrap();
        assert_eq!(serde_json::from_str::<T>(&text).unwrap(), value);
    }

    fn summary() -> CheckpointSummaryDto {
        CheckpointSummaryDto {
            id: u64::MAX,
            parent_id: Some(6),
            tag: Some("before".into()),
            tier: CheckpointTierDto::KvRestore,
            created_unix_ms: 1_700_000_000_000,
            committed_tokens: 4096,
            stored_bytes: 1 << 40,
            pinned: true,
        }
    }

    fn summary_json() -> Value {
        json!({
            "id": u64::MAX, "parent_id": 6, "tag": "before", "tier": "kv_restore",
            "created_unix_ms": 1_700_000_000_000u64, "committed_tokens": 4096,
            "stored_bytes": 1u64 << 40, "pinned": true,
        })
    }

    #[test]
    fn tag_accepts_valid_names() {
        let longest = "a".repeat(47);
        // 15 three-byte characters plus two ASCII bytes: exactly 47 bytes.
        let longest_utf8 = format!("{}ab", "あ".repeat(15));
        assert_eq!(longest_utf8.len(), 47);
        for tag in ["a", "v1.2", "before refactor", "é", ".hidden", &longest, &longest_utf8] {
            assert_eq!(validate_checkpoint_tag(tag), Ok(()), "{tag:?}");
        }
    }

    #[test]
    fn tag_rejects_unsafe_names() {
        let long = "a".repeat(48);
        let long_utf8 = "あ".repeat(16);
        for tag in [
            "", " ", " a", "a ", "\ta", "a\n", "a\u{3000}", "a/b", "/", "a\0b", "..", "../a", "a..b",
            &long, &long_utf8,
        ] {
            assert!(
                matches!(validate_checkpoint_tag(tag), Err(CheckpointError::InvalidTag(_))),
                "{tag:?}"
            );
        }
    }

    #[test]
    fn tiers_and_selectors_round_trip() {
        round_trip(CheckpointTierDto::ContextOnly, json!("context_only"));
        round_trip(CheckpointTierDto::KvRestore, json!("kv_restore"));
        round_trip(CheckpointTierDto::BitwiseContinuation, json!("bitwise_continuation"));
        round_trip(CheckpointSelectorDto::Id(7), json!({"id": 7}));
        round_trip(CheckpointSelectorDto::Tag("x".into()), json!({"tag": "x"}));
    }

    #[test]
    fn summary_round_trips() {
        round_trip(summary(), summary_json());
        let bare = CheckpointSummaryDto { parent_id: None, tag: None, ..summary() };
        let mut wire = summary_json();
        wire.as_object_mut().unwrap().remove("parent_id");
        wire.as_object_mut().unwrap().remove("tag");
        round_trip(bare, wire);
    }

    #[test]
    fn requests_round_trip_with_safe_defaults() {
        round_trip(
            SaveCheckpointRequest {
                tag: Some("x".into()),
                tier: CheckpointTierDto::BitwiseContinuation,
                pin: true,
            },
            json!({"tag": "x", "tier": "bitwise_continuation", "pin": true}),
        );
        round_trip(
            RestoreCheckpointRequest {
                selector: CheckpointSelectorDto::Id(3),
                min_tier: CheckpointTierDto::KvRestore,
                allow_context_fallback: true,
            },
            json!({"selector": {"id": 3}, "min_tier": "kv_restore", "allow_context_fallback": true}),
        );
        let save: SaveCheckpointRequest =
            serde_json::from_value(json!({"tier": "context_only"})).unwrap();
        assert!(save.tag.is_none() && !save.pin);
        let restore: RestoreCheckpointRequest =
            serde_json::from_value(json!({"selector": {"tag": "x"}, "min_tier": "kv_restore"}))
                .unwrap();
        assert!(!restore.allow_context_fallback);
        assert!(serde_json::from_value::<SaveCheckpointRequest>(
            json!({"tier": "context_only", "pinned": true})
        )
        .is_err());
    }

    #[test]
    fn responses_round_trip() {
        round_trip(
            SaveCheckpointResponse { checkpoint: summary(), written_bytes: 8192 },
            json!({"checkpoint": summary_json(), "written_bytes": 8192}),
        );
        round_trip(
            RestoreCheckpointResponse {
                id: 3,
                tier: CheckpointTierDto::ContextOnly,
                restored_tokens: 0,
                reprefill_tokens: 99,
            },
            json!({"id": 3, "tier": "context_only", "restored_tokens": 0, "reprefill_tokens": 99}),
        );
        round_trip(
            VerifyCheckpointResponse {
                id: 3,
                valid: false,
                pages_checked: 2,
                bytes_checked: 8192,
                error: Some("page 1".into()),
            },
            json!({"id": 3, "valid": false, "pages_checked": 2, "bytes_checked": 8192, "error": "page 1"}),
        );
    }

    #[test]
    fn errors_round_trip_and_display() {
        round_trip(CheckpointError::Unsupported, json!({"code": "unsupported"}));
        for (error, code) in [
            (CheckpointError::InvalidTag("m".into()), "invalid_tag"),
            (CheckpointError::NotFound("m".into()), "not_found"),
            (CheckpointError::Incompatible("m".into()), "incompatible"),
            (CheckpointError::Integrity("m".into()), "integrity"),
            (CheckpointError::Io("m".into()), "io"),
            (CheckpointError::Busy("m".into()), "busy"),
        ] {
            let boxed: Box<dyn std::error::Error> = Box::new(error.clone());
            assert!(boxed.to_string().ends_with(": m"));
            round_trip(error, json!({"code": code, "message": "m"}));
        }
    }

    #[test]
    fn backends_default_to_unsupported() {
        struct Plain;
        impl crate::InferenceBackend for Plain {
            fn model_id(&self) -> &str {
                "plain"
            }
            fn generate_stream(
                &mut self,
                _params: &crate::GenerateParams,
                _on_event: &mut dyn FnMut(crate::StreamEvent) -> bool,
            ) -> Result<crate::GenerateStats, String> {
                Ok(crate::GenerateStats::default())
            }
        }
        let mut backend = Plain;
        let selector = CheckpointSelectorDto::Id(1);
        let save =
            SaveCheckpointRequest { tag: None, tier: CheckpointTierDto::KvRestore, pin: false };
        let restore = RestoreCheckpointRequest {
            selector: selector.clone(),
            min_tier: CheckpointTierDto::KvRestore,
            allow_context_fallback: false,
        };
        use crate::InferenceBackend as _;
        assert_eq!(backend.save_checkpoint(&save), Err(CheckpointError::Unsupported));
        assert_eq!(backend.restore_checkpoint(&restore), Err(CheckpointError::Unsupported));
        assert_eq!(backend.list_checkpoints(), Err(CheckpointError::Unsupported));
        assert_eq!(backend.verify_checkpoint(&selector), Err(CheckpointError::Unsupported));
        assert_eq!(backend.unpin_checkpoint(&selector), Err(CheckpointError::Unsupported));
    }
}
