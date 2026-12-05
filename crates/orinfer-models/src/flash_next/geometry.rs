//! Checkpoint-derived geometry shared by the Qwen4 execution recipe.
//!
//! Flash Next (Qwen startups Qwen4Exp) and Qwen4-35B-A3B (Qwen4Moe) are the same
//! architecture at different dimensions. Every shape and layer count below is
//! read from the checkpoint `text_config`; no module may hardcode a width, a
//! rank, an expert count or a layer index.

#![allow(dead_code)]

// Consumed by the parameterized recipe as it lands; keep the full surface
// available so no module has to re-derive a shape locally.
use crate::{CreateRequest, artifact::Result};

/// Qwen4 geometry for one checkpoint, validated at creation.
#[derive(Clone, Debug)]
pub struct Qwen4 {
    pub layers: usize,
    pub hidden: usize,
    pub experts: usize,
    pub top_k: usize,
    pub intermediate: usize,
    pub shared: usize,
    pub hc_streams: usize,
    pub hc_rank: usize,
    pub head_dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub taps: usize,
    pub ple_dim: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub index_heads: usize,
    pub index_kv_heads: usize,
    pub index_dim: usize,
    pub index_compress: usize,
    pub index_budget: usize,
    pub vocab: usize,
    pub ple_layers: Vec<usize>,
    /// `true` where the mixer is sparse attention rather than GDN.
    pub attention: Vec<bool>,
}

fn usize_at(value: &serde_json::Value, key: &str) -> Result<usize> {
    value[key]
        .as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| format!("Missing or invalid Qwen4 text_config.{key}"))
}

impl Qwen4 {
    pub fn read(request: &CreateRequest) -> Result<Self> {
        let text = &request.config["text_config"];
        let layers = usize_at(text, "num_hidden_layers")?;
        let kinds = text["layer_types"]
            .as_array()
            .ok_or("Missing Qwen4 layer_types")?;
        if kinds.len() != layers {
            return Err("Qwen4 layer_types must cover every layer".into());
        }
        let attention = kinds
            .iter()
            .map(|kind| match kind.as_str() {
                Some("linear_attention") => Ok(false),
                Some("full_attention") | Some("indexed_attention") => Ok(true),
                _ => Err("Unknown Qwen4 mixer kind".into()),
            })
            .collect::<Result<Vec<_>>>()?;
        // The official checkpoint publishes 0-based `ple_layer_ids`; ninfer's
        // converter maps them to 1-based. The real tensors live at index-1.
        let ple_layers = text["ple_layer_ids"]
            .as_array()
            .ok_or("Missing Qwen4 ple_layer_ids")?
            .iter()
            .map(|layer| {
                layer
                    .as_u64()
                    .filter(|&n| n >= 1 && (n as usize) <= layers)
                    .map(|n| n as usize - 1)
                    .ok_or_else(|| "Invalid Qwen4 PLE layer index".to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            hidden: usize_at(text, "hidden_size")?,
            experts: usize_at(text, "num_experts")?,
            top_k: usize_at(text, "num_experts_per_tok")?,
            intermediate: usize_at(text, "moe_intermediate_size")?,
            shared: usize_at(text, "shared_expert_intermediate_size")?,
            hc_streams: usize_at(text, "hc_count")?,
            hc_rank: usize_at(text, "hc_lowrank")?,
            head_dim: usize_at(text, "head_dim")?,
            q_heads: usize_at(text, "num_attention_heads")?,
            kv_heads: usize_at(text, "num_key_value_heads")?,
            k_heads: usize_at(text, "linear_num_key_heads")?,
            v_heads: usize_at(text, "linear_num_value_heads")?,
            k_dim: usize_at(text, "linear_key_head_dim")?,
            v_dim: usize_at(text, "linear_value_head_dim")?,
            taps: usize_at(text, "linear_conv_kernel_dim")?,
            ple_dim: usize_at(text, "ple_embed_dim")?,
            ngram: usize_at(text, "ngram_size")?,
            heads_per_ngram: usize_at(text, "heads_per_ngram")?,
            index_heads: usize_at(text, "indexer_n_heads")?,
            index_kv_heads: usize_at(text, "indexer_kv_heads")?,
            index_dim: usize_at(text, "indexer_head_dim")?,
            index_compress: usize_at(text, "indexer_compress_ratio")?,
            index_budget: usize_at(text, "indexer_budget")?,
            vocab: usize_at(text, "vocab_size")?,
            ple_layers,
            attention,
        })
    }
}

impl Qwen4 {
    /// Number of feature streams the hyper-connection carries.
    pub fn hc_width(&self) -> usize {
        self.hc_streams * self.hidden
    }
    /// GDN Q/K width (both are `k_heads * k_dim`).
    pub fn gdn_qk_width(&self) -> usize {
        self.k_heads * self.k_dim
    }
    /// GDN value/Z width.
    pub fn gdn_v_width(&self) -> usize {
        self.v_heads * self.v_dim
    }
    /// GDN convolution channel count (`[Q|K|V]`).
    pub fn conv_channels(&self) -> usize {
        2 * self.gdn_qk_width() + self.gdn_v_width()
    }
    /// QSA query (and output-gate) width.
    pub fn qsa_width(&self) -> usize {
        self.q_heads * self.head_dim
    }
    /// QSA key/value width.
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Indexer query width.
    pub fn index_query(&self) -> usize {
        self.index_heads * self.index_dim
    }
    /// Indexer key width.
    pub fn index_key(&self) -> usize {
        self.index_kv_heads * self.index_dim
    }
    /// PLE row count per n-gram head.
    pub fn ple_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
    /// PLE row width (`ple_dim / heads`).
    pub fn ple_width(&self) -> usize {
        self.ple_dim / self.ple_heads()
    }
    /// MTP state buffers are keyed by the last main layer index.
    pub fn mtp_layer(&self) -> usize {
        self.layers
    }

    pub fn is_attention(&self, layer: usize) -> bool {
        self.attention.get(layer).copied().unwrap_or(false)
    }

    /// Validate the representable bounds the kernels and states rely on.
    pub fn validate(&self) -> Result<()> {
        let mut problems: Vec<&str> = vec![];
        if self.layers == 0 || self.hidden == 0 || self.experts == 0 || self.intermediate == 0 {
            problems.push("Qwen4 geometry has a zero dimension");
        }
        if !self.v_heads.is_multiple_of(self.k_heads) || !self.q_heads.is_multiple_of(self.kv_heads)
        {
            problems.push("Qwen4 attention head counts must divide");
        }
        // The HC stream width is a Q4/W8 projection input, so it must be a
        // multiple of 128. The low rank is an output width and is free
        // (Flash Next uses 320).
        if !self.hc_width().is_multiple_of(128) {
            problems.push("Qwen4 HC stream width must be a multiple of 128");
        }
        if !self.intermediate.is_multiple_of(128) || !self.shared.is_multiple_of(128) {
            problems.push("Qwen4 MoE intermediate sizes must be multiples of 128");
        }
        if !self.gdn_qk_width().is_multiple_of(128) || !self.gdn_v_width().is_multiple_of(128) {
            problems.push("Qwen4 GDN widths must be multiples of 128");
        }
        if !self.qsa_width().is_multiple_of(128) || !self.kv_width().is_multiple_of(128) {
            problems.push("Qwen4 QSA widths must be multiples of 128");
        }
        if !self.index_budget.is_multiple_of(self.index_compress) {
            problems.push("Qwen4 indexer budget must contain whole compressed blocks");
        }
        // Paley20 x Walsh covers 160 and 2560; 128 uses block-128.
        if !matches!(self.ple_width(), 128 | 160) {
            problems.push("Qwen4 PLE row width must be 128 or 160");
        }
        if self.ple_layers.len() > 1 {
            problems.push("Qwen4 supports at most one PLE layer");
        }
        if self.top_k > self.experts {
            problems.push("Qwen4 selected experts exceed the expert count");
        }
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;

#[cfg(test)]
impl Qwen4 {
    /// Flash Next dimensions used by the recipe's own unit fixtures.
    pub fn flash_next_fixture() -> Self {
        Self::read(&fixture_request(48)).unwrap()
    }

    /// Qwen4-35B-A3B dimensions, for tests that exercise the new geometry.
    pub fn qwen4_35b_fixture() -> Self {
        Self::read(&fixture_request(40)).unwrap()
    }
}

/// A minimal creation request carrying only `text_config` for tests.
#[cfg(test)]
pub(crate) fn fixture_request(layers: usize) -> CreateRequest {
    let qwen4_35b = layers == 40;
    let (hidden, experts, top_k, intermediate, rank) = if qwen4_35b {
        (2048, 256, 8, 512, 256)
    } else {
        (2560, 512, 10, 640, 320)
    };
    serde_json::from_value(serde_json::json!({
        "config": {"text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_experts": experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": intermediate,
            "shared_expert_intermediate_size": intermediate,
            "hc_count": 4,
            "hc_lowrank": rank,
            "head_dim": 256,
            "num_attention_heads": if qwen4_35b { 16 } else { 24 },
            "num_key_value_heads": 2,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": if qwen4_35b { 32 } else { 48 },
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "ple_embed_dim": hidden,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "vocab_size": 248320,
            "ple_layer_ids": [2],
            "layer_types": (0..layers)
                .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>()
        }},
        "architecture": "flash_next",
        "compute_policy": "int8_quality",
        "expected_signature": {},
        "metadata": {
            "schema_version": 1, "target": "sm_87", "model": "test",
            "chunk_tokens": 4096, "max_context": 262144, "vocab": 16,
            "toolchain": {}, "buffers": [], "reset_buffers": [],
            "input": "i", "token": "t", "status": "s", "logits": "l",
            "position": "p", "weight_bytes": 0, "weight_parameters": 0,
            "weight_scope": "test"
        },
        "prefill_profiles": []
    }))
    .unwrap()
}
