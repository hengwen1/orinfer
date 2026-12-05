use super::*;

fn request(text: serde_json::Value) -> CreateRequest {
    serde_json::from_value(serde_json::json!({
        "config": {"text_config": text},
        "architecture": "flash_next",
        "compute_policy": "int8_quality",
        "expected_signature": {},
        "metadata": {
            "schema_version": 1, "target": "sm_87", "model": "test",
            "chunk_tokens": 4096, "max_context": 262144, "vocab": 32,
            "toolchain": {}, "buffers": [], "reset_buffers": [],
            "input": "i", "token": "t", "status": "s", "logits": "l",
            "position": "p", "weight_bytes": 0, "weight_parameters": 0,
            "weight_scope": "test"
        },
        "prefill_profiles": []
    }))
    .unwrap()
}

fn qwen4_35b() -> serde_json::Value {
    let layer_types = (0..40)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
        "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512, "hc_count": 4, "hc_lowrank": 256,
        "head_dim": 256, "num_attention_heads": 16, "num_key_value_heads": 2,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "ple_embed_dim": 2048, "ngram_size": 3,
        "heads_per_ngram": 8, "indexer_n_heads": 4, "indexer_kv_heads": 1,
        "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "vocab_size": 248320, "ple_layer_ids": [2], "layer_types": layer_types
    })
}

#[test]
fn qwen4_35b_derives_checkpoint_dimensions() {
    let g = Qwen4::read(&request(qwen4_35b())).unwrap();
    g.validate().unwrap();
    assert_eq!(g.layers, 40);
    assert_eq!(g.hidden, 2048);
    assert_eq!(g.hc_width(), 8192);
    assert_eq!(g.hc_rank, 256);
    assert_eq!(g.gdn_qk_width(), 2048);
    assert_eq!(g.gdn_v_width(), 4096);
    assert_eq!(g.conv_channels(), 8192);
    assert_eq!(g.qsa_width(), 4096);
    assert_eq!(g.kv_width(), 512);
    assert_eq!(g.index_query(), 512);
    assert_eq!(g.index_key(), 128);
    assert_eq!(g.ple_width(), 128);
    assert_eq!(g.ple_heads(), 16);
    assert_eq!(g.ple_layers, vec![1]);
    assert_eq!(g.mtp_layer(), 40);
    assert_eq!(g.attention.iter().filter(|&&a| a).count(), 10);
}

#[test]
fn flash_next_derives_its_own_dimensions() {
    let mut text = qwen4_35b();
    text["hidden_size"] = serde_json::json!(2560);
    text["num_hidden_layers"] = serde_json::json!(48);
    text["num_experts"] = serde_json::json!(512);
    text["num_experts_per_tok"] = serde_json::json!(10);
    text["moe_intermediate_size"] = serde_json::json!(640);
    text["shared_expert_intermediate_size"] = serde_json::json!(640);
    text["hc_lowrank"] = serde_json::json!(320);
    text["num_attention_heads"] = serde_json::json!(24);
    text["linear_num_value_heads"] = serde_json::json!(48);
    text["ple_embed_dim"] = serde_json::json!(2560);
    text["layer_types"] = serde_json::json!(
        (0..48)
            .map(|i| if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>()
    );
    let g = Qwen4::read(&request(text)).unwrap();
    g.validate().unwrap();
    assert_eq!(g.layers, 48);
    assert_eq!(g.hc_width(), 10240);
    assert_eq!(g.conv_channels(), 10240);
    assert_eq!(g.qsa_width(), 6144);
    assert_eq!(g.ple_width(), 160);
    assert_eq!(g.mtp_layer(), 48);
}

#[test]
fn unrepresentable_geometry_is_rejected() {
    for (key, value) in [
        ("hidden_size", serde_json::json!(2047)),
        ("ple_embed_dim", serde_json::json!(1920)),
        ("num_experts_per_tok", serde_json::json!(300)),
        ("indexer_budget", serde_json::json!(2050)),
    ] {
        let mut text = qwen4_35b();
        text[key] = value;
        let g = Qwen4::read(&request(text)).unwrap();
        assert!(g.validate().is_err(), "{key} should be rejected");
    }
    let mut text = qwen4_35b();
    text["layer_types"] = serde_json::json!(["linear_attention"]);
    assert!(Qwen4::read(&request(text)).is_err());
    let mut text = qwen4_35b();
    text["ple_layer_ids"] = serde_json::json!([0]);
    assert!(Qwen4::read(&request(text)).is_err());
}

#[test]
fn flash_next_fixture_matches_the_decode_fixture() {
    let g = Qwen4::flash_next_fixture();
    assert_eq!(g.hidden, 2560);
    assert_eq!(g.conv_channels(), 10240);
    assert_eq!(g.hc_streams, 4);
    assert_eq!(g.hc_rank, 320);
    assert_eq!(g.gdn_qk_width(), 2048);
    assert_eq!(g.gdn_v_width(), 6144);
}

#[test]
fn recipe_stages_cover_every_layer_for_both_families() {
    for (layers, ple_layer) in [(48usize, 1usize), (40, 1)] {
        let g = if layers == 40 {
            Qwen4::qwen4_35b_fixture()
        } else {
            Qwen4::flash_next_fixture()
        };
        assert_eq!(g.layers, layers);
        let stages = crate::flash_next::batching::stages(&g);
        let pre: Vec<_> = stages
            .iter()
            .filter(|(name, _)| name.contains("/pre"))
            .collect();
        assert_eq!(
            pre.len(),
            layers,
            "{layers}-layer recipe must cover every layer"
        );
        let ple: Vec<_> = stages.iter().filter(|(n, _)| n.ends_with("/ple")).collect();
        assert_eq!(ple.len(), 1, "exactly one PLE section");
        assert_eq!(ple[0].0, format!("layer{ple_layer}/ple"));
        // Private sections differ by mixer: QSA layers hold KV/index state.
        for (name, count) in &stages {
            let Some(rest) = name.strip_prefix("layer") else {
                continue;
            };
            let layer: usize = rest.split('/').next().unwrap().parse().unwrap();
            if name.ends_with("/private") {
                let want = if g.is_attention(layer) {
                    19
                } else if Some(layer) == g.ple_layers.first().copied() {
                    4
                } else {
                    2
                };
                assert_eq!(*count, want, "{name} private slot count");
            }
        }
    }
}
