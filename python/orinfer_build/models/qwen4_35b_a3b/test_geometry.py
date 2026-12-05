"""Geometry and checkpoint-mapping contracts for Qwen4-35B-A3B."""

import copy
import unittest

from orinfer_build.models.qwen4_35b_a3b.geometry import (
    CONTRACT,
    CODEC,
    Geometry,
    expected_inventory,
    projection_parts,
    role,
    validate,
)


def text_config():
    text = copy.deepcopy(CONTRACT["supported_text"])
    # PLE table geometry is validated separately and does not appear in
    # `text_keys`, but the adapter still needs it.
    text.update(
        ngram_vocab_size_base=CONTRACT["ple_geometry"]["ngram_vocab_size_base"],
        make_ngram_vocab_size_divisible_by=CONTRACT["ple_geometry"][
            "make_ngram_vocab_size_divisible_by"
        ],
        split_ngram_parts=CONTRACT["ple_geometry"]["split_ngram_parts"],
        max_position_embeddings=1048576,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        mtp_num_hidden_layers=1,
        mtp_use_dedicated_embeddings=False,
        mtp={
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
    )
    return text


def fixture(component="text"):
    return {
        "model_type": "qwen4_moe",
        "text_config": text_config(),
        "vision_config": copy.deepcopy(CONTRACT["supported_vision"]),
        "tie_word_embeddings": False,
        "quantization_config": dict(CODEC, component=component),
    }


class GeometryTests(unittest.TestCase):
    def test_real_checkpoint_dimensions(self):
        g = Geometry(text_config()).validate()
        self.assertEqual(g.hidden, 2048)
        self.assertEqual(g.layers, 40)
        self.assertEqual(g.experts, 256)
        self.assertEqual(g.top_k, 8)
        self.assertEqual(g.intermediate, 512)
        self.assertEqual(g.shared, 512)
        self.assertEqual(g.hc_width, 8192)
        self.assertEqual(g.hc_rank, 256)
        self.assertEqual(g.q_width, 2048)
        self.assertEqual(g.v_width, 4096)
        self.assertEqual(g.conv_channels, 8192)
        self.assertEqual(g.qsa_width, 4096)
        self.assertEqual(g.kv_width, 512)
        self.assertEqual(g.index_query, 512)
        self.assertEqual(g.index_key, 128)
        self.assertEqual(g.ple_width, 128)
        self.assertEqual(g.ple_heads, 16)
        self.assertEqual(g.ple_dilation, 3)
        self.assertEqual(len(g.kv_layers()), 10)
        self.assertEqual(len(g.gdn_layers()), 30)
        self.assertEqual(g.ple_layers, [1])

    def test_inventory_matches_real_checkpoint_shape(self):
        g = Geometry(text_config()).validate()
        names = expected_inventory(g)
        self.assertEqual(len(names), 1466)
        text = "model.language_model."
        self.assertEqual(names[text + "layers.0.linear_attn.in_proj_qkv.weight"], (8192, 2048))
        self.assertEqual(names[text + "layers.0.linear_attn.in_proj_z.weight"], (4096, 2048))
        self.assertEqual(names[text + "layers.3.self_attn.q_proj.weight"], (8192, 2048))
        self.assertEqual(names[text + "layers.3.self_attn.o_proj.weight"], (2048, 4096))
        self.assertEqual(names[text + "layers.3.self_attn.k_proj.weight"], (512, 2048))
        self.assertEqual(names[text + "layers.0.mlp.experts.gate_up_proj"], (256, 1024, 2048))
        self.assertEqual(names[text + "layers.0.mlp.experts.down_proj"], (256, 2048, 512))
        self.assertEqual(names[text + "layers.1.ple.conv1d.weight"], (8192, 1, 4))
        self.assertEqual(names[text + "layers.1.ple.key_proj.weight"], (8192, 2048))
        self.assertEqual(
            names[text + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"],
            (1250028, 128),
        )
        self.assertEqual(names["mtp.pre_fc_norm_hidden.weight"], (8192,))
        self.assertEqual(names["mtp.fc_hidden.weight"], (2048, 2048))
        self.assertEqual(names["model.visual.merger.linear_fc2.weight"], (2048, 4608))
        self.assertEqual(names["model.visual.blocks.0.attn.qkv.weight"], (3456, 1152))

    def test_only_one_ple_layer_is_indexed(self):
        names = expected_inventory(Geometry(text_config()).validate())
        ple = [n for n in names if ".ple." in n]
        layers = {n.split(".")[3] for n in ple}
        self.assertEqual(layers, {"1"})


class RoleTests(unittest.TestCase):
    def test_text_roles_are_unique(self):
        g = Geometry(text_config()).validate()
        roles = {}
        for name in expected_inventory(g):
            if "ple_embedding." in name or name.startswith("model.visual."):
                continue
            self.assertNotIn(role(name), roles, f"duplicate role for {name}")
            roles[role(name)] = name
        self.assertEqual(roles["token_embd.weight"], "model.language_model.embed_tokens.weight")
        self.assertEqual(roles["output.weight"], "lm_head.weight")

    def test_mtp_final_mixer_does_not_collide_with_main_mixer(self):
        main = "model.language_model.hyper_connection_mixer.hc_norm.weight"
        mtp = "mtp.hyper_connection_mixer.hc_norm.weight"
        self.assertEqual(role(main), "output_hc_norm.weight")
        self.assertEqual(role(mtp), "mtp_output_hc_norm.weight")
        self.assertNotEqual(role(main), role(mtp))
        for suffix, expected in [
            ("input_mix_weight_down.weight", "mtp_output_hc_down.weight"),
            ("input_mix_weight_up.weight", "mtp_output_hc_up.weight"),
        ]:
            self.assertEqual(role("mtp.hyper_connection_mixer." + suffix), expected)

    def test_mtp_layer_roles_use_the_text_layer_count(self):
        self.assertEqual(role("mtp.layers.0.self_attn.q_proj.weight"), "blk.40.attn_q.weight")
        self.assertEqual(
            role("mtp.layers.0.mlp.experts.gate_up_proj"), "blk.40.ffn_gate_up_exps.weight"
        )
        self.assertEqual(
            role("model.language_model.layers.39.self_attn.q_proj.weight"),
            "blk.39.attn_q.weight",
        )

    def test_vision_is_a_separate_namespace(self):
        with self.assertRaises(ValueError):
            role("model.visual.blocks.0.attn.proj.weight")


class ProjectionSplitTests(unittest.TestCase):
    def test_gdn_qkv_slices_cover_every_channel_in_order(self):
        g = Geometry(text_config()).validate()
        parts = projection_parts(g, 0, "gdn")
        self.assertEqual(
            parts,
            [
                ("query", 0, 2048),
                ("key", 2048, 4096),
                ("value", 4096, 8192),
            ],
        )
        self.assertEqual(parts[-1][2], g.conv_channels)

    def test_qsa_query_and_gate_are_interleaved_per_head(self):
        g = Geometry(text_config()).validate()
        parts = projection_parts(g, 3, "qsa")
        self.assertEqual(len(parts), 2 * g.q_heads)
        self.assertEqual(
            parts[:4],
            [
                ("query", 0, 256),
                ("output_gate", 256, 512),
                ("query", 512, 768),
                ("output_gate", 768, 1024),
            ],
        )
        self.assertEqual(parts[-1], ("output_gate", 7936, 8192))
        queries = [p for p in parts if p[0] == "query"]
        gates = [p for p in parts if p[0] == "output_gate"]
        self.assertEqual(sum(b - a for _, a, b in queries), g.qsa_width)
        self.assertEqual(sum(b - a for _, a, b in gates), g.qsa_width)

    def test_indexer_slices_cover_the_fused_projection(self):
        g = Geometry(text_config()).validate()
        parts = projection_parts(g, 3, "index")
        self.assertEqual(parts, [("index_query", 0, 512), ("index_key", 512, 640)])
        self.assertEqual(parts[-1][2], g.index_query + g.index_key)

    def test_unknown_kind_is_rejected(self):
        g = Geometry(text_config()).validate()
        with self.assertRaises(ValueError):
            projection_parts(g, 0, "mlp")


class ConfigValidationTests(unittest.TestCase):
    def test_accepts_the_checkpoint_and_capacity_bounds(self):
        for component in ("text", "mtp"):
            for capacity in (1, 512, 2048, 8192, 262144):
                validate(fixture(component), capacity)
        for capacity in (0, 262145, True, 512.0):
            with self.assertRaises(ValueError):
                validate(fixture(), capacity)
        config = fixture()
        config["text_config"]["max_position_embeddings"] = 2048
        with self.assertRaises(ValueError):
            validate(config, 8192)

    def test_flash_next_dimensions_are_rejected(self):
        changes = {
            "hidden_size": 2560,
            "hc_lowrank": 320,
            "num_hidden_layers": 48,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "linear_num_value_heads": 48,
            "num_attention_heads": 24,
            "ple_embed_dim": 2560,
            "model_type": "qwen4_exp_text",
        }
        for key, value in changes.items():
            with self.subTest(key=key):
                config = fixture()
                config["text_config"][key] = value
                with self.assertRaises(ValueError):
                    validate(config, 512)

    def test_other_architecture_or_codec_is_rejected(self):
        for model_type in ("qwen4_exp", "qwen4_moe_text", "qwen4"):
            config = fixture()
            config["model_type"] = model_type
            with self.assertRaises(ValueError):
                validate(config, 512)
        for key, value in {
            "version": True,
            "basis": "other",
            "compute_dtype": "a4",
            "expert_rotation": "none",
            "component": "vision",
        }.items():
            config = fixture()
            config["quantization_config"][key] = value
            with self.assertRaises(ValueError):
                validate(config, 512)

    def test_rope_and_routing_must_match_the_checkpoint(self):
        for rope in (
            {"rope_theta": 10000, "partial_rotary_factor": 0.25, "rope_type": "default"},
            {"rope_theta": 10000000, "partial_rotary_factor": 0.5, "rope_type": "default"},
        ):
            config = fixture()
            config["text_config"]["rope_parameters"].update(rope)
            with self.assertRaises(ValueError):
                validate(config, 512)

        for key, value in {
            "mtp_use_dedicated_embeddings": True,
            "mtp_num_hidden_layers": 2,
            "mtp": {"layer_types": ["linear_attention"]},
            "norm_topk_prob": False,
        }.items():
            config = fixture()
            config["text_config"][key] = value
            with self.assertRaises(ValueError):
                validate(config, 512)

    def test_tied_embeddings_are_rejected(self):
        config = fixture()
        config["tie_word_embeddings"] = True
        with self.assertRaises(ValueError):
            validate(config, 512)


if __name__ == "__main__":
    unittest.main()


class RecipeGeometryTests(unittest.TestCase):
    def manifest(self, layers, ple_layer, attention_every=4):
        kinds = [
            "full_attention" if i % attention_every == attention_every - 1 else "linear_attention"
            for i in range(layers)
        ]
        programs = {"prefill": []}
        for layer in range(layers):
            programs[f"prefill/layer{layer}/k0"] = []
            if layer == ple_layer:
                programs[f"prefill/layer{layer}/ple/k0"] = []
        return {"programs": programs, "batch_layout": {"layers": kinds}}

    def test_recovers_both_families_without_restating_layer_counts(self):
        from orinfer_build.models.qwen4_35b_a3b.geometry import recipe_geometry

        for layers, ple in ((48, 1), (40, 1)):
            g = recipe_geometry(self.manifest(layers, ple))
            self.assertEqual(g["layers"], layers)
            self.assertEqual(sum(g["attention"]), layers // 4)
            self.assertEqual(g["ple_layers"], [ple])

    def test_noncontiguous_or_uncovered_layers_are_rejected(self):
        from orinfer_build.models.qwen4_35b_a3b.geometry import recipe_geometry

        sparse = {
            "programs": {"prefill/layer0/k0": [], "prefill/layer2/k0": []},
            "batch_layout": {"layers": ["linear_attention"] * 3},
        }
        with self.assertRaises(ValueError):
            recipe_geometry(sparse)
        with self.assertRaises(ValueError):
            recipe_geometry({"programs": {}, "batch_layout": {"layers": []}})
        with self.assertRaises(ValueError):
            recipe_geometry({"programs": {"prefill/layer0/k0": []}, "batch_layout": {"layers": []}})
