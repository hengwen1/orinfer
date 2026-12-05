"""Qwen4-35B-A3B config contract and geometry derivation.

Offline single source of truth for the Qwen4Moe (``qwen4_moe_text`` VitE) checkpoint
layout. Mirrors the verified mapping in ``ninfer/tools/convert/qwen4.py`` and is
checked against the real Qwen/Qwen4-35B-A3B tensor inventory before any weight is read.
"""

import json

from orinfer_build.common.paths import ROOT


CONTRACT = json.loads((ROOT / "configs/architecture-contract.json").read_text())["families"][
    "qwen4_35b_a3b"
]

CODEC = {
    "quant_method": "orinfer_e8p_int8",
    "version": 1,
    "basis": "integer-e8p-spread29-v1",
    "expert_rotation": "signed-block128",
    "embedding_rotation": "paley20-walsh8",
    "compute_dtype": "int8_quality",
}

MTP_SCALARS = (
    "fc_embedding.weight",
    "fc_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


class Geometry:
    """Every shape the adapter needs, derived from ``text_config`` alone."""

    def __init__(self, text):
        self.text = text
        self.hidden = text["hidden_size"]
        self.layers = text["num_hidden_layers"]
        self.experts = text["num_experts"]
        self.top_k = text["num_experts_per_tok"]
        self.intermediate = text["moe_intermediate_size"]
        self.shared = text["shared_expert_intermediate_size"]
        self.hc_streams = text["hc_count"]
        self.hc_rank = text["hc_lowrank"]
        self.head_dim = text["head_dim"]
        self.q_heads = text["num_attention_heads"]
        self.kv_heads = text["num_key_value_heads"]
        self.k_heads = text["linear_num_key_heads"]
        self.v_heads = text["linear_num_value_heads"]
        self.k_dim = text["linear_key_head_dim"]
        self.v_dim = text["linear_value_head_dim"]
        self.taps = text["linear_conv_kernel_dim"]
        self.ple_dim = text["ple_embed_dim"]
        self.ngram = text["ngram_size"]
        self.heads_per_ngram = text["heads_per_ngram"]
        self.split = text["split_ngram_parts"]
        self.ple_conv = text["ple_conv_kernel_size"]
        self.index_heads = text["indexer_n_heads"]
        self.index_kv_heads = text["indexer_kv_heads"]
        self.index_dim = text["indexer_head_dim"]
        self.compress = text["indexer_compress_ratio"]
        self.budget = text["indexer_budget"]
        self.vocab = text["vocab_size"]
        # The official checkpoint publishes 0-based `ple_layer_ids`; ninfer's converter
        # converts them to 1-based. The real tensors live at layer index 1.
        self.ple_layers = [layer - 1 for layer in text["ple_layer_ids"]]
        self.layer_types = list(text["layer_types"])

        self.hc_width = self.hc_streams * self.hidden
        self.q_width = self.k_heads * self.k_dim
        self.k_width = self.k_heads * self.k_dim
        self.v_width = self.v_heads * self.v_dim
        self.conv_channels = 2 * self.q_width + self.v_width
        self.qsa_width = self.q_heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.index_query = self.index_heads * self.index_dim
        self.index_key = self.index_kv_heads * self.index_dim
        self.ple_heads = (self.ngram - 1) * self.heads_per_ngram
        self.ple_width = self.ple_dim // self.ple_heads
        self.ple_dilation = self.ngram

    def qsa_layer(self, layer):
        return self.layer_types[layer] != "linear_attention"

    def kv_layers(self):
        return [i for i in range(self.layers) if self.qsa_layer(i)]

    def gdn_layers(self):
        return [i for i in range(self.layers) if not self.qsa_layer(i)]

    def ple_shard_rows(self):
        geometry = CONTRACT["ple_geometry"]
        return geometry["shard_rows"]

    def validate(self):
        """Reject any geometry the native adapter cannot represent."""
        problems = []
        if len(self.layer_types) != self.layers:
            problems.append("layer_types does not cover every layer")
        if self.v_heads % self.k_heads:
            problems.append("GDN value heads must divide by key heads")
        if self.qsa_width % 128 or self.kv_width % 128:
            problems.append("QSA widths must be multiples of 128")
        if self.q_width != self.k_width:
            problems.append("GDN Q/K widths differ")
        if self.conv_channels % 128:
            problems.append("GDN convolution channels must be a multiple of 128")
        if self.hc_rank % 128 or self.hc_width % 128:
            problems.append("HC rank and stream width must be multiples of 128")
        if self.intermediate % 128 or self.shared % 128:
            problems.append("MoE intermediate sizes must be multiples of 128")
        if self.ple_width != self.ple_dim // self.ple_heads or self.ple_dim % self.ple_heads:
            problems.append("PLE head geometry differs from its embedding width")
        if self.ple_width not in (128, 160):
            problems.append("PLE row width must be 128 or 160")
        if self.budget % self.compress:
            problems.append("indexer budget must contain whole compressed blocks")
        if len(self.ple_layers) > 1:
            problems.append("at most one PLE layer is supported")
        for layer in self.ple_layers:
            if not 0 <= layer < self.layers:
                problems.append("PLE layer outside the model")
        if problems:
            raise ValueError("; ".join(problems))
        return self


def validate(config, capacity):
    """Reject unsupported semantics before allocating weights or CUDA state."""
    if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
        raise ValueError("Qwen4-35B-A3B requires a qwen4_moe configuration")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Qwen4-35B-A3B text_config required")
    for key, expected in CONTRACT["supported_text"].items():
        actual = text.get(key)
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"Unsupported Qwen4-35B-A3B text_config.{key}: {actual!r}")
    rope = text.get("rope_parameters", {})
    if not isinstance(rope, dict) or any(
        rope.get(k) != v for k, v in CONTRACT["supported_rope"].items()
    ):
        raise ValueError("Unsupported Qwen4-35B-A3B RoPE parameters")
    if rope.get("mrope_interleaved") is not True or rope.get("mrope_section") != [11, 11, 10]:
        raise ValueError("Qwen4-35B-A3B requires interleaved MRoPE sections [11,11,10]")
    if text.get("norm_topk_prob", True) is not True:
        raise ValueError("Qwen4-35B-A3B requires normalized top-k routing")
    maximum = text.get("max_position_embeddings")
    if (
        type(maximum) is not int
        or maximum < 1
        or type(capacity) is not int
        or not 1 <= capacity <= min(maximum, 262144)
    ):
        raise ValueError("Context exceeds checkpoint/native 262144 limit")
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        raise ValueError("Qwen4-35B-A3B quantization_config required")
    for key, value in CODEC.items():
        if quant.get(key) != value or type(quant.get(key)) is not type(value):
            raise ValueError(f"Unsupported Qwen4-35B-A3B quantization_config.{key}")
    component = quant.get("component", "text")
    if component not in ("text", "mtp"):
        raise ValueError("Unsupported Qwen4-35B-A3B checkpoint component")
    mtp = text.get("mtp", {})
    if (
        not isinstance(mtp, dict)
        or text.get("mtp_num_hidden_layers") != 1
        or mtp.get("num_hidden_layers") != 1
        or mtp.get("layer_types") != ["full_attention"]
        or mtp.get("rope_theta") != 10000000
        or mtp.get("hybrid") is not True
        or mtp.get("mtp_use_hidden_state_from_layer") is not None
        or text.get("mtp_use_dedicated_embeddings") is not False
    ):
        raise ValueError("Only the shared one-layer Qwen4-35B-A3B MTP is supported")
    if config.get("tie_word_embeddings") is not False:
        raise ValueError("Qwen4-35B-A3B does not tie embeddings")
    return Geometry(text).validate()


TEXT = "model.language_model."
VISUAL = "model.visual."
MTP = "mtp."


def _rows(shape, begin, end):
    """A contiguous row slice of the first axis."""
    return (shape[0], shape[1]) if begin == 0 and end == shape[0] else (end - begin, shape[1])


def expected_inventory(geometry):
    """Exact tensor-name -> shape map implied by the geometry.

    Derived from ``ninfer/tools/convert/qwen4.py``. Any real checkpoint whose
    inventory differs is rejected before a single byte is read.
    """
    g = geometry
    h = g.hidden
    e = g.experts
    i = g.intermediate
    s = g.shared
    names = {}

    names[TEXT + "embed_tokens.weight"] = (g.vocab, h)
    names["lm_head.weight"] = (g.vocab, h)

    def hc(prefix, inject):
        names[prefix + "hc_norm.weight"] = (g.hc_width,)
        names[prefix + "input_mix_weight_down.weight"] = (g.hc_rank, g.hc_width)
        names[prefix + "input_mix_weight_up.weight"] = (g.hc_width, g.hc_rank)
        if inject:
            names[prefix + "block_inject_weight.weight"] = (g.hc_streams, g.hc_width)

    hc(TEXT + "hyper_connection_mixer.", False)

    def gdn(layer):
        p = f"{TEXT}layers.{layer}.linear_attn."
        names[p + "A_log"] = (g.v_heads,)
        names[p + "conv1d.weight"] = (g.conv_channels, 1, g.taps)
        names[p + "dt_bias"] = (g.v_heads,)
        names[p + "in_proj_a.weight"] = (g.v_heads, h)
        names[p + "in_proj_b.weight"] = (g.v_heads, h)
        names[p + "in_proj_qkv.weight"] = (g.conv_channels, h)
        names[p + "in_proj_z.weight"] = (g.v_width, h)
        names[p + "norm.weight"] = (g.v_dim,)
        names[p + "out_proj.weight"] = (h, g.v_width)

    def qsa(prefix):
        names[prefix + "self_attn.indexer.index_qk_proj.weight"] = (
            g.index_query + g.index_key,
            h,
        )
        names[prefix + "self_attn.indexer.k_layernorm.weight"] = (g.index_dim,)
        names[prefix + "self_attn.indexer.q_layernorm.weight"] = (g.index_dim,)
        names[prefix + "self_attn.k_norm.weight"] = (g.head_dim,)
        names[prefix + "self_attn.k_proj.weight"] = (g.kv_width, h)
        names[prefix + "self_attn.o_proj.weight"] = (h, g.qsa_width)
        names[prefix + "self_attn.q_norm.weight"] = (g.head_dim,)
        names[prefix + "self_attn.q_proj.weight"] = (2 * g.qsa_width, h)
        names[prefix + "self_attn.v_proj.weight"] = (g.kv_width, h)

    def moe(prefix):
        names[prefix + "mlp.experts.gate_up_proj"] = (e, 2 * i, h)
        names[prefix + "mlp.experts.down_proj"] = (e, h, i)
        names[prefix + "mlp.gate.weight"] = (e, h)
        names[prefix + "mlp.shared_expert.down_proj.weight"] = (h, s)
        names[prefix + "mlp.shared_expert.gate_proj.weight"] = (s, h)
        names[prefix + "mlp.shared_expert.up_proj.weight"] = (s, h)
        names[prefix + "mlp.shared_expert_gate.weight"] = (1, h)

    def ple(layer):
        p = f"{TEXT}layers.{layer}.ple."
        names[p + "conv1d.weight"] = (g.hc_width, 1, g.ple_conv)
        names[p + "key_proj.weight"] = (g.hc_width, g.ple_dim)
        names[p + "norm_conv.weight"] = (g.hc_width,)
        names[p + "norm_key.weight"] = (g.hc_width,)
        names[p + "norm_query.weight"] = (g.hc_width,)
        names[p + "value_proj.weight"] = (h, g.ple_dim)
        base = p + "ple_embedding."
        names[base + "layer_multipliers"] = (g.ngram,)
        names[base + "ngram_heads_offsets"] = (g.ple_heads,)
        names[base + "ngram_heads_vocab_sizes"] = (g.ple_heads,)
        for shard in range(g.split):
            names[base + f"ngram_embedding.shard_{shard}.weight"] = (
                g.ple_shard_rows(),
                g.ple_width,
            )

    for layer in range(g.layers):
        p = f"{TEXT}layers.{layer}."
        hc(p + "attn_hyper_connection.", True)
        hc(p + "mlp_hyper_connection.", True)
        if g.qsa_layer(layer):
            qsa(p)
        else:
            gdn(layer)
        moe(p)
        if layer in g.ple_layers:
            ple(layer)

    hc(MTP + "hyper_connection_mixer.", False)
    for field in MTP_SCALARS:
        names[MTP + field] = (h,) if "norm" in field else (h, h)
    names[MTP + "pre_fc_norm_hidden.weight"] = (g.hc_width,)
    names[MTP + "layers.0.attn_hyper_connection.hc_norm.weight"] = (g.hc_width,)
    names[MTP + "layers.0.attn_hyper_connection.block_inject_weight.weight"] = (
        g.hc_streams,
        g.hc_width,
    )
    names[MTP + "layers.0.attn_hyper_connection.input_mix_weight_down.weight"] = (
        g.hc_rank,
        g.hc_width,
    )
    names[MTP + "layers.0.attn_hyper_connection.input_mix_weight_up.weight"] = (
        g.hc_width,
        g.hc_rank,
    )
    qsa(MTP + "layers.0.")
    hc(MTP + "layers.0.mlp_hyper_connection.", True)
    moe(MTP + "layers.0.")

    for layer in range(27):
        p = f"{VISUAL}blocks.{layer}."
        names[p + "attn.proj.bias"] = (1152,)
        names[p + "attn.proj.weight"] = (1152, 1152)
        names[p + "attn.qkv.bias"] = (3456,)
        names[p + "attn.qkv.weight"] = (3456, 1152)
        names[p + "mlp.linear_fc1.bias"] = (4304,)
        names[p + "mlp.linear_fc1.weight"] = (4304, 1152)
        names[p + "mlp.linear_fc2.bias"] = (1152,)
        names[p + "mlp.linear_fc2.weight"] = (1152, 4304)
        for norm in ("norm1", "norm2"):
            names[p + norm + ".bias"] = (1152,)
            names[p + norm + ".weight"] = (1152,)
    names[VISUAL + "merger.linear_fc1.bias"] = (4608,)
    names[VISUAL + "merger.linear_fc1.weight"] = (4608, 4608)
    names[VISUAL + "merger.linear_fc2.bias"] = (h,)
    names[VISUAL + "merger.linear_fc2.weight"] = (h, 4608)
    names[VISUAL + "merger.norm.bias"] = (1152,)
    names[VISUAL + "merger.norm.weight"] = (1152,)
    names[VISUAL + "patch_embed.proj.bias"] = (1152,)
    names[VISUAL + "patch_embed.proj.weight"] = (1152, 3, 2, 16, 16)
    names[VISUAL + "pos_embed.weight"] = (2304, 1152)
    return names


_MTP_FINAL_HC = {
    "hc_norm.weight": "mtp_output_hc_norm.weight",
    "input_mix_weight_down.weight": "mtp_output_hc_down.weight",
    "input_mix_weight_up.weight": "mtp_output_hc_up.weight",
}


def role(name, layers=None):
    """Checkpoint tensor name -> native role name.

    Text and vision reuse Flash Next's geometry-independent map. The MTP final
    mixer is renamed so it cannot collide with the Main final mixer: both are
    ``[4*H]`` norms and ``[r,4*H]``/``[4*H,r]`` mixes with identical geometry
    but distinct weights. The MTP pseudo-layer index is the text layer count
    (40), never Flash Next's literal 48.
    """
    from orinfer_build.models.flash_next.roles import role as flash_role

    mtp_layer = CONTRACT["supported_text"]["num_hidden_layers"] if layers is None else layers
    prefix = "mtp.hyper_connection_mixer."
    if name.startswith(prefix):
        return _MTP_FINAL_HC[name[len(prefix) :]]
    return flash_role(name, mtp_layer=mtp_layer)


def projection_parts(geometry, layer, kind):
    """Row slices of a fused checkpoint projection, in native role order.

    Qwen4 stores GDN ``in_proj_qkv`` as ``[Q|K|V]`` and QSA ``q_proj`` as
    interleaved ``(query, output_gate)`` per head. Both must be split by role
    before packing; the source rows are never reordered here.
    """
    g = geometry
    if kind == "gdn":
        return [
            ("query", 0, g.q_width),
            ("key", g.q_width, 2 * g.q_width),
            ("value", 2 * g.q_width, g.conv_channels),
        ]
    if kind == "qsa":
        parts = []
        for head in range(g.q_heads):
            begin = head * 2 * g.head_dim
            parts.append(("query", begin, begin + g.head_dim))
            parts.append(("output_gate", begin + g.head_dim, begin + 2 * g.head_dim))
        return parts
    if kind == "index":
        return [
            ("index_query", 0, g.index_query),
            ("index_key", g.index_query, g.index_query + g.index_key),
        ]
    raise ValueError(f"Unsupported fused projection kind: {kind}")


def recipe_geometry(manifest):
    """Recover layer count and mixer kinds from an adapter-built manifest.

    The Rust adapter is the single authority: it names every layer section
    ``<program>/layer{N}/...``. The builder must never restate 48 or 40.
    """
    layers = set()
    for name in manifest.get("programs", {}):
        if "/layer" not in name:
            continue
        number = name.split("/layer", 1)[1].split("/", 1)[0]
        if number.isdigit():
            layers.add(int(number))
    if not layers:
        raise ValueError("Manifest exposes no layer sections")
    if layers != set(range(max(layers) + 1)):
        raise ValueError("Manifest layer sections are not contiguous")
    kinds = (manifest.get("batch_layout") or {}).get("layers")
    if not kinds or len(kinds) != len(layers):
        raise ValueError("Manifest batch layout does not cover every layer")
    return {
        "layers": len(layers),
        "attention": [kind == "full_attention" for kind in kinds],
        "ple_layers": sorted(
            layer
            for layer in layers
            if any(f"/layer{layer}/ple" in name for name in manifest["programs"])
        ),
    }
