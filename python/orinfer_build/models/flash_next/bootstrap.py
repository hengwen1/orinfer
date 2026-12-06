"""Bootstrap a Schema 2 CUDA execution package from a published Qwen4/Flash checkpoint.

Streams GPU weights (fitting required Row-Q4 projections and K64-repacked E8P
expert banks), hardlinks CPU embedding/PLE tables, compiles all canonical
TileLang SM87 kernel slots for decode, dynamic prefill, unified decode batching,
causal row segments, MTP speculation, and GPU sampling, and seals a Schema 2
execution package validated by ``orinfer plan-model``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.common.paths import ROOT
from orinfer_build.contracts.abi import evaluate, parse_host, validate_parameter_count
from orinfer_build.contracts.row_contract import contract as row_contract
from orinfer_build.models.flash_next.checkpoint import Checkpoint
from orinfer_build.models.flash_next.ple import PleLookup
from orinfer_build.models.flash_next.roles import role
from orinfer_build.models.flash_next.weights import FRONTEND
from orinfer_build.packaging.compact import compact_package, write_shard
from orinfer_build.packaging.package import pin_assets
from orinfer_build.packaging.publication import atomic_model, link_or_copy
from orinfer_build.quantization.vq import (
    e8p_nibble_table,
    e8p_repack_k64,
    e8p_selector_table,
)


CHUNK = 4096
DECODE_CAP = 1024
HEAD_CAP = 128
SEG_CAP = 512
VERIFY_CAP = 8
DRAFT_CAP = 512
EXPERT_BM_PREFILL = 16
EXPERT_BM_DECODE = 8
QSA_SPLITS = 8

DTYPE_INFO = {
    "f16": ("F16", 2),
    "bf16": ("BF16", 2),
    "f32": ("F32", 4),
    "f64": ("F64", 8),
    "i8": ("I8", 1),
    "u8": ("U8", 1),
    "u16": ("U16", 2),
    "i32": ("I32", 4),
    "u32": ("U32", 4),
    "i64": ("I64", 8),
    "u64": ("U64", 8),
}


@dataclass(frozen=True)
class Geometry:
    model_name: str
    layers: int
    hidden: int
    experts: int
    top_k: int
    intermediate: int
    shared: int
    hc_streams: int
    hc_rank: int
    head_dim: int
    q_heads: int
    kv_heads: int
    k_heads: int
    v_heads: int
    k_dim: int
    v_dim: int
    taps: int
    ple_dim: int
    ngram: int
    heads_per_ngram: int
    vocab: int
    ple_layer: int
    attention: tuple[bool, ...]
    context: int

    @classmethod
    def from_config(cls, config: dict, context: int) -> Geometry:
        t = config["text_config"]
        layers = int(t["num_hidden_layers"])
        attention = tuple(k in ("full_attention", "indexed_attention") for k in t["layer_types"])
        if len(attention) != layers:
            raise ValueError("layer_types length mismatch")
        ple_ids = t["ple_layer_ids"]
        if len(ple_ids) != 1:
            raise ValueError("Expected one PLE layer")
        model_name = (
            "Qwen4-35B-A3B" if config.get("model_type") == "qwen4_moe" else "Qwen3.8-Flash-Next"
        )
        return cls(
            model_name=model_name,
            layers=layers,
            hidden=int(t["hidden_size"]),
            experts=int(t["num_experts"]),
            top_k=int(t["num_experts_per_tok"]),
            intermediate=int(t["moe_intermediate_size"]),
            shared=int(t["shared_expert_intermediate_size"]),
            hc_streams=int(t["hc_count"]),
            hc_rank=int(t["hc_lowrank"]),
            head_dim=int(t["head_dim"]),
            q_heads=int(t["num_attention_heads"]),
            kv_heads=int(t["num_key_value_heads"]),
            k_heads=int(t["linear_num_key_heads"]),
            v_heads=int(t["linear_num_value_heads"]),
            k_dim=int(t["linear_key_head_dim"]),
            v_dim=int(t["linear_value_head_dim"]),
            taps=int(t["linear_conv_kernel_dim"]),
            ple_dim=int(t["ple_embed_dim"]),
            ngram=int(t["ngram_size"]),
            heads_per_ngram=int(t["heads_per_ngram"]),
            vocab=int(t["vocab_size"]),
            ple_layer=int(ple_ids[0]) - 1,
            attention=attention,
            context=context,
        )

    @property
    def hc_width(self) -> int:
        return self.hc_streams * self.hidden

    @property
    def gdn_qk(self) -> int:
        return self.k_heads * self.k_dim

    @property
    def gdn_v(self) -> int:
        return self.v_heads * self.v_dim

    @property
    def conv_channels(self) -> int:
        return 2 * self.gdn_qk + self.gdn_v

    @property
    def history_taps(self) -> int:
        return self.taps - 1

    @property
    def qsa_width(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def mtp_layer(self) -> int:
        return self.layers

    def is_attention(self, layer: int) -> bool:
        return self.attention[layer]

    def expert_tiles(self, rows: int, bm: int) -> int:
        assignments = rows * self.top_k
        return (assignments + bm - 1) // bm + min(self.experts, assignments)


def buf(name: str, offset: int = 0) -> dict:
    return (
        dict(kind="buffer_slice", name=name, offset=offset)
        if offset
        else dict(kind="buffer", name=name)
    )


class BufferRegistry:
    def __init__(self):
        self.buffers: dict[str, dict] = {}
        self.scopes: dict[str, str] = {}

    def add(
        self,
        name: str,
        dtype: str,
        shape: list[int],
        scope: str = "workspace",
        *,
        data: dict | None = None,
    ) -> str:
        entry = dict(
            name=name,
            dtype=dtype,
            shape=list(shape),
            layout="native_contiguous",
            alignment=256,
            access="read" if scope == "weights" else "read_write",
        )
        if data is not None:
            entry["data"] = data
        if name in self.buffers:
            old = self.buffers[name]
            if old["dtype"] != dtype or old["shape"] != list(shape) or self.scopes[name] != scope:
                raise ValueError(
                    f"Conflicting buffer {name}: old=({old['dtype']},{old['shape']},{self.scopes[name]}) "
                    f"new=({dtype},{shape},{scope})"
                )
            return name
        self.buffers[name] = entry
        self.scopes[name] = scope
        return name

    def nbytes(self, name: str) -> int:
        b = self.buffers[name]
        return int(math.prod(b["shape"])) * DTYPE_INFO[b["dtype"]][1]


def _write_numpy_shard(
    path: Path, items: list[tuple[str, str, list[int], bytes]], tmp_dir: Path
) -> None:
    entries = []
    layouts = {}
    tmp_files = []
    try:
        for idx, (name, dtype, shape, raw) in enumerate(items):
            st_dtype = DTYPE_INFO[dtype][0]
            tmp = tmp_dir / f"tensor-{idx}.bin"
            tmp.write_bytes(raw)
            tmp_files.append(tmp)
            sha = hashlib.sha256(raw).hexdigest()
            entries.append(
                dict(
                    name=name,
                    dtype=st_dtype,
                    shape=list(shape),
                    segments=[(tmp, 0, len(raw))],
                    sha256=sha,
                )
            )
            layouts[f"orin.layout.{name}"] = "native_contiguous"
        write_shard(path, entries, layouts)
    finally:
        for f in tmp_files:
            f.unlink(missing_ok=True)


def _tensor_bytes(arr: np.ndarray) -> tuple[bytes, str]:
    raw = np.ascontiguousarray(arr).tobytes()
    return raw, hashlib.sha256(raw).hexdigest()


def _torch_bf16_bytes(tensor) -> tuple[bytes, str]:
    import torch

    raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return raw, hashlib.sha256(raw).hexdigest()


def _q4_fit_cached(raw_f32: np.ndarray, signs: np.ndarray, cache_path: Path):
    from orinfer_build.quantization.row_q4_gpu import fit

    if cache_path.is_file():
        z = np.load(cache_path)
        packed = np.ascontiguousarray(z["packed"])
        scales = np.ascontiguousarray(z["scales"])
        cached_signs = np.ascontiguousarray(z["signs"])
        if np.array_equal(cached_signs, signs) and packed.shape == (
            raw_f32.shape[0],
            raw_f32.shape[1] // 4,
        ):
            return packed, scales, cached_signs
    fitted = fit(raw_f32, signs)
    packed_u16 = np.ascontiguousarray(fitted.packed).view(np.uint16)
    scales_f16 = np.ascontiguousarray(fitted.scales)
    signs_i8 = np.ascontiguousarray(fitted.signs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, packed=packed_u16, scales=scales_f16, signs=signs_i8)
    return packed_u16, scales_f16, signs_i8


def _shard_bucket(name: str) -> str:
    m = re.match(r"W_blk\.(\d+)\.", name)
    if m and "_exps.weight_" in name:
        first = int(m[1]) // 4 * 4
        return f"experts-l{first:03d}-l{first + 3:03d}.safetensors"
    if name.startswith("Q4_output_"):
        return "output.safetensors"
    if name.startswith("Q4_"):
        return "projections-q4.safetensors"
    if name.startswith("DW_"):
        return "mtp.safetensors"
    if m:
        first = int(m[1]) // 8 * 8
        return f"dense-l{first:03d}-l{first + 7:03d}.safetensors"
    return "output.safetensors"


def export_weights_and_cpu(
    source: Checkpoint,
    g: Geometry,
    reg: BufferRegistry,
    staging: Path,
    work: Path,
) -> tuple[dict, int, int]:
    """Stream GPU weights into cache/weights and hardlink CPU tables into cache/cpu."""
    import torch
    from safetensors import safe_open

    weights_dir = staging / "cache/weights"
    cpu_dir = staging / "cache/cpu"
    weights_dir.mkdir(parents=True, exist_ok=True)
    cpu_dir.mkdir(parents=True, exist_ok=True)
    q4_cache = work / "q4-cache"
    tmp_dir = work / "shard-tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Check if cached weights already exist from a prior run
    wcache = work / "weights-cache"
    meta_cache = wcache / "meta.json"
    if (
        meta_cache.is_file()
        and (wcache / "weights/model.safetensors.index.json").is_file()
        and (wcache / "cpu/inputs.json").is_file()
    ):
        cached = json.loads(meta_cache.read_text())
        for entry in cached["weight_buffers"]:
            reg.add(entry["name"], entry["dtype"], entry["shape"], "weights", data=entry["data"])
        for f in (wcache / "weights").iterdir():
            if f.is_file():
                link_or_copy(f, weights_dir / f.name)
        for f in (wcache / "cpu").iterdir():
            if f.is_file():
                link_or_copy(f, cpu_dir / f.name)
        print(
            f"Reused cached GPU weights ({len(cached['weight_buffers'])} buffers) and CPU assets.",
            flush=True,
        )
        return cached["input_assets"], cached["weight_bytes"], cached["weight_params"]

    # 1. CPU assets (embedding + PLE)
    ple_lookup = PleLookup(source, row_dtype=np.float16)
    cpu_assets = dict(
        version=1,
        vocab=g.vocab,
        eos=ple_lookup.eos,
        multipliers=ple_lookup.multipliers,
        sizes=ple_lookup.sizes,
        offsets=ple_lookup.offsets,
        books=[],
        embedding=[],
        ple=[],
    )
    books: dict[bytes, int] = {}
    seen_cpu: set[str] = set()
    for label, names in [
        ("embedding", ["model.language_model.embed_tokens.weight"]),
        ("ple", ple_lookup.names),
    ]:
        first = 0
        for name in names:
            for p in source.parts[name]:
                dest = cpu_dir / p["path"].name
                if dest.name not in seen_cpu:
                    if not dest.exists():
                        link_or_copy(p["path"], dest)
                    seen_cpu.add(dest.name)
                if p["kind"] == "int8-row":
                    w_info = p["header"][p["keys"]["weight"]]
                    s_info = p["header"][p["keys"]["scale"]]
                    cpu_assets[label].append(
                        dict(
                            file=str(dest.relative_to(staging)),
                            sha256=file_hash(dest),
                            offset=p["begin"] + w_info["data_offsets"][0],
                            scale_offset=p["begin"] + s_info["data_offsets"][0],
                            first=first,
                            rows=p["count"],
                        )
                    )
                    first += p["count"]
                elif p["kind"] == "e8p-embedding":
                    with safe_open(p["path"], framework="np") as f:
                        table = f.get_tensor(p["keys"]["table"])
                        signs = f.get_tensor(p["keys"]["signs"])
                    bkey = table.tobytes() + signs.tobytes()
                    if bkey not in books:
                        books[bkey] = len(books)
                        cpu_assets["books"].append(
                            dict(
                                table=table.flatten().astype(int).tolist(),
                                signs=signs.astype(int).tolist(),
                            )
                        )
                    info = p["header"][p["keys"]["rows"]]
                    cpu_assets[label].append(
                        dict(
                            file=str(dest.relative_to(staging)),
                            sha256=file_hash(dest),
                            offset=p["begin"] + info["data_offsets"][0],
                            first=first,
                            rows=p["count"],
                            book=books[bkey],
                        )
                    )
                    first += p["count"]
                else:
                    raise ValueError(f"Unsupported CPU lookup kind: {p['kind']}")
    inputs_json = cpu_dir / "inputs.json"
    write_json(inputs_json, cpu_assets)
    input_assets = dict(file="cache/cpu/inputs.json", sha256=file_hash(inputs_json))

    # 2. GPU weights grouped into clean shards
    buckets: dict[str, list[tuple[str, str, list[int], bytes]]] = {}

    def record_weight(name: str, dtype: str, shape: list[int], raw: bytes, sha: str) -> None:
        reg.add(name, dtype, shape, "weights", data=dict(tensor=name, sha256=sha))
        buckets.setdefault(_shard_bucket(name), []).append((name, dtype, shape, raw))

    # Pre-generate deterministic signs for Q4 roles
    q4_signs_by_layer: dict[int, np.ndarray] = {}
    for layer in range(g.layers):
        rng = np.random.default_rng(20261002 + 2000 + layer)
        q4_signs_by_layer[layer] = rng.choice(np.array([-1, 1], np.int8), g.hidden)
    output_signs = np.random.default_rng(20261002 + 9999).choice(
        np.array([-1, 1], np.int8), g.hidden
    )

    # Identify Q4 target roles (text only; MTP stays W8)
    q4_roles: dict[str, tuple[str, np.ndarray, bool]] = {
        "output.weight": ("Q4_output", output_signs, True),
    }
    for layer in range(g.layers):
        if g.is_attention(layer):
            q4_roles[f"blk.{layer}.attn_q.weight"] = (
                f"Q4_blk.{layer}.attn_q",
                q4_signs_by_layer[layer],
                True,
            )
        else:
            q4_roles[f"blk.{layer}.attn_gate.weight"] = (
                f"Q4_blk.{layer}.attn_gate",
                q4_signs_by_layer[layer],
                True,
            )
            q4_roles[f"blk.{layer}.attn_qkv.weight"] = (
                f"Q4_blk.{layer}.attn_qkv",
                q4_signs_by_layer[layer],
                False,
            )

    nibble_book_written = False
    nibble_table_bytes: bytes | None = None

    def read_int8_full(original: str) -> tuple[np.ndarray, np.ndarray]:
        n, k = source.shape(original)
        w = np.empty((n, k), dtype=np.int8)
        s = np.empty((n,), dtype=np.float16)
        for first, part, scale in source.int8_parts(original):
            w[first : first + len(part)] = part
            s[first : first + len(scale)] = scale
        return w, s

    print("Exporting GPU weights and fitting Q4 projections...", flush=True)
    t0 = time.monotonic()
    for original in sorted(source.parts):
        logical = role(original, mtp_layer=g.mtp_layer)
        if logical is None or logical == "token_embd.weight":
            continue
        is_mtp = original.startswith("mtp.")
        prefix = "DW_" if is_mtp else "W_"
        kind = source.kind(original)
        shape = source.shape(original)

        if kind == "e8p-expert":
            e, n, k = shape
            packed = np.empty((e, k // 128, n, 16), dtype=np.uint16)
            scales = np.empty((e, n), dtype=np.float16)
            table, signs = None, None
            for first, part in source.expert_parts(original):
                count = len(part["scales"])
                packed[first : first + count] = part["indices"]
                scales[first : first + count] = part["scales"]
                if table is None:
                    table, signs = part["table"].copy(), part["signs"].copy()
            assert table is not None and signs is not None
            if not nibble_book_written:
                nibble_table_bytes = table.tobytes()
                nibble = e8p_nibble_table(e8p_selector_table(table))[None, :].astype(np.uint32)
                raw, sha = _tensor_bytes(nibble)
                record_weight("W_e8p_nibble_book", "u32", list(nibble.shape), raw, sha)
                nibble_book_written = True
            elif table.tobytes() != nibble_table_bytes:
                raise ValueError(f"Expert basis differs across bank: {original}")
            repacked = np.empty((e, k // 64, n, 8), dtype=np.uint16)
            for idx in range(e):
                repacked[idx : idx + 1] = e8p_repack_k64(packed[idx : idx + 1])
            del packed
            raw, sha = _tensor_bytes(repacked)
            record_weight(f"{prefix}{logical}_packed", "u16", list(repacked.shape), raw, sha)
            del repacked
            raw, sha = _tensor_bytes(scales)
            record_weight(f"{prefix}{logical}_scale", "f16", list(scales.shape), raw, sha)
            raw, sha = _tensor_bytes(signs.astype(np.int8))
            record_weight(f"{prefix}{logical}_signs", "i8", [int(signs.size)], raw, sha)
            if logical.endswith("ffn_down_exps.weight"):
                print(f"  repacked experts {logical} ({time.monotonic() - t0:.1f}s)", flush=True)
            continue

        if kind == "int8-row":
            w_i8, w_sc = read_int8_full(original)
            if not is_mtp and logical in q4_roles:
                q4_prefix, signs, write_signs = q4_roles[logical]
                raw_f32 = w_i8.astype(np.float32) * w_sc.astype(np.float32)[:, None]
                packed_u16, scales_f16, signs_i8 = _q4_fit_cached(
                    raw_f32, signs, q4_cache / f"{q4_prefix}.npz"
                )
                del raw_f32, w_i8, w_sc
                raw, sha = _tensor_bytes(packed_u16)
                record_weight(f"{q4_prefix}_packed", "u16", list(packed_u16.shape), raw, sha)
                raw, sha = _tensor_bytes(scales_f16)
                record_weight(f"{q4_prefix}_scale", "f16", list(scales_f16.shape), raw, sha)
                if write_signs:
                    raw, sha = _tensor_bytes(signs_i8)
                    record_weight(f"{q4_prefix}_signs", "i8", list(signs_i8.shape), raw, sha)
                print(f"  fitted Q4 {q4_prefix} ({time.monotonic() - t0:.1f}s)", flush=True)
            else:
                raw, sha = _tensor_bytes(w_i8)
                record_weight(f"{prefix}{logical}_weight", "i8", list(w_i8.shape), raw, sha)
                raw, sha = _tensor_bytes(w_sc)
                record_weight(f"{prefix}{logical}_scale", "f16", list(w_sc.shape), raw, sha)
            continue

        if kind != "original":
            raise ValueError(f"Unsupported weight kind: {kind} for {original}")

        t_np = source.tensor(original)
        t_pt = torch.from_numpy(t_np)
        use_f32 = (
            "norm.weight" in logical
            or "ple_norm_" in logical
            or logical.startswith("pre_fc_norm_")
            or logical.endswith(("ssm_a_log", "ssm_dt.bias", "ssm_conv1d.weight"))
        )
        t_pt = t_pt.to(dtype=torch.float32 if use_f32 else torch.bfloat16)
        if logical.startswith("pre_fc_norm_") or logical.endswith(
            (
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "index_q_norm.weight",
                "index_k_norm.weight",
            )
        ):
            t_pt = t_pt + 1.0
        if t_pt.ndim == 3 and shape[1] == 1:
            t_pt = t_pt.squeeze(1)
        if ("hc_" in logical and logical.endswith("norm.weight")) or "ple_norm_" in logical:
            t_pt = t_pt.reshape(g.hc_streams, g.hidden)
        if use_f32:
            arr = t_pt.numpy().astype(np.float32)
            raw, sha = _tensor_bytes(arr)
            record_weight(f"{prefix}{logical}_value", "f32", list(arr.shape), raw, sha)
        else:
            raw, sha = _torch_bf16_bytes(t_pt)
            record_weight(f"{prefix}{logical}_value", "bf16", list(t_pt.shape), raw, sha)
        if logical.endswith("ple_conv1d.weight") and not is_mtp:
            ple_half = t_pt.to(dtype=torch.float16).numpy()
            raw, sha = _tensor_bytes(ple_half)
            record_weight("PleConvHalf", "f16", list(ple_half.shape), raw, sha)

    # Zero mask buffers for activation_quantization(K, masked=False)
    for width in sorted({g.hidden, g.qsa_width, g.gdn_v, g.shared}):
        zeros = np.zeros((width,), dtype=np.uint8)
        raw, sha = _tensor_bytes(zeros)
        record_weight(f"W_quant_mask_{width}", "u8", [width], raw, sha)

    # Write shards & index
    weight_map: dict[str, str] = {}
    weight_bytes = 0
    for shard_file, items in sorted(buckets.items()):
        items.sort(key=lambda x: x[0])
        _write_numpy_shard(weights_dir / shard_file, items, tmp_dir)
        for name, _, _, raw in items:
            weight_map[name] = shard_file
            weight_bytes += len(raw)
        print(f"  wrote {shard_file} ({len(items)} tensors)", flush=True)
    write_json(
        weights_dir / "model.safetensors.index.json",
        dict(metadata=dict(total_size=weight_bytes), weight_map=weight_map),
    )
    weight_params = sum(
        int(math.prod(source.shape(n))) for n in source.parts if ".ple_embedding." not in n
    )
    # Persist hardlinked cache so restarts reuse exported weights instantly
    (wcache / "weights").mkdir(parents=True, exist_ok=True)
    (wcache / "cpu").mkdir(parents=True, exist_ok=True)
    for f in weights_dir.iterdir():
        if f.is_file() and not (wcache / "weights" / f.name).exists():
            link_or_copy(f, wcache / "weights" / f.name)
    for f in cpu_dir.iterdir():
        if f.is_file() and not (wcache / "cpu" / f.name).exists():
            link_or_copy(f, wcache / "cpu" / f.name)
    write_json(
        meta_cache,
        dict(
            weight_buffers=[b for b in reg.buffers.values() if b["access"] == "read"],
            input_assets=input_assets,
            weight_bytes=weight_bytes,
            weight_params=weight_params,
        ),
    )
    return input_assets, weight_bytes, weight_params


class KernelEmitter:
    """Compile and cache SM87 TileLang kernels and emit Schema 2 bindings."""

    def __init__(self, pkg_root: Path, work: Path):
        self.pkg_root = pkg_root
        self.aot_root = work / "aot"
        self.aot_root.mkdir(parents=True, exist_ok=True)
        self.compiled: dict[str, tuple[dict, dict, str]] = {}
        self.kernels: list[dict] = []
        self.dynamic: list[dict] = []
        self.seen_names: set[str] = set()

    def _compile_or_load(
        self,
        key: str,
        build,
        *,
        symbolic: bool = False,
        raw_prim: bool = False,
        pass_configs: dict | None = None,
    ) -> tuple[dict, dict, str]:
        if key in self.compiled:
            return self.compiled[key]
        folder = self.aot_root / key
        files = ("kernel.cubin", "kernel.cu", "host.txt")
        if not all((folder / f).is_file() for f in files):
            import tilelang
            from kernels.shared.rows import explicit_rows
            from orinfer_build.compiler.cuda.common import export_kernel

            print(f"COMPILE {key}", flush=True)
            passes = dict(pass_configs or {})
            if key.startswith(("causal-gdn-", "gdn-seq-")):
                passes.setdefault("tl.disable_thread_storage_sync", True)
                passes.setdefault("tl.disable_shared_memory_reuse", True)
            if key.startswith("expert-"):
                from orinfer_build.tuning.expert_tuning import EXACT_EXPERT_PASSES

                passes = {**EXACT_EXPERT_PASSES, **passes}
            obj = build()
            if hasattr(obj, "adapter") or hasattr(obj, "get_kernel_source"):
                kernel = obj
            else:
                fn = explicit_rows(obj) if (symbolic and not raw_prim) else obj
                kernel = tilelang.compile(
                    fn,
                    out_idx=[],
                    execution_backend="nvrtc",
                    target={"kind": "cuda", "arch": "sm_87"},
                    pass_configs=passes,
                )
            export_kernel(kernel, folder)
        assets = {}
        for field, filename in [
            ("module", "kernel.cubin"),
            ("source", "kernel.cu"),
            ("host_abi", "host.txt"),
        ]:
            target = self.pkg_root / "kernels" / key / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                link_or_copy(folder / filename, target)
            assets[field] = dict(
                file=str(target.relative_to(self.pkg_root)), sha256=file_hash(target)
            )
        host = parse_host((folder / "host.txt").read_text())[0]
        source = (folder / "kernel.cu").read_text()
        validate_parameter_count(source, host)
        self.compiled[key] = (host, assets, source)
        return self.compiled[key]

    def emit(
        self,
        name: str,
        key: str,
        build,
        bindings: dict[str, dict],
        *,
        rows: int = 1,
        symbolic: bool = False,
        raw_prim: bool = False,
        multiplier: int = 1,
        constants: dict[str, int] | None = None,
        pass_configs: dict | None = None,
    ) -> dict:
        if name in self.seen_names:
            raise ValueError(f"Duplicate kernel name: {name}")
        self.seen_names.add(name)
        host, assets, source = self._compile_or_load(
            key, build, symbolic=symbolic, raw_prim=raw_prim, pass_configs=pass_configs
        )
        dims = dict(
            M=rows * multiplier,
            m=rows * multiplier,
            rows=rows * multiplier,
            batch=rows * multiplier,
            **(constants or {}),
        )
        launch = host["launch_expressions"]
        args = []
        for argument in host["ordered_arguments"]:
            value = argument["value"]
            ctype = argument["ctype"]
            if ctype in ("ctypes.c_int32", "c_int32"):
                args.append(dict(kind="i32", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_int64", "c_int64"):
                args.append(dict(kind="i64", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_uint32", "c_uint32"):
                args.append(dict(kind="u32", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_void_p", "c_void_p") and value.endswith(".data_ptr()"):
                param = value.removesuffix(".data_ptr()")
                if param not in bindings:
                    raise KeyError(
                        f"{name} ({key}): missing binding for '{param}', have {sorted(bindings)}"
                    )
                args.append(dict(bindings[param]))
            else:
                raise ValueError(f"{name} ({key}): unsupported ABI arg {argument}")
        entry = dict(
            name=name,
            **assets,
            symbol=host["symbol"],
            grid=[evaluate(launch["gridDim" + axis], dims) for axis in "XYZ"],
            block=[evaluate(launch["blockDim" + axis], dims) for axis in "XYZ"],
            shared_memory_bytes=evaluate(launch["sharedMemBytes"], dims),
            cooperative=False,
            args=args,
        )
        prototype = re.search(r"\b" + re.escape(entry["symbol"]) + r"\s*\(([^)]*)\)", source)
        if prototype is None or len(prototype[1].split(",")) != len(args):
            raise ValueError(f"{name}: CUDA prototype mismatch for {entry['symbol']}")
        entry["readonly_arguments"] = [
            "*" not in v or bool(re.search(r"\bconst\b", v)) for v in prototype[1].split(",")
        ]
        self.kernels.append(entry)
        if symbolic:
            self.dynamic.append(row_contract(entry, host, rows, multiplier, constants))
        return entry


def allocate_sequence_and_controls(
    reg: BufferRegistry, g: Geometry
) -> tuple[list[str], dict, dict, dict]:
    """Register all request-private sequence states, controls, and KV metadata."""
    # Core controls
    reg.add("Input", "i32", [CHUNK], "sequence")
    reg.add("Token", "i32", [1], "sequence")
    reg.add("Status", "i32", [1], "sequence")
    reg.add("Position", "i32", [1], "sequence")
    reg.add("Length", "i32", [1], "sequence")
    reg.add("LastIndex", "i32", [1], "sequence")
    reg.add("PositionOut", "i32", [1], "sequence")
    reg.add("Logits", "f32", [g.vocab], "sequence")
    reg.add("Selected", "i32", [2], "workspace")

    # Per-request input embeddings & PLE
    reg.add("M1_Embedding", "f16", [1, g.hidden], "sequence")
    reg.add("M1_Ple", "f16", [1, g.hidden], "sequence")
    reg.add("M8_Embedding", "f16", [VERIFY_CAP, g.hidden], "sequence")
    reg.add("M8_Ple", "f16", [VERIFY_CAP, g.hidden], "sequence")
    reg.add("M4096_Embedding", "f16", [CHUNK, g.hidden], "sequence")
    reg.add("M4096_Ple", "f16", [CHUNK, g.hidden], "sequence")

    # History outputs required by plan.rs and mixed.rs/rows.rs
    reg.add("M1_HistoryOut", "f16", [1, g.history_taps, g.conv_channels], "workspace")
    reg.add("M8_HistoryOut", "f16", [1, g.history_taps, g.conv_channels], "workspace")
    reg.add("M4096_HistoryOut", "f16", [1, g.history_taps, g.conv_channels], "workspace")

    # MTP controls & sequence state
    reg.add("MtpPosition", "i32", [1], "sequence")
    reg.add("MtpLength", "i32", [1], "sequence")
    reg.add("MtpPositionOut", "i32", [1], "sequence")
    reg.add("MtpInput", "i32", [DRAFT_CAP], "sequence")
    reg.add("MtpToken", "i32", [1], "sequence")
    reg.add("MtpStatus", "i32", [1], "sequence")
    reg.add("MtpHiddenRing", "f16", [CHUNK, g.hc_width], "sequence")
    reg.add("DraftM1_Embedding", "f16", [1, g.hidden], "sequence")
    reg.add("DraftM1_Condition", "f16", [1, g.hc_streams, g.hidden], "sequence")
    reg.add("DraftM512_Embedding", "f16", [DRAFT_CAP, g.hidden], "sequence")
    reg.add("DraftM512_Condition", "f16", [DRAFT_CAP, g.hc_streams, g.hidden], "sequence")
    reg.add("DraftLogits", "f32", [1, g.vocab], "sequence")
    reg.add("DraftPendingSaved", "f16", [4, 128], "sequence")
    reg.add("VerificationLogits", "f32", [VERIFY_CAP, g.vocab], "sequence")
    reg.add("VerificationTokens", "i32", [VERIFY_CAP], "sequence")
    reg.add("VerificationStatus", "i32", [VERIFY_CAP], "sequence")
    reg.add("VerificationPairs", "i32", [VERIFY_CAP, 2], "workspace")
    reg.add("AcceptedInputs", "i32", [1], "sequence")

    reset_buffers = {"State_ple", "Position", "Token", "Status", "MtpPosition", "DraftM1_Condition"}
    reg.add("State_ple", "f16", [9, g.hc_width], "sequence")

    kv_buffers: dict[str, int] = {}
    prefix_divisors: dict[str, int] = {}

    for layer in range(g.layers):
        if g.is_attention(layer):
            for suffix, shape, stride in [
                ("key", [g.context, g.kv_heads, g.head_dim], 512),
                ("value", [g.context, g.kv_heads, g.head_dim], 512),
                ("key_scale", [g.context, g.kv_heads, 4], 16),
                ("value_scale", [g.context, g.kv_heads, 4], 16),
                ("index", [(g.context + 3) // 4, 128], 64),
            ]:
                name = f"State_{layer}_{suffix}"
                dtype = "i8" if suffix in ("key", "value") else "f16"
                reg.add(name, dtype, shape, "sequence")
                reset_buffers.add(name)
                kv_buffers[name] = stride
            prefix_divisors[f"State_{layer}_index"] = 4
            pending = f"State_{layer}_pending"
            reg.add(pending, "f16", [4, 128], "sequence")
            reset_buffers.add(pending)
        else:
            conv = f"State_{layer}_conv"
            gdn = f"State_{layer}_gdn"
            reg.add(conv, "f16", [1, g.history_taps, g.conv_channels], "sequence")
            reg.add(gdn, "f32", [g.v_heads, g.k_dim, g.v_dim], "sequence")
            reset_buffers.add(conv)
            reset_buffers.add(gdn)

    # MTP QSA state (layer = g.mtp_layer)
    ml = g.mtp_layer
    for suffix, shape, stride in [
        ("key", [g.context, g.kv_heads, g.head_dim], 512),
        ("value", [g.context, g.kv_heads, g.head_dim], 512),
        ("key_scale", [g.context, g.kv_heads, 4], 16),
        ("value_scale", [g.context, g.kv_heads, 4], 16),
        ("index", [(g.context + 3) // 4, 128], 64),
    ]:
        name = f"State_{ml}_{suffix}"
        dtype = "i8" if suffix in ("key", "value") else "f16"
        reg.add(name, dtype, shape, "sequence")
        reset_buffers.add(name)
        kv_buffers[name] = stride
    prefix_divisors[f"State_{ml}_index"] = 4
    pending = f"State_{ml}_pending"
    reg.add(pending, "f16", [4, 128], "sequence")
    reset_buffers.add(pending)

    # Column-major QSA index score workspaces required by plan.rs:390-416
    blocks = (g.context + 3) // 4
    score_workspace: dict[str, int] = {}
    for m in (1, 16, 128, 4096):
        name = f"TargetIndexScoresM{m}"
        reg.add(name, "f32", [blocks, m], "workspace")
        score_workspace[name] = m
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 128, 512):
        name = f"DraftIndexScoresM{m}"
        reg.add(name, "f32", [blocks, m], "workspace")
        score_workspace[name] = m
    for m in range(2, 9):
        name = f"VerifyIndexScoresM{m}"
        reg.add(name, "f32", [blocks, m], "workspace")
        score_workspace[name] = m

    return sorted(reset_buffers), kv_buffers, prefix_divisors, score_workspace


class WorkspaceFrame:
    """Typed workspace buffers for one execution frame (decode, prefill, flash_decode, or draft)."""

    def __init__(
        self,
        reg: BufferRegistry,
        g: Geometry,
        prefix: str,
        rows: int,
        *,
        expert_bm: int,
        score_buf: str,
        residual_name: str | None = None,
        embedding_name: str | None = None,
        ple_name: str | None = None,
        logits_name: str | None = None,
        selected_name: str | None = None,
        head_rows: int = 1,
    ):
        self.reg = reg
        self.g = g
        self.prefix = prefix
        self.rows = rows
        self.expert_bm = expert_bm
        self.score_buf = score_buf
        self.head_rows = head_rows
        self.tiles = g.expert_tiles(rows, expert_bm)
        self.assignments = rows * g.top_k

        def ws(suffix: str, dtype: str, shape: list[int], override: str | None = None) -> str:
            if override and override in reg.buffers:
                return override
            return reg.add(override or f"{prefix}_{suffix}", dtype, shape, "workspace")

        self.embedding = embedding_name or ws("Embedding", "f16", [rows, g.hidden])
        self.ple = ple_name or ws("Ple", "f16", [rows, g.hidden])
        self.residual = ws("Residual", "f16", [rows, g.hc_streams, g.hidden], residual_name)
        self.normed = ws("Normed", "f16", [rows, g.hc_streams, g.hidden])
        self.up = ws("Up", "f16", [rows, g.hc_streams, g.hidden])
        self.down = ws("Down", "f16", [rows, g.hc_rank])
        self.activated = ws("Activated", "f16", [rows, g.hc_rank])
        self.hc_partials = ws("HcPartials", "f32", [4, rows, g.hc_rank])
        self.mixed = ws("Mixed", "f16", [rows, g.hidden])
        self.block = ws("Block", "f16", [rows, g.hidden])
        self.inject_attn = ws("InjectAttn", "f16", [rows, g.hc_streams])
        self.inject_ffn = ws("InjectFfn", "f16", [rows, g.hc_streams])

        # PLE scratch (reuse normed/up? Keep distinct for clarity & safety)
        self.ple_key = ws("PleKey", "f16", [rows, g.hc_streams, g.hidden])
        self.ple_normed_key = ws("PleNormKey", "f16", [rows, g.hc_streams, g.hidden])
        self.ple_normed_query = ws("PleNormQuery", "f16", [rows, g.hc_streams, g.hidden])
        self.ple_value = ws("PleValue", "f16", [rows, g.hidden])
        self.ple_gated = ws("PleGated", "f16", [rows, g.hc_streams, g.hidden])
        self.ple_normed = ws("PleNormed", "f16", [rows, g.hc_streams, g.hidden])
        self.ple_out = ws("PleOut", "f16", [rows, g.hc_streams, g.hidden])

        # GDN scratch
        self.qkv = ws("Qkv", "f16", [rows, g.conv_channels])
        self.z = ws("Z", "f16", [rows, g.gdn_v])
        self.alpha = ws("Alpha", "f16", [rows, g.v_heads])
        self.beta_raw = ws("BetaRaw", "f16", [rows, g.v_heads])
        self.g_gate = ws("GGate", "f32", [rows, g.v_heads])
        self.beta = ws("Beta", "f32", [rows, g.v_heads])
        self.gdn_q = ws("GdnQ", "f16", [1, g.k_heads, rows, g.k_dim])
        self.gdn_k = ws("GdnK", "f16", [1, g.k_heads, rows, g.k_dim])
        self.gdn_v = ws("GdnV", "f16", [1, g.v_heads, rows, g.v_dim])
        self.gdn_prefix_dummy = ws("GdnPrefixDummy", "f32", [1, g.v_heads, g.k_dim, g.v_dim])
        self.recurrent = ws("Recurrent", "f16", [rows, g.gdn_v])
        self.gated = ws("Gated", "f16", [rows, g.gdn_v])

        # QSA scratch
        self.qgate = ws("QGate", "f16", [rows, 2 * g.qsa_width])
        self.qsa_k = ws("QsaK", "f16", [rows, g.kv_width])
        self.qsa_v = ws("QsaV", "f16", [rows, g.kv_width])
        self.qsa_query = ws("QsaQuery", "f16", [rows, g.q_heads, g.head_dim])
        self.qsa_gate = ws("QsaGate", "f16", [rows, g.q_heads, g.head_dim])
        self.qsa_out = ws("QsaOut", "f16", [rows, g.q_heads, g.head_dim])
        self.staged_k = ws("StagedK", "f16", [rows, g.kv_heads, g.head_dim])
        self.staged_v = ws("StagedV", "f16", [rows, g.kv_heads, g.head_dim])
        self.index_qk = ws("IndexQK", "f16", [rows, 640])
        self.index_q = ws("IndexQ", "f16", [rows, 4, 128])
        blocks = (g.context + 3) // 4
        segments = (blocks + 1023) // 1024
        self.index_prefix = ws("IndexPrefix", "i32", [rows])
        self.index_remaining = ws("IndexRemaining", "i32", [rows])
        self.index_greater = ws("IndexGreater", "i32", [rows])
        self.index_hist = ws("IndexHist", "i32", [rows, segments, 256])
        self.index_counts = ws("IndexCounts", "i32", [rows, 2, segments])
        self.index_offsets = ws("IndexOffsets", "i32", [rows, 2, segments])
        self.selected_idx = ws("SelectedIdx", "i32", [rows, 2051])
        self.sparse_max = ws("SparseMax", "f32", [rows, g.q_heads, QSA_SPLITS])
        self.sparse_den = ws("SparseDen", "f32", [rows, g.q_heads, QSA_SPLITS])
        self.sparse_out = ws("SparseOut", "f32", [rows, g.q_heads, QSA_SPLITS, g.head_dim])

        # MoE scratch
        self.router_logits = ws("RouterLogits", "f32", [rows, g.experts])
        self.ids = ws("Ids", "i32", [rows, g.top_k])
        self.prob = ws("Prob", "f32", [rows, g.top_k])
        self.counts = ws("Counts", "i32", [g.experts])
        self.offsets = ws("Offsets", "i32", [g.experts])
        self.tile_offsets = ws("TileOffsets", "i32", [g.experts])
        self.relative = ws("Relative", "i32", [rows, g.top_k])
        self.slot_map = ws("SlotMap", "i32", [rows, g.top_k])
        route_segs = (self.assignments + 1023) // 1024
        self.route_partial = ws("RoutePartial", "i32", [g.experts, route_segs])
        self.route_offsets = ws("RouteOffsets", "i32", [g.experts, route_segs])
        self.tile_expert = ws("TileExpert", "i32", [self.tiles])
        self.tile_row = ws("TileRow", "i32", [self.tiles])
        self.tile_count = ws("TileCount", "i32", [1])
        self.aq = ws("Aq", "i8", [rows, g.hidden])
        self.sa = ws("Sa", "f16", [rows, 1])
        self.dispatch = ws("Dispatch", "i8", [self.assignments, g.hidden])
        self.ds = ws("Ds", "f16", [self.assignments, 1])
        self.gu_low = ws("GuLow", "u32", [self.assignments, g.hidden // 8])
        self.gu_high = ws("GuHigh", "u32", [self.assignments, g.hidden // 8])
        self.gu_sum = ws("GuSum", "i32", [self.assignments])
        self.gu = ws("Gu", "f16", [self.assignments, 2 * g.intermediate])
        self.fq = ws("Fq", "i8", [self.assignments, g.intermediate])
        self.fs = ws("Fs", "f16", [self.assignments, 1])
        self.down_low = ws("DownLow", "u32", [self.assignments, g.intermediate // 8])
        self.down_high = ws("DownHigh", "u32", [self.assignments, g.intermediate // 8])
        self.down_sum = ws("DownSum", "i32", [self.assignments])
        self.expert_out = ws("ExpertOut", "f16", [self.assignments, g.hidden])

        # Shared FFN scratch
        self.shared_gate = ws("SharedGate", "f16", [rows, g.shared])
        self.shared_up = ws("SharedUp", "f16", [rows, g.shared])
        self.shared_act = ws("SharedAct", "f16", [rows, g.shared])
        self.shared_out = ws("SharedOut", "f16", [rows, g.hidden])
        self.shared_logit = ws("SharedLogit", "f16", [rows, 1])

        # Activation quantization scratch per width
        self.quant_q: dict[int, str] = {}
        self.quant_s: dict[int, str] = {}
        for width in sorted({g.hidden, g.qsa_width, g.gdn_v, g.shared}):
            self.quant_q[width] = ws(f"QuantQ{width}", "i8", [rows, width])
            self.quant_s[width] = ws(f"QuantS{width}", "f16", [rows, 1])

        # Q4 rotated activation scratch
        self.q4_q = ws("Q4Q", "i8", [rows, g.hidden])
        self.q4_s = ws("Q4S", "f16", [rows])

        # Head scratch
        self.head_last = ws("HeadLast", "f16", [1, g.hidden])
        self.head_q = ws("HeadQ", "i8", [head_rows, g.hidden])
        self.head_s = ws("HeadS", "f16", [head_rows, 1])
        self.head_q4_q = ws("HeadQ4Q", "i8", [head_rows, g.hidden])
        self.head_q4_s = ws("HeadQ4S", "f16", [head_rows])
        self.logits = logits_name or ws("Logits", "f32", [head_rows, g.vocab])
        gblocks = (g.vocab + 1023) // 1024
        self.top_values = ws("TopValues", "f32", [head_rows * gblocks])
        self.top_indices = ws("TopIndices", "i32", [head_rows * gblocks])
        self.top_invalid = ws("TopInvalid", "i32", [head_rows * gblocks])
        self.selected = selected_name or ws("Selected", "i32", [head_rows * 2])


def _emit_quant(
    em: KernelEmitter,
    name: str,
    x_buf: str,
    q_buf: str,
    s_buf: str,
    width: int,
    rows: int,
    symbolic: bool,
) -> None:
    from kernels.cuda.operators.op30_activation_quantization import activation_quantization

    em.emit(
        name,
        f"quant-{width}",
        lambda w=width: activation_quantization(w),
        dict(X=buf(x_buf), Mask=buf(f"W_quant_mask_{width}"), Q=buf(q_buf), S=buf(s_buf)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=False,
    )


def _emit_w8(
    em: KernelEmitter,
    name: str,
    q_buf: str,
    s_buf: str,
    w_prefix: str,
    out_buf: str,
    n: int,
    k: int,
    rows: int,
    symbolic: bool,
    out_dtype: str = "float16",
) -> None:
    from kernels.cuda.model.int8_projection import int8_projection

    bm = 64 if rows >= 256 else 16
    bn = 64
    bk = 128 if k % 128 == 0 else 64
    key = f"w8-{rows}-{n}-{k}-{out_dtype}-{bm}-{bn}-{bk}-dyn{int(symbolic)}"
    em.emit(
        name,
        key,
        lambda rows=rows, n=n, k=k, out_dtype=out_dtype, bm=bm, bn=bn, bk=bk, symbolic=symbolic: (
            int8_projection.__wrapped__(rows, n, k, out_dtype, bm, bn, bk, 0, dynamic_rows=symbolic)
        ),
        dict(
            A=buf(q_buf),
            Weight=buf(f"{w_prefix}_weight"),
            WeightScale=buf(f"{w_prefix}_scale"),
            TokenScale=buf(s_buf),
            Output=buf(out_buf),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )


def _emit_q4(
    em: KernelEmitter,
    name: str,
    x_buf: str,
    q4_q: str,
    q4_s: str,
    q4_prefix: str,
    signs_buf: str,
    out_buf: str,
    n: int,
    k: int,
    rows: int,
    symbolic: bool,
    *,
    emit_rotation: bool,
    out_dtype: str = "float16",
) -> None:
    from kernels.cuda.model.q4_projection import q4_projection
    from kernels.cuda.model.rotation_a8 import rotate_activation_a8

    if emit_rotation:
        em.emit(
            f"{name}/q4_rotation",
            f"rot-{rows}-{k}-dyn{int(symbolic)}",
            lambda rows=rows, k=k, symbolic=symbolic: rotate_activation_a8.__wrapped__(
                rows, k, dynamic_rows=symbolic
            ),
            dict(X=buf(x_buf), Signs=buf(signs_buf), Q=buf(q4_q), S=buf(q4_s)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    bm = 64 if rows >= 256 else 16
    bn = 128 if n >= 128 else 64
    bk = 256
    key = f"q4-{rows}-{n}-{k}-{out_dtype}-{bm}-{bn}-{bk}-dyn{int(symbolic)}"
    em.emit(
        name,
        key,
        lambda rows=rows, n=n, k=k, out_dtype=out_dtype, bm=bm, bn=bn, bk=bk, symbolic=symbolic: (
            q4_projection.__wrapped__(
                rows,
                n,
                k,
                output_dtype=out_dtype,
                BN=bn,
                BK=bk,
                stages=1,
                block_m=bm,
                dynamic_rows=symbolic,
            )
        ),
        dict(
            A=buf(q4_q),
            AS=buf(q4_s),
            W=buf(f"{q4_prefix}_packed"),
            S=buf(f"{q4_prefix}_scale"),
            Out=buf(out_buf),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )


def _emit_hc_proj(
    em: KernelEmitter,
    name: str,
    a_buf: str,
    w_buf: str,
    out_buf: str,
    n: int,
    k: int,
    rows: int,
    symbolic: bool,
    g: Geometry,
    *,
    silu: bool = False,
) -> None:
    from kernels.cuda.model.hyperconnection import hc_injection, hc_projection

    if not symbolic and rows <= 8 and n <= g.hc_streams:
        em.emit(
            name,
            f"hc-inj-{rows}-{n}-{k}",
            lambda rows=rows, n=n, k=k: hc_injection.__wrapped__(rows, n, k),
            dict(A=buf(a_buf), Weight=buf(w_buf), Output=buf(out_buf)),
            rows=rows,
            symbolic=False,
            raw_prim=True,
        )
        return
    large = rows >= 256 and n >= g.hc_rank
    bm = 64 if large else 16
    bn = 128 if large else (16 if n <= g.hc_streams else 64)
    gm = 4 if large else 0
    rg = g.hc_streams if (k == g.hc_width and n == g.hc_rank) else 1
    key = f"hc-proj-{rows}-{n}-{k}-{bm}-{bn}-{gm}-{int(silu)}-rg{rg}-dyn{int(symbolic)}"
    em.emit(
        name,
        key,
        lambda rows=rows, n=n, k=k, bm=bm, bn=bn, gm=gm, silu=silu, rg=rg, symbolic=symbolic: (
            hc_projection.__wrapped__(
                rows,
                n,
                k,
                block_m=bm,
                dtype="float16",
                block_n=bn,
                group_m=gm,
                silu=silu,
                streams=g.hc_streams,
                reduction_groups=rg,
                dynamic_rows=symbolic,
            )
        ),
        dict(A=buf(a_buf), W=buf(w_buf), C=buf(out_buf)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )


def _emit_bf16_proj(
    em: KernelEmitter,
    name: str,
    a_buf: str,
    w_buf: str,
    out_buf: str,
    n: int,
    k: int,
    rows: int,
    symbolic: bool,
    out_dtype: str = "float16",
) -> None:
    from kernels.cuda.model import flash_next as fn

    if n == 1 and out_dtype == "float16":
        em.emit(
            name,
            f"bf16-gate-{rows}-{k}-dyn{int(symbolic)}",
            lambda rows=rows, k=k, symbolic=symbolic: fn.scalar_bf16_projection.__wrapped__(
                rows, k, dynamic_rows=symbolic
            ),
            dict(A=buf(a_buf), Weight=buf(w_buf), Output=buf(out_buf)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
        return
    bm = 64 if rows >= 256 else 16
    bn = 64 if n >= 64 else 32
    key = f"bf16-{rows}-{n}-{k}-{out_dtype}-{bm}-{bn}-dyn{int(symbolic)}"
    em.emit(
        name,
        key,
        lambda rows=rows, n=n, k=k, out_dtype=out_dtype, bm=bm, bn=bn, symbolic=symbolic: (
            fn.dense_projection.__wrapped__(
                rows, n, k, "bfloat16", out_dtype, block_m=bm, block_n=bn, dynamic_rows=symbolic
            )
        ),
        dict(A=buf(a_buf), Weight=buf(w_buf), Output=buf(out_buf)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )


def _emit_qsa_private(
    em: KernelEmitter,
    prefix_name: str,
    start_slot: int,
    layer: int,
    w_prefix: str,
    wf: WorkspaceFrame,
    g: Geometry,
    rows: int,
    symbolic: bool,
    *,
    pos_buf: str = "Position",
    verify: bool = False,
    pending_prefix_buf: str | None = None,
) -> int:
    from kernels.cuda.model import flash_next as fn, qsa

    s = start_slot

    def nxt() -> str:
        nonlocal s
        name = f"{prefix_name}/k{s}"
        s += 1
        return name

    em.emit(
        nxt(),
        f"qsa-prep-{rows}-h{g.q_heads}-c{g.context}-dyn{int(symbolic)}",
        lambda: fn.qsa_prepare.__wrapped__(
            rows,
            g.context,
            heads=g.q_heads,
            kv_heads=g.kv_heads,
            is_neox_style=True,
            staged=True,
            dynamic_rows=symbolic,
        ),
        dict(
            QGate=buf(wf.qgate),
            Key=buf(wf.qsa_k),
            Value=buf(wf.qsa_v),
            QWeight=buf(f"{w_prefix}attn_q_norm.weight_value"),
            KWeight=buf(f"{w_prefix}attn_k_norm.weight_value"),
            Position=buf(pos_buf),
            Query=buf(wf.qsa_query),
            KCache=buf(wf.staged_k),
            VCache=buf(wf.staged_v),
            Gate=buf(wf.qsa_gate),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"qsa-store-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.kv_store.__wrapped__(rows, g.context, dynamic_rows=symbolic),
        dict(
            Key=buf(wf.staged_k),
            Value=buf(wf.staged_v),
            Position=buf(pos_buf),
            K=buf(f"State_{layer}_key"),
            V=buf(f"State_{layer}_value"),
            KS=buf(f"State_{layer}_key_scale"),
            VS=buf(f"State_{layer}_value_scale"),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    return s


def _emit_qsa_index_and_attn(
    em: KernelEmitter,
    prefix_name: str,
    start_slot: int,
    layer: int,
    w_prefix: str,
    wf: WorkspaceFrame,
    g: Geometry,
    rows: int,
    symbolic: bool,
    *,
    pos_buf: str = "Position",
    verify: bool = False,
    pending_prefix_buf: str | None = None,
) -> int:
    from kernels.cuda.model import flash_mtp as fm, qsa, qsa_attention as qsat

    s = start_slot

    def nxt() -> str:
        nonlocal s
        name = f"{prefix_name}/k{s}"
        s += 1
        return name

    em.emit(
        nxt(),
        f"idx-q-{rows}-dyn{int(symbolic)}",
        lambda: qsa.index_query.__wrapped__(rows, 0, dynamic_rows=symbolic),
        dict(
            QK=buf(wf.index_qk),
            Weight=buf(f"{w_prefix}index_q_norm.weight_value"),
            Position=buf(pos_buf),
            Query=buf(wf.index_q),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"idx-comp-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.index_compress.__wrapped__(rows, g.context, mrope=False, dynamic_rows=symbolic),
        dict(
            QK=buf(wf.index_qk),
            Pending=buf(f"State_{layer}_pending"),
            Weight=buf(f"{w_prefix}index_k_norm.weight_value"),
            Position=buf(pos_buf),
            Cache=buf(f"State_{layer}_index"),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    if verify:
        assert pending_prefix_buf is not None
        em.emit(
            nxt(),
            f"pending-prefix-{rows}-dyn{int(symbolic)}",
            lambda: fm.pending_prefix.__wrapped__(rows, dynamic_rows=symbolic),
            dict(
                QK=buf(wf.index_qk),
                State=buf(f"State_{layer}_pending"),
                Position=buf(pos_buf),
                Prefix=buf(pending_prefix_buf),
            ),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    em.emit(
        nxt(),
        f"idx-pend-{rows}-dyn{int(symbolic)}",
        lambda: qsa.index_pending.__wrapped__(rows, dynamic_rows=symbolic),
        dict(QK=buf(wf.index_qk), Position=buf(pos_buf), Pending=buf(f"State_{layer}_pending")),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"idx-scores-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.index_scores.__wrapped__(rows, g.context, dynamic_rows=symbolic),
        dict(
            Query=buf(wf.index_q),
            Cache=buf(f"State_{layer}_index"),
            Position=buf(pos_buf),
            Scores=buf(wf.score_buf),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    for shift in (24, 16, 8, 0):
        em.emit(
            nxt(),
            f"idx-hist-{rows}-c{g.context}-s{shift}-dyn{int(symbolic)}",
            lambda shift=shift: qsa.radix_histogram.__wrapped__(
                rows, g.context, shift, dynamic_rows=symbolic
            ),
            dict(
                Scores=buf(wf.score_buf),
                Prefix=buf(wf.index_prefix),
                Position=buf(pos_buf),
                Hist=buf(wf.index_hist),
            ),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
        em.emit(
            nxt(),
            f"idx-choose-{rows}-c{g.context}-s{shift}-dyn{int(symbolic)}",
            lambda shift=shift: qsa.radix_choose.__wrapped__(
                rows, g.context, shift, dynamic_rows=symbolic
            ),
            dict(
                Hist=buf(wf.index_hist),
                Prefix=buf(wf.index_prefix),
                Remaining=buf(wf.index_remaining),
                Position=buf(pos_buf),
            ),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    em.emit(
        nxt(),
        f"idx-cnt-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.selection_counts.__wrapped__(rows, g.context, dynamic_rows=symbolic),
        dict(
            Scores=buf(wf.score_buf),
            Prefix=buf(wf.index_prefix),
            Position=buf(pos_buf),
            Counts=buf(wf.index_counts),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"idx-off-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.selection_offsets.__wrapped__(rows, g.context, dynamic_rows=symbolic),
        dict(
            Counts=buf(wf.index_counts),
            Offsets=buf(wf.index_offsets),
            Greater=buf(wf.index_greater),
            Position=buf(pos_buf),
            Selected=buf(wf.selected_idx),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"idx-scat-{rows}-c{g.context}-dyn{int(symbolic)}",
        lambda: qsa.selection_scatter.__wrapped__(rows, g.context, dynamic_rows=symbolic),
        dict(
            Scores=buf(wf.score_buf),
            Prefix=buf(wf.index_prefix),
            Offsets=buf(wf.index_offsets),
            Greater=buf(wf.index_greater),
            Position=buf(pos_buf),
            Selected=buf(wf.selected_idx),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    single_buf = rows >= 256
    em.emit(
        nxt(),
        f"qsa-attn-{rows}-h{g.q_heads}-c{g.context}-sb{int(single_buf)}-dyn{int(symbolic)}",
        lambda: qsat.sparse_attention.__wrapped__(
            rows,
            g.context,
            splits=QSA_SPLITS,
            packed=True,
            block_size=32,
            threads=128,
            single_buffer=single_buf,
            dynamic_rows=symbolic,
            heads=g.q_heads,
        ),
        dict(
            Query=buf(wf.qsa_query),
            K=buf(f"State_{layer}_key"),
            V=buf(f"State_{layer}_value"),
            KS=buf(f"State_{layer}_key_scale"),
            VS=buf(f"State_{layer}_value_scale"),
            Selected=buf(wf.selected_idx),
            Position=buf(pos_buf),
            Max=buf(wf.sparse_max),
            Den=buf(wf.sparse_den),
            Out=buf(wf.sparse_out),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"qsa-merge-{rows}-h{g.q_heads}-dyn{int(symbolic)}",
        lambda: qsa.sparse_merge.__wrapped__(
            rows, QSA_SPLITS, dynamic_rows=symbolic, heads=g.q_heads
        ),
        dict(
            Max=buf(wf.sparse_max),
            Den=buf(wf.sparse_den),
            Out=buf(wf.sparse_out),
            Gate=buf(wf.qsa_gate),
            Output=buf(wf.qsa_out),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    return s


def _emit_expert_block(
    em: KernelEmitter,
    nxt,
    w_prefix: str,
    wf: WorkspaceFrame,
    g: Geometry,
    rows: int,
    symbolic: bool,
    *,
    large_hist: bool,
    fused_shared_swiglu: bool,
) -> None:
    from kernels.cuda.model import flash_next as fn, moe
    from kernels.cuda.model.e8p_exact import e8p_exact_grouped, split_a8
    from kernels.cuda.model.int8_swiglu import int8_swiglu
    from kernels.cuda.model.rotation_a8 import rotate_activation_a8

    bm = wf.expert_bm
    tiles = wf.tiles
    assignments = wf.assignments

    _emit_bf16_proj(
        em,
        nxt(),
        wf.mixed,
        f"{w_prefix}ffn_gate_inp.weight_value",
        wf.router_logits,
        g.experts,
        g.hidden,
        rows,
        symbolic,
        out_dtype="float32",
    )
    em.emit(
        nxt(),
        f"router-topk-{rows}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
        lambda: moe.router_topk.__wrapped__(rows, g.experts, g.top_k, dynamic_rows=symbolic),
        dict(Logits=buf(wf.router_logits), IDs=buf(wf.ids), Prob=buf(wf.prob)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    if large_hist:
        em.emit(
            nxt(),
            f"hist-loc-{rows}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
            lambda: moe.expert_histogram_local.__wrapped__(
                rows, g.experts, g.top_k, dynamic_rows=symbolic
            ),
            dict(IDs=buf(wf.ids), Partial=buf(wf.route_partial), Slots=buf(wf.relative)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
        em.emit(
            nxt(),
            f"hist-off-{rows}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
            lambda: moe.expert_histogram_offsets.__wrapped__(
                rows, g.experts, g.top_k, dynamic_rows=symbolic
            ),
            dict(
                Partial=buf(wf.route_partial), Offsets=buf(wf.route_offsets), Counts=buf(wf.counts)
            ),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
        em.emit(
            nxt(),
            f"hist-fin-{rows}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
            lambda: moe.expert_histogram_finish.__wrapped__(
                rows, g.experts, g.top_k, dynamic_rows=symbolic
            ),
            dict(IDs=buf(wf.ids), Offsets=buf(wf.route_offsets), Slots=buf(wf.relative)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    else:
        em.emit(
            nxt(),
            f"hist-{rows}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
            lambda: moe.expert_histogram.__wrapped__(
                rows, g.experts, g.top_k, dynamic_rows=symbolic
            ),
            dict(IDs=buf(wf.ids), Counts=buf(wf.counts), RelativeSlot=buf(wf.relative)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    em.emit(
        nxt(),
        f"exp-off-e{g.experts}-bm{bm}",
        lambda: moe.expert_offsets.__wrapped__(g.experts, bm),
        dict(
            Counts=buf(wf.counts),
            RowOffsets=buf(wf.offsets),
            TileOffsets=buf(wf.tile_offsets),
            TileCount=buf(wf.tile_count),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=True,
    )
    em.emit(
        nxt(),
        f"exp-tiles-{rows}-e{g.experts}-k{g.top_k}-bm{bm}-dyn{int(symbolic)}",
        lambda: moe.expert_tiles.__wrapped__(rows, g.experts, g.top_k, bm, dynamic_rows=symbolic),
        dict(
            Counts=buf(wf.counts),
            TileOffsets=buf(wf.tile_offsets),
            TileExpert=buf(wf.tile_expert),
            TileRow=buf(wf.tile_row),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"rot-hid-{rows}-{g.hidden}-dyn{int(symbolic)}",
        lambda: rotate_activation_a8.__wrapped__(rows, g.hidden, dynamic_rows=symbolic),
        dict(
            X=buf(wf.mixed),
            Signs=buf(f"{w_prefix}ffn_gate_up_exps.weight_signs"),
            Q=buf(wf.aq),
            S=buf(wf.sa),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    em.emit(
        nxt(),
        f"exp-disp-{rows}-{g.hidden}-e{g.experts}-k{g.top_k}-dyn{int(symbolic)}",
        lambda: moe.expert_dispatch.__wrapped__(
            rows, g.hidden, g.experts, g.top_k, scale_group=g.hidden, dynamic_rows=symbolic
        ),
        dict(
            A=buf(wf.aq),
            Scale=buf(wf.sa),
            IDs=buf(wf.ids),
            RelativeSlot=buf(wf.relative),
            RowOffsets=buf(wf.offsets),
            D=buf(wf.dispatch),
            DS=buf(wf.ds),
            SlotMap=buf(wf.slot_map),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )

    # Gate/Up exact E8P + /a8_split
    gu_name = nxt()
    em.emit(
        f"{gu_name}/a8_split",
        f"split-{assignments}-{g.hidden}-dyn{int(symbolic)}",
        lambda: split_a8.__wrapped__(assignments, g.hidden, dynamic_rows=symbolic),
        dict(A=buf(wf.dispatch), Low=buf(wf.gu_low), High=buf(wf.gu_high), Sum=buf(wf.gu_sum)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
        multiplier=g.top_k,
    )
    em.emit(
        gu_name,
        f"expert-gu-{assignments}-e{g.experts}-t{tiles}-n{2 * g.intermediate}-k{g.hidden}-bm{bm}-dyn{int(symbolic)}",
        lambda: e8p_exact_grouped.__wrapped__(
            assignments,
            g.experts,
            tiles,
            2 * g.intermediate,
            g.hidden,
            block_m=bm,
            stages=2,
            dynamic_rows=symbolic,
        ),
        dict(
            Low=buf(wf.gu_low),
            High=buf(wf.gu_high),
            Sum=buf(wf.gu_sum),
            P=buf(f"{w_prefix}ffn_gate_up_exps.weight_packed"),
            Book=buf("W_e8p_nibble_book"),
            WS=buf(f"{w_prefix}ffn_gate_up_exps.weight_scale"),
            AS=buf(wf.ds),
            Counts=buf(wf.counts),
            Offsets=buf(wf.offsets),
            TE=buf(wf.tile_expert),
            TR=buf(wf.tile_row),
            TC=buf(wf.tile_count),
            Out=buf(wf.gu),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
        multiplier=g.top_k,
    )

    em.emit(
        nxt(),
        f"rot-ffn-{assignments}-{g.intermediate}-dyn{int(symbolic)}",
        lambda: rotate_activation_a8.__wrapped__(
            assignments, g.intermediate, swiglu=True, dynamic_rows=symbolic
        ),
        dict(
            X=buf(wf.gu),
            Signs=buf(f"{w_prefix}ffn_down_exps.weight_signs"),
            Q=buf(wf.fq),
            S=buf(wf.fs),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
        multiplier=g.top_k,
    )

    # Down exact E8P + /a8_split
    down_name = nxt()
    em.emit(
        f"{down_name}/a8_split",
        f"split-{assignments}-{g.intermediate}-dyn{int(symbolic)}",
        lambda: split_a8.__wrapped__(assignments, g.intermediate, dynamic_rows=symbolic),
        dict(A=buf(wf.fq), Low=buf(wf.down_low), High=buf(wf.down_high), Sum=buf(wf.down_sum)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
        multiplier=g.top_k,
    )
    em.emit(
        down_name,
        f"expert-down-{assignments}-e{g.experts}-t{tiles}-n{g.hidden}-k{g.intermediate}-bm{bm}-dyn{int(symbolic)}",
        lambda: e8p_exact_grouped.__wrapped__(
            assignments,
            g.experts,
            tiles,
            g.hidden,
            g.intermediate,
            block_m=bm,
            stages=2,
            dynamic_rows=symbolic,
        ),
        dict(
            Low=buf(wf.down_low),
            High=buf(wf.down_high),
            Sum=buf(wf.down_sum),
            P=buf(f"{w_prefix}ffn_down_exps.weight_packed"),
            Book=buf("W_e8p_nibble_book"),
            WS=buf(f"{w_prefix}ffn_down_exps.weight_scale"),
            AS=buf(wf.fs),
            Counts=buf(wf.counts),
            Offsets=buf(wf.offsets),
            TE=buf(wf.tile_expert),
            TR=buf(wf.tile_row),
            TC=buf(wf.tile_count),
            Out=buf(wf.expert_out),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
        multiplier=g.top_k,
    )

    # Shared expert
    _emit_quant(
        em, nxt(), wf.mixed, wf.quant_q[g.hidden], wf.quant_s[g.hidden], g.hidden, rows, symbolic
    )
    if fused_shared_swiglu:
        em.emit(
            nxt(),
            f"swiglu-w8-{rows}-{g.shared}-{g.hidden}-dyn{int(symbolic)}",
            lambda: int8_swiglu.__wrapped__(rows, g.shared, g.hidden, dynamic_rows=symbolic),
            dict(
                A=buf(wf.quant_q[g.hidden]),
                Gate=buf(f"{w_prefix}ffn_gate_shexp.weight_weight"),
                Up=buf(f"{w_prefix}ffn_up_shexp.weight_weight"),
                GateScale=buf(f"{w_prefix}ffn_gate_shexp.weight_scale"),
                UpScale=buf(f"{w_prefix}ffn_up_shexp.weight_scale"),
                TokenScale=buf(wf.quant_s[g.hidden]),
                Output=buf(wf.shared_act),
            ),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    else:
        _emit_w8(
            em,
            nxt(),
            wf.quant_q[g.hidden],
            wf.quant_s[g.hidden],
            f"{w_prefix}ffn_gate_shexp.weight",
            wf.shared_gate,
            g.shared,
            g.hidden,
            rows,
            symbolic,
        )
        _emit_w8(
            em,
            nxt(),
            wf.quant_q[g.hidden],
            wf.quant_s[g.hidden],
            f"{w_prefix}ffn_up_shexp.weight",
            wf.shared_up,
            g.shared,
            g.hidden,
            rows,
            symbolic,
        )
        em.emit(
            nxt(),
            f"swiglu-{rows}-{g.shared}-dyn{int(symbolic)}",
            lambda: fn.swiglu.__wrapped__(rows, g.shared, dynamic_rows=symbolic),
            dict(Gate=buf(wf.shared_gate), Up=buf(wf.shared_up), Output=buf(wf.shared_act)),
            rows=rows,
            symbolic=symbolic,
            raw_prim=not symbolic,
        )
    _emit_quant(
        em,
        nxt(),
        wf.shared_act,
        wf.quant_q[g.shared],
        wf.quant_s[g.shared],
        g.shared,
        rows,
        symbolic,
    )
    _emit_w8(
        em,
        nxt(),
        wf.quant_q[g.shared],
        wf.quant_s[g.shared],
        f"{w_prefix}ffn_down_shexp.weight",
        wf.shared_out,
        g.hidden,
        g.shared,
        rows,
        symbolic,
    )
    _emit_bf16_proj(
        em,
        nxt(),
        wf.mixed,
        f"{w_prefix}ffn_gate_inp_shexp.weight_value",
        wf.shared_logit,
        1,
        g.hidden,
        rows,
        symbolic,
    )
    em.emit(
        nxt(),
        f"moe-comb-{rows}-{g.hidden}-a{assignments}-k{g.top_k}-dyn{int(symbolic)}",
        lambda: moe.moe_combine.__wrapped__(
            rows, g.hidden, assignments, g.top_k, dynamic_rows=symbolic
        ),
        dict(
            Expert=buf(wf.expert_out),
            SlotMap=buf(wf.slot_map),
            Prob=buf(wf.prob),
            Shared=buf(wf.shared_out),
            SharedGate=buf(wf.shared_logit),
            Output=buf(wf.block),
        ),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )


def emit_target_program(
    em: KernelEmitter, reg: BufferRegistry, g: Geometry, *, mode: str
) -> WorkspaceFrame:
    """Emit either 'decode' (m=1, fixed) or 'prefill_m4096' (m=4096, dynamic 1..4096)."""
    from kernels.cuda.model import (
        control,
        flash_control as fc,
        flash_next as fn,
        greedy,
        hyperconnection as hc,
        ple,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
    from kernels.cuda.operators.op09_gdn_gates import _compile_gates

    is_prefill = mode == "prefill"
    rows = CHUNK if is_prefill else 1
    symbolic = is_prefill
    prog = "prefill_m4096" if is_prefill else "decode"
    head_prog = "head_m4096" if is_prefill else "head_m1"
    wf = WorkspaceFrame(
        reg,
        g,
        "M4096" if is_prefill else "M1",
        rows,
        expert_bm=EXPERT_BM_PREFILL if is_prefill else EXPERT_BM_DECODE,
        score_buf=f"TargetIndexScoresM{rows}",
        embedding_name=f"M{rows}_Embedding",
        ple_name=f"M{rows}_Ple",
        logits_name="Logits",
        selected_name="Selected",
        head_rows=1,
    )
    history_out = f"M{rows}_HistoryOut"

    # begin
    em.emit(
        f"{prog}/begin/k0",
        f"hc-init-{rows}-{g.hidden}-dyn{int(symbolic)}",
        lambda: fn.hc_initialize.__wrapped__(rows, g.hidden, g.hc_streams, dynamic_rows=symbolic),
        dict(Embedding=buf(wf.embedding), Residual=buf(wf.residual)),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )

    def emit_mixer(
        nxt, w_prefix: str, inject_buf: str | None, *, combine_norm: bool, prev_inject: str | None
    ) -> None:
        if combine_norm:
            assert prev_inject is not None
            em.emit(
                nxt(),
                f"hc-cn-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_combine_norm.__wrapped__(
                    rows, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=symbolic
                ),
                dict(
                    Block=buf(wf.block),
                    Residual=buf(wf.residual),
                    Inject=buf(prev_inject),
                    Weight=buf(f"{w_prefix}norm.weight_value"),
                    Output=buf(wf.residual),
                    Normed=buf(wf.normed),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
        else:
            em.emit(
                nxt(),
                f"hc-norm-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_norm.__wrapped__(
                    rows, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=symbolic
                ),
                dict(
                    Residual=buf(wf.residual),
                    Weight=buf(f"{w_prefix}norm.weight_value"),
                    Normed=buf(wf.normed),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
        if not is_prefill:
            em.emit(
                nxt(),
                f"hc-dp-{rows}-{g.hc_rank}-{g.hc_width}",
                lambda: hc.hc_down_partial.__wrapped__(rows, g.hc_rank, g.hc_width, 4),
                dict(
                    A=buf(wf.normed),
                    W=buf(f"{w_prefix}down.weight_value"),
                    Partials=buf(wf.hc_partials),
                ),
                rows=rows,
                symbolic=False,
                raw_prim=True,
            )
            em.emit(
                nxt(),
                f"hc-df-{rows}-{g.hc_rank}",
                lambda: hc.hc_down_finish.__wrapped__(rows, g.hc_rank, 4, g.hc_streams),
                dict(Partials=buf(wf.hc_partials), Out=buf(wf.activated)),
                rows=rows,
                symbolic=False,
                raw_prim=True,
            )
            em.emit(
                nxt(),
                f"hc-um-{rows}-{g.hidden}-{g.hc_rank}",
                lambda: hc.hc_up_mix.__wrapped__(rows, g.hidden, g.hc_rank),
                dict(
                    A=buf(wf.activated),
                    W=buf(f"{w_prefix}up.weight_value"),
                    Normed=buf(wf.normed),
                    Out=buf(wf.mixed),
                ),
                rows=rows,
                symbolic=False,
                raw_prim=True,
            )
        else:
            _emit_hc_proj(
                em,
                nxt(),
                wf.normed,
                f"{w_prefix}down.weight_value",
                wf.activated,
                g.hc_rank,
                g.hc_width,
                rows,
                symbolic,
                g,
                silu=True,
            )
            _emit_hc_proj(
                em,
                nxt(),
                wf.activated,
                f"{w_prefix}up.weight_value",
                wf.up,
                g.hc_width,
                g.hc_rank,
                rows,
                symbolic,
                g,
                silu=False,
            )
            em.emit(
                nxt(),
                f"hc-mix-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_mix.__wrapped__(
                    rows, g.hidden, g.hc_streams, "float16", dynamic_rows=symbolic
                ),
                dict(Normed=buf(wf.normed), Up=buf(wf.up), Mixed=buf(wf.mixed)),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
        if inject_buf is not None:
            _emit_hc_proj(
                em,
                nxt(),
                wf.normed,
                f"{w_prefix}inject.weight_value",
                inject_buf,
                g.hc_streams,
                g.hc_width,
                rows,
                symbolic,
                g,
            )

    for layer in range(g.layers):
        slot = 0

        def nxt(layer=layer) -> str:
            nonlocal slot
            name = f"{prog}/layer{layer}/k{slot}"
            slot += 1
            return name

        w_prefix = f"W_blk.{layer}."
        if layer == g.ple_layer:
            # 9 PLE ops (quantize(ple) was at the end of layer 0!)
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ple_key.weight",
                wf.ple_key,
                g.hc_width,
                g.hidden,
                rows,
                symbolic,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ple_value.weight",
                wf.ple_value,
                g.hidden,
                g.hidden,
                rows,
                symbolic,
            )
            em.emit(
                nxt(),
                f"hc-norm-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_norm.__wrapped__(
                    rows, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=symbolic
                ),
                dict(
                    Residual=buf(wf.ple_key),
                    Weight=buf(f"{w_prefix}ple_norm_key.weight_value"),
                    Normed=buf(wf.ple_normed_key),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"hc-norm-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_norm.__wrapped__(
                    rows, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=symbolic
                ),
                dict(
                    Residual=buf(wf.residual),
                    Weight=buf(f"{w_prefix}ple_norm_query.weight_value"),
                    Normed=buf(wf.ple_normed_query),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"ple-gate-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: ple.ple_gate.__wrapped__(
                    rows, g.hidden, g.hc_streams, "float16", dynamic_rows=symbolic
                ),
                dict(
                    Key=buf(wf.ple_normed_key),
                    Query=buf(wf.ple_normed_query),
                    Value=buf(wf.ple_value),
                    Gated=buf(wf.ple_gated),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"hc-norm-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_norm.__wrapped__(
                    rows, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=symbolic
                ),
                dict(
                    Residual=buf(wf.ple_gated),
                    Weight=buf(f"{w_prefix}ple_norm_conv.weight_value"),
                    Normed=buf(wf.ple_normed),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"ple-conv-{rows}-{g.hc_width}-dyn{int(symbolic)}",
                lambda: ple.ple_conv.__wrapped__(rows, g.hc_width, dynamic_rows=symbolic),
                dict(
                    Normed=buf(wf.ple_normed),
                    Gated=buf(wf.ple_gated),
                    State=buf("State_ple"),
                    Weight=buf("PleConvHalf"),
                    Output=buf(wf.ple_out),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"ple-hist-{rows}-{g.hc_width}-dyn{int(symbolic)}",
                lambda: ple.ple_history.__wrapped__(rows, g.hc_width, dynamic_rows=symbolic),
                dict(Normed=buf(wf.ple_normed), State=buf("State_ple"), NextState=buf("State_ple")),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"res-add-{rows}-{g.hc_width}-dyn{int(symbolic)}",
                lambda: fn.residual_add.__wrapped__(rows, g.hc_width, dynamic_rows=symbolic),
                dict(X=buf(wf.residual), Update=buf(wf.ple_out), Output=buf(wf.residual)),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )

        # Attention HC mixer (prefill fuses previous layer's FFN combine for layers >= 2)
        fuse_prev = is_prefill and layer > g.ple_layer
        emit_mixer(
            nxt,
            f"{w_prefix}hc_attn_",
            wf.inject_attn,
            combine_norm=fuse_prev,
            prev_inject=wf.inject_ffn,
        )
        _emit_quant(
            em,
            nxt(),
            wf.mixed,
            wf.quant_q[g.hidden],
            wf.quant_s[g.hidden],
            g.hidden,
            rows,
            symbolic,
        )

        if not g.is_attention(layer):
            q4_signs = f"Q4_blk.{layer}.attn_gate_signs"
            _emit_q4(
                em,
                nxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_qkv",
                q4_signs,
                wf.qkv,
                g.conv_channels,
                g.hidden,
                rows,
                symbolic,
                emit_rotation=True,
            )
            _emit_q4(
                em,
                nxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_gate",
                q4_signs,
                wf.z,
                g.gdn_v,
                g.hidden,
                rows,
                symbolic,
                emit_rotation=False,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ssm_alpha.weight",
                wf.alpha,
                g.v_heads,
                g.hidden,
                rows,
                symbolic,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ssm_beta.weight",
                wf.beta_raw,
                g.v_heads,
                g.hidden,
                rows,
                symbolic,
            )
            em.emit(
                nxt(),
                f"gdn-gates-vh{g.v_heads}",
                lambda: _compile_gates(parameter_mode="a_log", heads=g.v_heads),
                dict(
                    A=buf(wf.alpha),
                    B=buf(wf.beta_raw),
                    Parameter=buf(f"{w_prefix}ssm_a_log_value"),
                    DtBias=buf(f"{w_prefix}ssm_dt.bias_value"),
                    G=buf(wf.g_gate),
                    Beta=buf(wf.beta),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=False,
            )
            em.emit(
                nxt(),
                f"gdn-conv-{rows}-kh{g.k_heads}-vh{g.v_heads}-dyn{int(symbolic)}",
                lambda: gdn_conv_prep.__wrapped__(
                    B=1,
                    tokens=rows,
                    compact_decode=(rows == 1),
                    normalize_round_fp16=False,
                    conv_product_round_fp16=False,
                    weight_dtype="float32",
                    dynamic_tokens=symbolic,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    X=buf(wf.qkv),
                    W=buf(f"{w_prefix}ssm_conv1d.weight_value"),
                    HI=buf(f"State_{layer}_conv"),
                    lengths=buf("Length"),
                    positions=buf("Position"),
                    Q=buf(wf.gdn_q),
                    K=buf(wf.gdn_k),
                    V=buf(wf.gdn_v),
                    HO=buf(history_out),
                    positions_out=buf("PositionOut"),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            # (Copy history_out -> State_{layer}_conv is inserted by Rust plan.rs at history_at!)
            gdn_threads = 32 if is_prefill else 128
            gdn_vt = 16 if is_prefill else 32
            em.emit(
                nxt(),
                f"gdn-seq-{rows}-kh{g.k_heads}-vh{g.v_heads}-t{gdn_threads}-v{gdn_vt}-dyn{int(symbolic)}",
                lambda: _gdn_sequence(
                    rows,
                    threads=gdn_threads,
                    value_tile=gdn_vt,
                    in_place=True,
                    compact=False,
                    prefetch_qk=is_prefill,
                    dynamic_rows=symbolic,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    Q=buf(wf.gdn_q),
                    K=buf(wf.gdn_k),
                    V=buf(wf.gdn_v),
                    G=buf(wf.g_gate),
                    Beta=buf(wf.beta),
                    State=buf(f"State_{layer}_gdn"),
                    Prefix=buf(wf.gdn_prefix_dummy),
                    Out=buf(wf.recurrent),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            em.emit(
                nxt(),
                f"gdn-sig-{rows}-vh{g.v_heads}-dyn{int(symbolic)}",
                lambda: fn.gdn_sigmoid_norm.__wrapped__(
                    rows, heads=g.v_heads, dynamic_rows=symbolic
                ),
                dict(
                    X=buf(wf.recurrent),
                    Z=buf(wf.z),
                    Weight=buf(f"{w_prefix}ssm_norm.weight_value"),
                    Y=buf(wf.gated),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
            _emit_quant(
                em,
                nxt(),
                wf.gated,
                wf.quant_q[g.gdn_v],
                wf.quant_s[g.gdn_v],
                g.gdn_v,
                rows,
                symbolic,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.gdn_v],
                wf.quant_s[g.gdn_v],
                f"{w_prefix}ssm_out.weight",
                wf.block,
                g.hidden,
                g.gdn_v,
                rows,
                symbolic,
            )
        else:
            _emit_q4(
                em,
                nxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_q",
                f"Q4_blk.{layer}.attn_q_signs",
                wf.qgate,
                2 * g.qsa_width,
                g.hidden,
                rows,
                symbolic,
                emit_rotation=True,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}attn_k.weight",
                wf.qsa_k,
                g.kv_width,
                g.hidden,
                rows,
                symbolic,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}attn_v.weight",
                wf.qsa_v,
                g.kv_width,
                g.hidden,
                rows,
                symbolic,
            )
            slot = _emit_qsa_private(
                em, f"{prog}/layer{layer}", slot, layer, w_prefix, wf, g, rows, symbolic
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}index_qk.weight",
                wf.index_qk,
                640,
                g.hidden,
                rows,
                symbolic,
            )
            slot = _emit_qsa_index_and_attn(
                em, f"{prog}/layer{layer}", slot, layer, w_prefix, wf, g, rows, symbolic
            )
            _emit_quant(
                em,
                nxt(),
                wf.qsa_out,
                wf.quant_q[g.qsa_width],
                wf.quant_s[g.qsa_width],
                g.qsa_width,
                rows,
                symbolic,
            )
            _emit_w8(
                em,
                nxt(),
                wf.quant_q[g.qsa_width],
                wf.quant_s[g.qsa_width],
                f"{w_prefix}attn_output.weight",
                wf.block,
                g.hidden,
                g.qsa_width,
                rows,
                symbolic,
            )

        if not is_prefill:
            em.emit(
                nxt(),
                f"hc-comb-{rows}-{g.hidden}",
                lambda: hc.hc_combine.__wrapped__(rows, g.hidden, g.hc_streams, "float16"),
                dict(
                    Block=buf(wf.block),
                    Residual=buf(wf.residual),
                    Inject=buf(wf.inject_attn),
                    Output=buf(wf.residual),
                ),
                rows=rows,
                symbolic=False,
                raw_prim=True,
            )

        # FFN HC mixer (prefill fuses attn combine into FFN combine_norm)
        emit_mixer(
            nxt,
            f"{w_prefix}hc_ffn_",
            wf.inject_ffn,
            combine_norm=is_prefill,
            prev_inject=wf.inject_attn,
        )
        _emit_expert_block(
            em,
            nxt,
            w_prefix,
            wf,
            g,
            rows,
            symbolic,
            large_hist=is_prefill,
            fused_shared_swiglu=not is_prefill,
        )

        # Trailing hc_combine (not fused in decode, or layer 0 before PLE, or last layer before head)
        if not is_prefill or layer == 0 or layer == g.layers - 1:
            em.emit(
                nxt(),
                f"hc-comb-{rows}-{g.hidden}-dyn{int(symbolic)}",
                lambda: hc.hc_combine.__wrapped__(
                    rows, g.hidden, g.hc_streams, "float16", dynamic_rows=symbolic
                ),
                dict(
                    Block=buf(wf.block),
                    Residual=buf(wf.residual),
                    Inject=buf(wf.inject_ffn),
                    Output=buf(wf.residual),
                ),
                rows=rows,
                symbolic=symbolic,
                raw_prim=not symbolic,
            )
        if layer == 0:
            # Quantize PLE input at end of layer 0 (consumed by layer 1's first kernel!)
            _emit_quant(
                em,
                nxt(),
                wf.ple,
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                g.hidden,
                rows,
                symbolic,
            )

    # end: advance Position
    em.emit(
        f"{prog}/end/k0",
        f"advance-{rows}-dyn{int(symbolic)}",
        lambda: control.advance.__wrapped__(rows, dynamic_rows=symbolic),
        dict(Step=buf("Position")),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )

    # head
    hslot = 0

    def hnxt() -> str:
        nonlocal hslot
        name = f"{head_prog}/body/k{hslot}"
        hslot += 1
        return name

    emit_mixer(hnxt, "W_output_hc_", None, combine_norm=False, prev_inject=None)
    if is_prefill:
        em.emit(
            f"{head_prog}/body/logical_gather",
            f"gather-last-{rows}-{g.hidden}",
            lambda: fn.gather_last_row.__wrapped__(rows, g.hidden, dynamic_rows=True),
            dict(Source=buf(wf.mixed), Destination=buf(wf.head_last)),
            rows=rows,
            symbolic=True,
            raw_prim=True,
        )
        head_input = wf.head_last
    else:
        head_input = wf.mixed

    _emit_quant(em, hnxt(), head_input, wf.head_q, wf.head_s, g.hidden, 1, False)
    _emit_q4(
        em,
        hnxt(),
        head_input,
        wf.head_q4_q,
        wf.head_q4_s,
        "Q4_output",
        "Q4_output_signs",
        wf.logits,
        g.vocab,
        g.hidden,
        1,
        False,
        emit_rotation=True,
        out_dtype="float32",
    )
    em.emit(
        hnxt(),
        f"greedy-part-1-{g.vocab}",
        lambda: greedy.greedy_partials.__wrapped__(g.vocab, 1),
        dict(
            Logits=buf(wf.logits),
            Values=buf(wf.top_values),
            Indices=buf(wf.top_indices),
            Invalid=buf(wf.top_invalid),
        ),
        rows=1,
        symbolic=False,
        raw_prim=True,
    )
    em.emit(
        hnxt(),
        f"greedy-merge-1-{g.vocab}",
        lambda: greedy.greedy_merge.__wrapped__(g.vocab, 1),
        dict(
            Values=buf(wf.top_values),
            Indices=buf(wf.top_indices),
            Invalid=buf(wf.top_invalid),
            Output=buf(wf.selected),
        ),
        rows=1,
        symbolic=False,
        raw_prim=True,
    )
    em.emit(
        hnxt(),
        "control-selection",
        lambda: fc.selection.__wrapped__(),
        dict(Pair=buf(wf.selected), Token=buf("Token"), Status=buf("Status")),
        rows=1,
        symbolic=False,
        raw_prim=True,
    )

    # MTP hidden capture for this width
    em.emit(
        f"mtp_capture_m{rows}/body/k0",
        f"capture-{rows}-{g.hc_width}-r{CHUNK}-dyn{int(symbolic)}",
        lambda: fc.capture.__wrapped__(rows, g.hc_width, ring=CHUNK, dynamic_rows=symbolic),
        dict(Hidden=buf(wf.residual), Position=buf("Position"), Ring=buf("MtpHiddenRing")),
        rows=rows,
        symbolic=symbolic,
        raw_prim=not symbolic,
    )
    return wf


def emit_unified_decode(
    em: KernelEmitter, reg: BufferRegistry, g: Geometry
) -> tuple[WorkspaceFrame, dict]:
    """Emit flash_decode/*, flash_decode/packet/*, flash_decode_ple, flash_decode_state/*."""
    from kernels.cuda.model import (
        decode_packet,
        flash_next as fn,
        greedy,
        hyperconnection as hc,
        ple,
        qsa,
        qsa_attention as qsat,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.model.independent_rows import history_commit, independent_rows
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
    from kernels.cuda.operators.op09_gdn_gates import _compile_gates

    # Canonical decode arenas (1024 computation capacity, 128 head/logits capacity)
    reg.add("FlashDecode_M1_Embedding", "f16", [DECODE_CAP, g.hidden], "workspace")
    reg.add("FlashDecode_M1_Ple", "f16", [DECODE_CAP, g.hidden], "workspace")
    reg.add("FlashDecode_Residual", "f16", [DECODE_CAP, g.hc_streams, g.hidden], "workspace")
    reg.add("FlashDecode_Logits", "f32", [HEAD_CAP, g.vocab], "workspace")
    reg.add("FlashDecode_Selected", "i32", [HEAD_CAP, 2], "workspace")
    reg.add("FlashMixedResidual", "f16", [DECODE_CAP, g.hc_streams, g.hidden], "workspace")
    reg.add("FlashMixedHeadResidual", "f16", [HEAD_CAP, g.hc_streams, g.hidden], "workspace")

    wf = WorkspaceFrame(
        reg,
        g,
        "FlashDecode",
        DECODE_CAP,
        expert_bm=EXPERT_BM_DECODE,
        score_buf=f"TargetIndexScoresM{SEG_CAP}",
        residual_name="FlashDecode_Residual",
        embedding_name="FlashDecode_M1_Embedding",
        ple_name="FlashDecode_M1_Ple",
        logits_name="FlashDecode_Logits",
        selected_name="FlashDecode_Selected",
        head_rows=HEAD_CAP,
    )

    # Row strides shared between flash_decode, flash_decode_state, and mixed.rs
    row_stride_roles = {
        "M1_Embedding": ("FlashDecode_M1_Embedding", 2 * g.hidden),
        "M1_Ple": ("FlashDecode_M1_Ple", 2 * g.hidden),
        "Residual": ("FlashDecode_Residual", 2 * g.hc_width),
        "Logits": ("FlashDecode_Logits", 4 * g.vocab),
        "Selected": ("FlashDecode_Selected", 8),
        "PleNormed": (wf.ple_normed, 2 * g.hc_width),
        "PleGated": (wf.ple_gated, 2 * g.hc_width),
        "PleOut": (wf.ple_out, 2 * g.hc_width),
        "Qkv": (wf.qkv, 2 * g.conv_channels),
        "GGate": (wf.g_gate, 4 * g.v_heads),
        "Beta": (wf.beta, 4 * g.v_heads),
        "Recurrent": (wf.recurrent, 2 * g.gdn_v),
        "QGate": (wf.qgate, 2 * 2 * g.qsa_width),
        "QsaK": (wf.qsa_k, 2 * g.kv_width),
        "QsaV": (wf.qsa_v, 2 * g.kv_width),
        "IndexQK": (wf.index_qk, 2 * 640),
        "QsaOut": (wf.qsa_out, 2 * g.qsa_width),
    }
    row_strides = {role_name: stride for role_name, (_, stride) in row_stride_roles.items()}

    # flash_decode/begin (canonical + 1-1 specialization so unified_decode/local is nonempty)
    em.emit(
        "flash_decode/begin/k0",
        f"hc-init-{DECODE_CAP}-{g.hidden}-dyn1",
        lambda: fn.hc_initialize.__wrapped__(DECODE_CAP, g.hidden, g.hc_streams, dynamic_rows=True),
        dict(Embedding=buf(wf.embedding), Residual=buf(wf.residual)),
        rows=DECODE_CAP,
        symbolic=True,
    )
    em.emit(
        "flash_decode/begin/k0/rows/1-2",
        f"hc-init-2-{g.hidden}-dyn1",
        lambda: fn.hc_initialize.__wrapped__(2, g.hidden, g.hc_streams, dynamic_rows=True),
        dict(Embedding=buf(wf.embedding), Residual=buf(wf.residual)),
        rows=2,
        symbolic=True,
    )

    def emit_decode_mixer(
        nxt, w_prefix: str, inject_buf: str | None, cap: int, res_buf: str
    ) -> None:
        em.emit(
            nxt(),
            f"hc-norm-{cap}-{g.hidden}-dyn1",
            lambda cap=cap: hc.hc_norm.__wrapped__(
                cap, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=True
            ),
            dict(
                Residual=buf(res_buf),
                Weight=buf(f"{w_prefix}norm.weight_value"),
                Normed=buf(wf.normed),
            ),
            rows=cap,
            symbolic=True,
        )
        _emit_hc_proj(
            em,
            nxt(),
            wf.normed,
            f"{w_prefix}down.weight_value",
            wf.down,
            g.hc_rank,
            g.hc_width,
            cap,
            True,
            g,
            silu=False,
        )
        em.emit(
            nxt(),
            f"hc-silu-{cap}-{g.hc_rank}-dyn1",
            lambda cap=cap: hc.hc_silu.__wrapped__(
                cap, g.hc_rank, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(Down=buf(wf.down), Activated=buf(wf.activated)),
            rows=cap,
            symbolic=True,
        )
        _emit_hc_proj(
            em,
            nxt(),
            wf.activated,
            f"{w_prefix}up.weight_value",
            wf.up,
            g.hc_width,
            g.hc_rank,
            cap,
            True,
            g,
            silu=False,
        )
        em.emit(
            nxt(),
            f"hc-mix-{cap}-{g.hidden}-dyn1",
            lambda cap=cap: hc.hc_mix.__wrapped__(
                cap, g.hidden, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(Normed=buf(wf.normed), Up=buf(wf.up), Mixed=buf(wf.mixed)),
            rows=cap,
            symbolic=True,
        )
        if inject_buf is not None:
            _emit_hc_proj(
                em,
                nxt(),
                wf.normed,
                f"{w_prefix}inject.weight_value",
                inject_buf,
                g.hc_streams,
                g.hc_width,
                cap,
                True,
                g,
            )

    # Layer stages: ple (7), pre (11/12/13), post (28/29)
    for layer in range(g.layers):
        w_prefix = f"W_blk.{layer}."
        if layer == g.ple_layer:
            pslot = 0

            def pnxt() -> str:
                nonlocal pslot
                n = f"flash_decode/layer{layer}/ple/k{pslot}"
                pslot += 1
                return n

            _emit_quant(
                em,
                pnxt(),
                wf.ple,
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                g.hidden,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                pnxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ple_key.weight",
                wf.ple_key,
                g.hc_width,
                g.hidden,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                pnxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ple_value.weight",
                wf.ple_value,
                g.hidden,
                g.hidden,
                DECODE_CAP,
                True,
            )
            em.emit(
                pnxt(),
                f"hc-norm-{DECODE_CAP}-{g.hidden}-dyn1",
                lambda: hc.hc_norm.__wrapped__(
                    DECODE_CAP, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=True
                ),
                dict(
                    Residual=buf(wf.ple_key),
                    Weight=buf(f"{w_prefix}ple_norm_key.weight_value"),
                    Normed=buf(wf.ple_normed_key),
                ),
                rows=DECODE_CAP,
                symbolic=True,
            )
            em.emit(
                pnxt(),
                f"hc-norm-{DECODE_CAP}-{g.hidden}-dyn1",
                lambda: hc.hc_norm.__wrapped__(
                    DECODE_CAP, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=True
                ),
                dict(
                    Residual=buf(wf.residual),
                    Weight=buf(f"{w_prefix}ple_norm_query.weight_value"),
                    Normed=buf(wf.ple_normed_query),
                ),
                rows=DECODE_CAP,
                symbolic=True,
            )
            em.emit(
                pnxt(),
                f"ple-gate-{DECODE_CAP}-{g.hidden}-dyn1",
                lambda: ple.ple_gate.__wrapped__(
                    DECODE_CAP, g.hidden, g.hc_streams, "float16", dynamic_rows=True
                ),
                dict(
                    Key=buf(wf.ple_normed_key),
                    Query=buf(wf.ple_normed_query),
                    Value=buf(wf.ple_value),
                    Gated=buf(wf.ple_gated),
                ),
                rows=DECODE_CAP,
                symbolic=True,
            )
            em.emit(
                pnxt(),
                f"hc-norm-{DECODE_CAP}-{g.hidden}-dyn1",
                lambda: hc.hc_norm.__wrapped__(
                    DECODE_CAP, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=True
                ),
                dict(
                    Residual=buf(wf.ple_gated),
                    Weight=buf(f"{w_prefix}ple_norm_conv.weight_value"),
                    Normed=buf(wf.ple_normed),
                ),
                rows=DECODE_CAP,
                symbolic=True,
            )
            assert pslot == 7

        # pre
        preslot = 0

        def prenxt(layer=layer) -> str:
            nonlocal preslot
            n = f"flash_decode/layer{layer}/pre/k{preslot}"
            preslot += 1
            return n

        if layer == g.ple_layer:
            em.emit(
                prenxt(),
                f"res-add-{DECODE_CAP}-{g.hc_width}-dyn1",
                lambda: fn.residual_add.__wrapped__(DECODE_CAP, g.hc_width, dynamic_rows=True),
                dict(X=buf(wf.residual), Update=buf(wf.ple_out), Output=buf(wf.residual)),
                rows=DECODE_CAP,
                symbolic=True,
            )
        emit_decode_mixer(prenxt, f"{w_prefix}hc_attn_", wf.inject_attn, DECODE_CAP, wf.residual)
        _emit_quant(
            em,
            prenxt(),
            wf.mixed,
            wf.quant_q[g.hidden],
            wf.quant_s[g.hidden],
            g.hidden,
            DECODE_CAP,
            True,
        )
        if not g.is_attention(layer):
            q4_signs = f"Q4_blk.{layer}.attn_gate_signs"
            _emit_q4(
                em,
                prenxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_qkv",
                q4_signs,
                wf.qkv,
                g.conv_channels,
                g.hidden,
                DECODE_CAP,
                True,
                emit_rotation=True,
            )
            _emit_q4(
                em,
                prenxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_gate",
                q4_signs,
                wf.z,
                g.gdn_v,
                g.hidden,
                DECODE_CAP,
                True,
                emit_rotation=False,
            )
            _emit_w8(
                em,
                prenxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ssm_alpha.weight",
                wf.alpha,
                g.v_heads,
                g.hidden,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                prenxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}ssm_beta.weight",
                wf.beta_raw,
                g.v_heads,
                g.hidden,
                DECODE_CAP,
                True,
            )
            em.emit(
                prenxt(),
                f"gdn-gates-vh{g.v_heads}",
                lambda: _compile_gates(parameter_mode="a_log", heads=g.v_heads),
                dict(
                    A=buf(wf.alpha),
                    B=buf(wf.beta_raw),
                    Parameter=buf(f"{w_prefix}ssm_a_log_value"),
                    DtBias=buf(f"{w_prefix}ssm_dt.bias_value"),
                    G=buf(wf.g_gate),
                    Beta=buf(wf.beta),
                ),
                rows=DECODE_CAP,
                symbolic=True,
                raw_prim=False,
            )
            assert preslot == (13 if layer == g.ple_layer else 12)
        else:
            _emit_q4(
                em,
                prenxt(),
                wf.mixed,
                wf.q4_q,
                wf.q4_s,
                f"Q4_blk.{layer}.attn_q",
                f"Q4_blk.{layer}.attn_q_signs",
                wf.qgate,
                2 * g.qsa_width,
                g.hidden,
                DECODE_CAP,
                True,
                emit_rotation=True,
            )
            _emit_w8(
                em,
                prenxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}attn_k.weight",
                wf.qsa_k,
                g.kv_width,
                g.hidden,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                prenxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}attn_v.weight",
                wf.qsa_v,
                g.kv_width,
                g.hidden,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                prenxt(),
                wf.quant_q[g.hidden],
                wf.quant_s[g.hidden],
                f"{w_prefix}index_qk.weight",
                wf.index_qk,
                640,
                g.hidden,
                DECODE_CAP,
                True,
            )
            assert preslot == 11

        # post
        postslot = 0

        def postnxt(layer=layer) -> str:
            nonlocal postslot
            n = f"flash_decode/layer{layer}/post/k{postslot}"
            postslot += 1
            return n

        if not g.is_attention(layer):
            em.emit(
                postnxt(),
                f"gdn-sig-{DECODE_CAP}-vh{g.v_heads}-dyn1",
                lambda: fn.gdn_sigmoid_norm.__wrapped__(
                    DECODE_CAP, heads=g.v_heads, dynamic_rows=True
                ),
                dict(
                    X=buf(wf.recurrent),
                    Z=buf(wf.z),
                    Weight=buf(f"{w_prefix}ssm_norm.weight_value"),
                    Y=buf(wf.gated),
                ),
                rows=DECODE_CAP,
                symbolic=True,
            )
            _emit_quant(
                em,
                postnxt(),
                wf.gated,
                wf.quant_q[g.gdn_v],
                wf.quant_s[g.gdn_v],
                g.gdn_v,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                postnxt(),
                wf.quant_q[g.gdn_v],
                wf.quant_s[g.gdn_v],
                f"{w_prefix}ssm_out.weight",
                wf.block,
                g.hidden,
                g.gdn_v,
                DECODE_CAP,
                True,
            )
        else:
            _emit_quant(
                em,
                postnxt(),
                wf.qsa_out,
                wf.quant_q[g.qsa_width],
                wf.quant_s[g.qsa_width],
                g.qsa_width,
                DECODE_CAP,
                True,
            )
            _emit_w8(
                em,
                postnxt(),
                wf.quant_q[g.qsa_width],
                wf.quant_s[g.qsa_width],
                f"{w_prefix}attn_output.weight",
                wf.block,
                g.hidden,
                g.qsa_width,
                DECODE_CAP,
                True,
            )
        em.emit(
            postnxt(),
            f"hc-comb-{DECODE_CAP}-{g.hidden}-dyn1",
            lambda: hc.hc_combine.__wrapped__(
                DECODE_CAP, g.hidden, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(
                Block=buf(wf.block),
                Residual=buf(wf.residual),
                Inject=buf(wf.inject_attn),
                Output=buf(wf.residual),
            ),
            rows=DECODE_CAP,
            symbolic=True,
        )
        emit_decode_mixer(postnxt, f"{w_prefix}hc_ffn_", wf.inject_ffn, DECODE_CAP, wf.residual)
        _emit_expert_block(
            em,
            postnxt,
            w_prefix,
            wf,
            g,
            DECODE_CAP,
            True,
            large_hist=False,
            fused_shared_swiglu=False,
        )
        em.emit(
            postnxt(),
            f"hc-comb-{DECODE_CAP}-{g.hidden}-dyn1",
            lambda: hc.hc_combine.__wrapped__(
                DECODE_CAP, g.hidden, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(
                Block=buf(wf.block),
                Residual=buf(wf.residual),
                Inject=buf(wf.inject_ffn),
                Output=buf(wf.residual),
            ),
            rows=DECODE_CAP,
            symbolic=True,
        )
        assert postslot == (28 if g.is_attention(layer) else 29)

    # flash_decode/head (9 kernels, capacity 128)
    hslot = 0

    def hnxt() -> str:
        nonlocal hslot
        n = f"flash_decode/head/k{hslot}"
        hslot += 1
        return n

    emit_decode_mixer(hnxt, "W_output_hc_", None, HEAD_CAP, wf.residual)
    _emit_quant(em, hnxt(), wf.mixed, wf.head_q, wf.head_s, g.hidden, HEAD_CAP, True)
    _emit_q4(
        em,
        hnxt(),
        wf.mixed,
        wf.head_q4_q,
        wf.head_q4_s,
        "Q4_output",
        "Q4_output_signs",
        wf.logits,
        g.vocab,
        g.hidden,
        HEAD_CAP,
        True,
        emit_rotation=True,
        out_dtype="float32",
    )
    em.emit(
        hnxt(),
        f"greedy-part-{HEAD_CAP}-{g.vocab}-dyn1",
        lambda: greedy.greedy_partials.__wrapped__(g.vocab, HEAD_CAP, dynamic_rows=True),
        dict(
            Logits=buf(wf.logits),
            Values=buf(wf.top_values),
            Indices=buf(wf.top_indices),
            Invalid=buf(wf.top_invalid),
        ),
        rows=HEAD_CAP,
        symbolic=True,
    )
    em.emit(
        hnxt(),
        f"greedy-merge-{HEAD_CAP}-{g.vocab}-dyn1",
        lambda: greedy.greedy_merge.__wrapped__(g.vocab, HEAD_CAP, dynamic_rows=True),
        dict(
            Values=buf(wf.top_values),
            Indices=buf(wf.top_indices),
            Invalid=buf(wf.top_invalid),
            Output=buf(wf.selected),
        ),
        rows=HEAD_CAP,
        symbolic=True,
    )
    assert hslot == 9

    # Private packed scratch for request-parallel M1 mixers (starts with M1_HistoryOut at offset 0!)
    blocks = (g.context + 3) // 4
    segments = (blocks + 1023) // 1024
    scratch_specs = [
        ("M1_HistoryOut", 2 * g.history_taps * g.conv_channels),
        ("GdnQ", 2 * g.k_heads * g.k_dim),
        ("GdnK", 2 * g.k_heads * g.k_dim),
        ("GdnV", 2 * g.v_heads * g.v_dim),
        ("GdnPrefixDummy", 4 * g.v_heads * g.k_dim * g.v_dim),
        ("QsaQuery", 2 * g.q_heads * g.head_dim),
        ("QsaGate", 2 * g.q_heads * g.head_dim),
        ("StagedK", 2 * g.kv_heads * g.head_dim),
        ("StagedV", 2 * g.kv_heads * g.head_dim),
        ("IndexQ", 2 * 4 * 128),
        ("IndexScores", 4 * blocks),
        ("IndexPrefix", 4),
        ("IndexRemaining", 4),
        ("IndexGreater", 4),
        ("IndexHist", 4 * segments * 256),
        ("IndexCounts", 4 * 2 * segments),
        ("IndexOffsets", 4 * 2 * segments),
        ("SelectedIdx", 4 * 2051),
        ("SparseMax", 4 * g.q_heads * QSA_SPLITS),
        ("SparseDen", 4 * g.q_heads * QSA_SPLITS),
        ("SparseOut", 4 * g.q_heads * QSA_SPLITS * g.head_dim),
    ]
    scratch_offsets: dict[str, int] = {}
    cursor = 0
    for sname, nbytes in scratch_specs:
        cursor = (cursor + 255) // 256 * 256
        scratch_offsets[sname] = cursor
        cursor += nbytes
    scratch_total = (cursor + 255) // 256 * 256
    reg.add("FlashPrivateScratch", "u8", [scratch_total], "sequence")

    state_columns = sorted(
        [
            "FlashPrivateScratch",
            "Length",
            "Position",
            "PositionOut",
            "State_conv",
            "State_gdn",
            "State_index",
            "State_key",
            "State_key_scale",
            "State_pending",
            "State_value",
            "State_value_scale",
        ]
    )
    col_map = {name: i for i, name in enumerate(state_columns)}
    private_stride = g.layers * len(state_columns)
    reg.add("FlashBatchPointers", "u64", [HEAD_CAP * (private_stride + 10)], "workspace")

    # flash_decode/packet/{inputs,end,outputs}
    em.emit(
        "flash_decode/packet/inputs",
        f"pkt-in-s{private_stride}-h{g.hidden}",
        lambda: decode_packet.inputs.__wrapped__(
            private_stride, g.context, 0, False, hidden=g.hidden
        ),
        dict(Pointers=buf("FlashBatchPointers"), Embedding=buf(wf.embedding), Ple=buf(wf.ple)),
        rows=HEAD_CAP,
        symbolic=True,
        raw_prim=True,
    )
    em.emit(
        "flash_decode/packet/end",
        f"pkt-end-s{private_stride}-hw{g.hc_width}",
        lambda: decode_packet.end.__wrapped__(private_stride, CHUNK, True, hc_width=g.hc_width),
        dict(Pointers=buf("FlashBatchPointers"), Hidden=buf(wf.residual)),
        rows=HEAD_CAP,
        symbolic=True,
        raw_prim=True,
    )
    em.emit(
        "flash_decode/packet/outputs",
        f"pkt-out-s{private_stride}-v{g.vocab}",
        lambda: decode_packet.outputs.__wrapped__(private_stride, g.vocab),
        dict(Pointers=buf("FlashBatchPointers"), Logits=buf(wf.logits), Selected=buf(wf.selected)),
        rows=HEAD_CAP,
        symbolic=True,
        raw_prim=True,
    )

    # Helper to emit an independent_rows wrapped M1 kernel
    def emit_indep(
        name: str,
        key: str,
        fn_factory,
        roles: dict[str, tuple[str, str]],
        offsets: dict[str, int],
        extra_bindings: dict[str, dict],
        *,
        ptr_offset: int,
        cols: dict[str, int],
        stride: int,
        pass_configs: dict | None = None,
    ) -> None:
        def build():
            wrapped, _ = independent_rows(
                fn_factory(),
                HEAD_CAP,
                roles,
                cols,
                row_stride=stride,
                dynamic=True,
                offsets=offsets,
            )
            return wrapped

        all_bindings = dict(extra_bindings)
        all_bindings["Pointers"] = buf("FlashBatchPointers", ptr_offset)
        em.emit(
            name,
            key,
            build,
            all_bindings,
            rows=HEAD_CAP,
            symbolic=True,
            raw_prim=True,
            pass_configs=pass_configs,
        )

    # flash_decode_ple (uses IO block at element offset 128 * private_stride, column 9 = State_ple)
    ple_ptr_offset = HEAD_CAP * private_stride * 8
    ple_cols = {"State_ple": 9}
    emit_indep(
        "flash_decode_ple/k0",
        f"indep-ple-conv-{g.hc_width}",
        lambda: ple.ple_conv.__wrapped__(1, g.hc_width),
        dict(
            Normed=("row", "PleNormed"),
            Gated=("row", "PleGated"),
            State=("private", "State_ple"),
            Weight=("weight", "PleConvHalf"),
            Output=("row", "PleOut"),
        ),
        {},
        dict(
            Normed=buf(wf.ple_normed),
            Gated=buf(wf.ple_gated),
            Weight=buf("PleConvHalf"),
            Output=buf(wf.ple_out),
        ),
        ptr_offset=ple_ptr_offset,
        cols=ple_cols,
        stride=10,
    )
    emit_indep(
        "flash_decode_ple/k1",
        f"indep-ple-hist-{g.hc_width}",
        lambda: ple.ple_history.__wrapped__(1, g.hc_width),
        dict(
            Normed=("row", "PleNormed"),
            State=("private", "State_ple"),
            NextState=("private", "State_ple"),
        ),
        {},
        dict(Normed=buf(wf.ple_normed)),
        ptr_offset=ple_ptr_offset,
        cols=ple_cols,
        stride=10,
    )

    # flash_decode_state/layer{layer}
    for layer in range(g.layers):
        layer_ptr_offset = layer * len(state_columns) * 8
        w_prefix = f"W_blk.{layer}."
        if not g.is_attention(layer):
            emit_indep(
                f"flash_decode_state/layer{layer}/k0",
                f"indep-gdn-conv-kh{g.k_heads}-vh{g.v_heads}-s{private_stride}",
                lambda: gdn_conv_prep.__wrapped__(
                    B=1,
                    tokens=1,
                    normalize_round_fp16=False,
                    conv_product_round_fp16=False,
                    weight_dtype="float32",
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    X=("row", "Qkv"),
                    W=("weight", "conv_w"),
                    HI=("private", "State_conv"),
                    lengths=("private", "Length"),
                    positions=("private", "Position"),
                    Q=("private", "FlashPrivateScratch"),
                    K=("private", "FlashPrivateScratch"),
                    V=("private", "FlashPrivateScratch"),
                    HO=("private", "FlashPrivateScratch"),
                    positions_out=("private", "PositionOut"),
                ),
                dict(
                    Q=scratch_offsets["GdnQ"],
                    K=scratch_offsets["GdnK"],
                    V=scratch_offsets["GdnV"],
                    HO=scratch_offsets["M1_HistoryOut"],
                ),
                dict(X=buf(wf.qkv), W=buf(f"{w_prefix}ssm_conv1d.weight_value")),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            em.emit(
                f"flash_decode_state/layer{layer}/k1",
                f"indep-hist-commit-ch{g.conv_channels}-s{private_stride}",
                lambda: history_commit(
                    len(state_columns),
                    col_map["FlashPrivateScratch"],
                    col_map["State_conv"],
                    row_stride=private_stride,
                    channels=g.conv_channels,
                ),
                dict(Pointers=buf("FlashBatchPointers", layer_ptr_offset)),
                rows=HEAD_CAP,
                symbolic=True,
                raw_prim=False,
            )
            emit_indep(
                f"flash_decode_state/layer{layer}/k2",
                f"indep-gdn-seq-kh{g.k_heads}-vh{g.v_heads}-s{private_stride}",
                lambda: _gdn_sequence(1, in_place=True, key_heads=g.k_heads, value_heads=g.v_heads),
                dict(
                    Q=("private", "FlashPrivateScratch"),
                    K=("private", "FlashPrivateScratch"),
                    V=("private", "FlashPrivateScratch"),
                    G=("row", "GGate"),
                    Beta=("row", "Beta"),
                    State=("private", "State_gdn"),
                    Prefix=("private", "FlashPrivateScratch"),
                    Out=("row", "Recurrent"),
                ),
                dict(
                    Q=scratch_offsets["GdnQ"],
                    K=scratch_offsets["GdnK"],
                    V=scratch_offsets["GdnV"],
                    Prefix=scratch_offsets["GdnPrefixDummy"],
                ),
                dict(G=buf(wf.g_gate), Beta=buf(wf.beta), Out=buf(wf.recurrent)),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
        else:
            # 19 QSA independent kernels
            qslot = 0

            def qnxt(layer=layer) -> str:
                nonlocal qslot
                n = f"flash_decode_state/layer{layer}/k{qslot}"
                qslot += 1
                return n

            emit_indep(
                qnxt(),
                f"indep-qsa-prep-h{g.q_heads}-c{g.context}-s{private_stride}",
                lambda: fn.qsa_prepare.__wrapped__(
                    1,
                    g.context,
                    heads=g.q_heads,
                    kv_heads=g.kv_heads,
                    is_neox_style=True,
                    staged=True,
                ),
                dict(
                    QGate=("row", "QGate"),
                    Key=("row", "QsaK"),
                    Value=("row", "QsaV"),
                    QWeight=("weight", "qw"),
                    KWeight=("weight", "kw"),
                    Position=("private", "Position"),
                    Query=("private", "FlashPrivateScratch"),
                    KCache=("private", "FlashPrivateScratch"),
                    VCache=("private", "FlashPrivateScratch"),
                    Gate=("private", "FlashPrivateScratch"),
                ),
                dict(
                    Query=scratch_offsets["QsaQuery"],
                    KCache=scratch_offsets["StagedK"],
                    VCache=scratch_offsets["StagedV"],
                    Gate=scratch_offsets["QsaGate"],
                ),
                dict(
                    QGate=buf(wf.qgate),
                    Key=buf(wf.qsa_k),
                    Value=buf(wf.qsa_v),
                    QWeight=buf(f"{w_prefix}attn_q_norm.weight_value"),
                    KWeight=buf(f"{w_prefix}attn_k_norm.weight_value"),
                ),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-store-c{g.context}-s{private_stride}",
                lambda: qsa.kv_store.__wrapped__(1, g.context),
                dict(
                    Key=("private", "FlashPrivateScratch"),
                    Value=("private", "FlashPrivateScratch"),
                    Position=("private", "Position"),
                    K=("private", "State_key"),
                    V=("private", "State_value"),
                    KS=("private", "State_key_scale"),
                    VS=("private", "State_value_scale"),
                ),
                dict(Key=scratch_offsets["StagedK"], Value=scratch_offsets["StagedV"]),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-q-s{private_stride}",
                lambda: qsa.index_query.__wrapped__(1, 0),
                dict(
                    QK=("row", "IndexQK"),
                    Weight=("weight", "iqw"),
                    Position=("private", "Position"),
                    Query=("private", "FlashPrivateScratch"),
                ),
                dict(Query=scratch_offsets["IndexQ"]),
                dict(QK=buf(wf.index_qk), Weight=buf(f"{w_prefix}index_q_norm.weight_value")),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-comp-c{g.context}-s{private_stride}",
                lambda: qsa.index_compress.__wrapped__(1, g.context, mrope=False),
                dict(
                    QK=("row", "IndexQK"),
                    Pending=("private", "State_pending"),
                    Weight=("weight", "ikw"),
                    Position=("private", "Position"),
                    Cache=("private", "State_index"),
                ),
                {},
                dict(QK=buf(wf.index_qk), Weight=buf(f"{w_prefix}index_k_norm.weight_value")),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-pend-s{private_stride}",
                lambda: qsa.index_pending.__wrapped__(1),
                dict(
                    QK=("row", "IndexQK"),
                    Position=("private", "Position"),
                    Pending=("private", "State_pending"),
                ),
                {},
                dict(QK=buf(wf.index_qk)),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-scores-c{g.context}-s{private_stride}",
                lambda: qsa.index_scores.__wrapped__(1, g.context),
                dict(
                    Query=("private", "FlashPrivateScratch"),
                    Cache=("private", "State_index"),
                    Position=("private", "Position"),
                    Scores=("private", "FlashPrivateScratch"),
                ),
                dict(Query=scratch_offsets["IndexQ"], Scores=scratch_offsets["IndexScores"]),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            for shift in (24, 16, 8, 0):
                emit_indep(
                    qnxt(),
                    f"indep-idx-hist-c{g.context}-sh{shift}-s{private_stride}",
                    lambda shift=shift: qsa.radix_histogram.__wrapped__(1, g.context, shift),
                    dict(
                        Scores=("private", "FlashPrivateScratch"),
                        Prefix=("private", "FlashPrivateScratch"),
                        Position=("private", "Position"),
                        Hist=("private", "FlashPrivateScratch"),
                    ),
                    dict(
                        Scores=scratch_offsets["IndexScores"],
                        Prefix=scratch_offsets["IndexPrefix"],
                        Hist=scratch_offsets["IndexHist"],
                    ),
                    {},
                    ptr_offset=layer_ptr_offset,
                    cols=col_map,
                    stride=private_stride,
                )
                emit_indep(
                    qnxt(),
                    f"indep-idx-choose-c{g.context}-sh{shift}-s{private_stride}",
                    lambda shift=shift: qsa.radix_choose.__wrapped__(1, g.context, shift),
                    dict(
                        Hist=("private", "FlashPrivateScratch"),
                        Prefix=("private", "FlashPrivateScratch"),
                        Remaining=("private", "FlashPrivateScratch"),
                        Position=("private", "Position"),
                    ),
                    dict(
                        Hist=scratch_offsets["IndexHist"],
                        Prefix=scratch_offsets["IndexPrefix"],
                        Remaining=scratch_offsets["IndexRemaining"],
                    ),
                    {},
                    ptr_offset=layer_ptr_offset,
                    cols=col_map,
                    stride=private_stride,
                )
            emit_indep(
                qnxt(),
                f"indep-idx-cnt-c{g.context}-s{private_stride}",
                lambda: qsa.selection_counts.__wrapped__(1, g.context),
                dict(
                    Scores=("private", "FlashPrivateScratch"),
                    Prefix=("private", "FlashPrivateScratch"),
                    Position=("private", "Position"),
                    Counts=("private", "FlashPrivateScratch"),
                ),
                dict(
                    Scores=scratch_offsets["IndexScores"],
                    Prefix=scratch_offsets["IndexPrefix"],
                    Counts=scratch_offsets["IndexCounts"],
                ),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-off-c{g.context}-s{private_stride}",
                lambda: qsa.selection_offsets.__wrapped__(1, g.context),
                dict(
                    Counts=("private", "FlashPrivateScratch"),
                    Offsets=("private", "FlashPrivateScratch"),
                    Greater=("private", "FlashPrivateScratch"),
                    Position=("private", "Position"),
                    Selected=("private", "FlashPrivateScratch"),
                ),
                dict(
                    Counts=scratch_offsets["IndexCounts"],
                    Offsets=scratch_offsets["IndexOffsets"],
                    Greater=scratch_offsets["IndexGreater"],
                    Selected=scratch_offsets["SelectedIdx"],
                ),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-scat-c{g.context}-s{private_stride}",
                lambda: qsa.selection_scatter.__wrapped__(1, g.context),
                dict(
                    Scores=("private", "FlashPrivateScratch"),
                    Prefix=("private", "FlashPrivateScratch"),
                    Offsets=("private", "FlashPrivateScratch"),
                    Greater=("private", "FlashPrivateScratch"),
                    Position=("private", "Position"),
                    Selected=("private", "FlashPrivateScratch"),
                ),
                dict(
                    Scores=scratch_offsets["IndexScores"],
                    Prefix=scratch_offsets["IndexPrefix"],
                    Offsets=scratch_offsets["IndexOffsets"],
                    Greater=scratch_offsets["IndexGreater"],
                    Selected=scratch_offsets["SelectedIdx"],
                ),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-attn-h{g.q_heads}-c{g.context}-s{private_stride}",
                lambda: qsat.sparse_attention.__wrapped__(
                    1,
                    g.context,
                    splits=QSA_SPLITS,
                    packed=True,
                    single_buffer=False,
                    heads=g.q_heads,
                ),
                dict(
                    Query=("private", "FlashPrivateScratch"),
                    K=("private", "State_key"),
                    V=("private", "State_value"),
                    KS=("private", "State_key_scale"),
                    VS=("private", "State_value_scale"),
                    Selected=("private", "FlashPrivateScratch"),
                    Position=("private", "Position"),
                    Max=("private", "FlashPrivateScratch"),
                    Den=("private", "FlashPrivateScratch"),
                    Out=("private", "FlashPrivateScratch"),
                ),
                dict(
                    Query=scratch_offsets["QsaQuery"],
                    Selected=scratch_offsets["SelectedIdx"],
                    Max=scratch_offsets["SparseMax"],
                    Den=scratch_offsets["SparseDen"],
                    Out=scratch_offsets["SparseOut"],
                ),
                {},
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-merge-h{g.q_heads}-s{private_stride}",
                lambda: qsa.sparse_merge.__wrapped__(1, QSA_SPLITS, heads=g.q_heads),
                dict(
                    Max=("private", "FlashPrivateScratch"),
                    Den=("private", "FlashPrivateScratch"),
                    Out=("private", "FlashPrivateScratch"),
                    Gate=("private", "FlashPrivateScratch"),
                    Output=("row", "QsaOut"),
                ),
                dict(
                    Max=scratch_offsets["SparseMax"],
                    Den=scratch_offsets["SparseDen"],
                    Out=scratch_offsets["SparseOut"],
                    Gate=scratch_offsets["QsaGate"],
                ),
                dict(Output=buf(wf.qsa_out)),
                ptr_offset=layer_ptr_offset,
                cols=col_map,
                stride=private_stride,
            )
            assert qslot == 19

    batch_layout = dict(
        layers=[
            "full_attention" if g.is_attention(i) else "linear_attention" for i in range(g.layers)
        ],
        row_strides=row_strides,
        state_columns=state_columns,
        segment_tokens=SEG_CAP,
        profiles={str(SEG_CAP): "flash_recurrent"},
        hidden=g.hidden,
    )
    return wf, batch_layout


def emit_causal_and_draft(
    em: KernelEmitter,
    reg: BufferRegistry,
    g: Geometry,
    decode_wf: WorkspaceFrame,
) -> None:
    """Emit causal_rows/{target,verify,restore,draft,warm}/* and draft_rows/*."""
    from kernels.cuda.model import (
        causal_rows as cr,
        control,
        flash_control as fc,
        flash_mtp as fm,
        flash_next as fn,
        greedy,
        hyperconnection as hc,
        ple,
        speculation,
        speculative_factors,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence, gdn_commit
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep

    # Target causal_rows (max 512 rows, uses FlashDecode_* row-major interface buffers!)
    target_wf = WorkspaceFrame(
        reg,
        g,
        "CausalTarget",
        SEG_CAP,
        expert_bm=EXPERT_BM_DECODE,
        score_buf=f"TargetIndexScoresM{CHUNK}",
        residual_name="FlashDecode_Residual",
        embedding_name="FlashDecode_M1_Embedding",
        ple_name="FlashDecode_M1_Ple",
    )
    # Redirect row-major boundary buffers to FlashDecode_* (sliced per segment by mixed.rs)
    target_wf.ple_normed = decode_wf.ple_normed
    target_wf.ple_gated = decode_wf.ple_gated
    target_wf.ple_out = decode_wf.ple_out
    target_wf.qkv = decode_wf.qkv
    target_wf.g_gate = decode_wf.g_gate
    target_wf.beta = decode_wf.beta
    target_wf.recurrent = decode_wf.recurrent
    target_wf.qgate = decode_wf.qgate
    target_wf.qsa_k = decode_wf.qsa_k
    target_wf.qsa_v = decode_wf.qsa_v
    target_wf.index_qk = decode_wf.index_qk
    target_wf.qsa_out = decode_wf.qsa_out

    # Verify causal_rows (max 8 rows, uses FlashDecode_* row-major interface buffers!)
    verify_wf = WorkspaceFrame(
        reg,
        g,
        "CausalVerify",
        VERIFY_CAP,
        expert_bm=EXPERT_BM_DECODE,
        score_buf=f"VerifyIndexScoresM{VERIFY_CAP}",
        residual_name="FlashDecode_Residual",
        embedding_name="FlashDecode_M1_Embedding",
        ple_name="FlashDecode_M1_Ple",
    )
    verify_wf.ple_normed = decode_wf.ple_normed
    verify_wf.ple_gated = decode_wf.ple_gated
    verify_wf.ple_out = decode_wf.ple_out
    verify_wf.qkv = decode_wf.qkv
    verify_wf.g_gate = decode_wf.g_gate
    verify_wf.beta = decode_wf.beta
    verify_wf.recurrent = decode_wf.recurrent
    verify_wf.qgate = decode_wf.qgate
    verify_wf.qsa_k = decode_wf.qsa_k
    verify_wf.qsa_v = decode_wf.qsa_v
    verify_wf.index_qk = decode_wf.index_qk
    verify_wf.qsa_out = decode_wf.qsa_out

    # Prefix buffers for verification commit/restore (per-sequence)
    verify_ple_prefix = reg.add(
        "VerifyM8_Prefix_ple", "f16", [VERIFY_CAP, 9, g.hc_width], "sequence"
    )
    verify_conv_prefix: dict[int, str] = {}
    verify_gdn_update: dict[int, str] = {}
    verify_gdn_k: dict[int, str] = {}
    verify_gdn_g: dict[int, str] = {}
    verify_pending_prefix: dict[int, str] = {}
    for layer in range(g.layers):
        if g.is_attention(layer):
            verify_pending_prefix[layer] = reg.add(
                f"VerifyM8_Prefix_{layer}_pending", "f16", [VERIFY_CAP, 4, 128], "sequence"
            )
        else:
            verify_conv_prefix[layer] = reg.add(
                f"VerifyM8_Prefix_{layer}_conv",
                "f16",
                [VERIFY_CAP, g.history_taps, g.conv_channels],
                "sequence",
            )
            verify_gdn_update[layer] = reg.add(
                f"VerifyM8_Saved_{layer}_gdn_Update",
                "f32",
                [VERIFY_CAP, g.v_heads, g.v_dim],
                "sequence",
            )
            verify_gdn_k[layer] = reg.add(
                f"VerifyM8_Saved_{layer}_gdn_K", "f16", [g.k_heads, VERIFY_CAP, g.k_dim], "sequence"
            )
            verify_gdn_g[layer] = reg.add(
                f"VerifyM8_Saved_{layer}_gdn_G", "f32", [VERIFY_CAP, g.v_heads], "sequence"
            )

    # causal_rows/target/layer1/ple (2 kernels)
    em.emit(
        "causal_rows/target/layer1/ple/k0",
        f"ple-conv-{SEG_CAP}-{g.hc_width}-dyn1",
        lambda: ple.ple_conv.__wrapped__(SEG_CAP, g.hc_width, dynamic_rows=True),
        dict(
            Normed=buf(target_wf.ple_normed),
            Gated=buf(target_wf.ple_gated),
            State=buf("State_ple"),
            Weight=buf("PleConvHalf"),
            Output=buf(target_wf.ple_out),
        ),
        rows=SEG_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/target/layer1/ple/k1",
        f"ple-hist-{SEG_CAP}-{g.hc_width}-dyn1",
        lambda: ple.ple_history.__wrapped__(SEG_CAP, g.hc_width, dynamic_rows=True),
        dict(Normed=buf(target_wf.ple_normed), State=buf("State_ple"), NextState=buf("State_ple")),
        rows=SEG_CAP,
        symbolic=True,
    )

    # causal_rows/verify/layer1/ple (3 kernels)
    em.emit(
        "causal_rows/verify/layer1/ple/k0",
        f"ple-conv-{VERIFY_CAP}-{g.hc_width}-dyn1",
        lambda: ple.ple_conv.__wrapped__(VERIFY_CAP, g.hc_width, dynamic_rows=True),
        dict(
            Normed=buf(verify_wf.ple_normed),
            Gated=buf(verify_wf.ple_gated),
            State=buf("State_ple"),
            Weight=buf("PleConvHalf"),
            Output=buf(verify_wf.ple_out),
        ),
        rows=VERIFY_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/verify/layer1/ple/k1",
        f"hist-prefix-{VERIFY_CAP}-{g.hc_width}-h9-dyn1",
        lambda: fm.history_prefix.__wrapped__(VERIFY_CAP, g.hc_width, 9, dynamic_rows=True),
        dict(X=buf(verify_wf.ple_normed), State=buf("State_ple"), Prefix=buf(verify_ple_prefix)),
        rows=VERIFY_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/verify/layer1/ple/k2",
        f"ple-hist-{VERIFY_CAP}-{g.hc_width}-dyn1",
        lambda: ple.ple_history.__wrapped__(VERIFY_CAP, g.hc_width, dynamic_rows=True),
        dict(Normed=buf(verify_wf.ple_normed), State=buf("State_ple"), NextState=buf("State_ple")),
        rows=VERIFY_CAP,
        symbolic=True,
    )

    # Per-layer causal_rows/{target,verify,restore}
    for layer in range(g.layers):
        w_prefix = f"W_blk.{layer}."
        if not g.is_attention(layer):
            # target: 2 kernels
            em.emit(
                f"causal_rows/target/layer{layer}/private/k0",
                f"gdn-conv-{SEG_CAP}-kh{g.k_heads}-vh{g.v_heads}-dyn1",
                lambda: gdn_conv_prep.__wrapped__(
                    B=1,
                    tokens=SEG_CAP,
                    normalize_round_fp16=False,
                    conv_product_round_fp16=False,
                    weight_dtype="float32",
                    dynamic_tokens=True,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    X=buf(target_wf.qkv),
                    W=buf(f"{w_prefix}ssm_conv1d.weight_value"),
                    HI=buf(f"State_{layer}_conv"),
                    lengths=buf("Length"),
                    positions=buf("Position"),
                    Q=buf(target_wf.gdn_q),
                    K=buf(target_wf.gdn_k),
                    V=buf(target_wf.gdn_v),
                    HO=buf("M4096_HistoryOut"),
                    positions_out=buf("PositionOut"),
                ),
                rows=SEG_CAP,
                symbolic=True,
            )
            em.emit(
                f"causal_rows/target/layer{layer}/private/k1",
                f"causal-gdn-0-{SEG_CAP}-kh{g.k_heads}-vh{g.v_heads}",
                lambda: _gdn_sequence(
                    SEG_CAP,
                    compact=False,
                    in_place=True,
                    threads=32,
                    value_tile=16,
                    prefetch_qk=True,
                    token_unroll=4,
                    dynamic_rows=True,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    Q=buf(target_wf.gdn_q),
                    K=buf(target_wf.gdn_k),
                    V=buf(target_wf.gdn_v),
                    G=buf(target_wf.g_gate),
                    Beta=buf(target_wf.beta),
                    State=buf(f"State_{layer}_gdn"),
                    Prefix=buf(target_wf.gdn_prefix_dummy),
                    Out=buf(target_wf.recurrent),
                ),
                rows=SEG_CAP,
                symbolic=True,
            )

            # verify: 4 kernels
            em.emit(
                f"causal_rows/verify/layer{layer}/private/k0",
                f"gdn-conv-{VERIFY_CAP}-kh{g.k_heads}-vh{g.v_heads}-dyn1",
                lambda: gdn_conv_prep.__wrapped__(
                    B=1,
                    tokens=VERIFY_CAP,
                    normalize_round_fp16=False,
                    conv_product_round_fp16=False,
                    weight_dtype="float32",
                    dynamic_tokens=True,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    X=buf(verify_wf.qkv),
                    W=buf(f"{w_prefix}ssm_conv1d.weight_value"),
                    HI=buf(f"State_{layer}_conv"),
                    lengths=buf("Length"),
                    positions=buf("Position"),
                    Q=buf(verify_wf.gdn_q),
                    K=buf(verify_wf.gdn_k),
                    V=buf(verify_wf.gdn_v),
                    HO=buf("M8_HistoryOut"),
                    positions_out=buf("PositionOut"),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )
            em.emit(
                f"causal_rows/verify/layer{layer}/private/k1",
                f"hist-prefix-{VERIFY_CAP}-{g.conv_channels}-h{g.history_taps}-dyn1",
                lambda: fm.history_prefix.__wrapped__(
                    VERIFY_CAP, g.conv_channels, g.history_taps, dynamic_rows=True
                ),
                dict(
                    X=buf(verify_wf.qkv),
                    State=buf(f"State_{layer}_conv"),
                    Prefix=buf(verify_conv_prefix[layer]),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )
            em.emit(
                f"causal_rows/verify/layer{layer}/private/k2",
                f"causal-gdn-1-{VERIFY_CAP}-kh{g.k_heads}-vh{g.v_heads}",
                lambda: _gdn_sequence(
                    VERIFY_CAP,
                    compact=True,
                    in_place=False,
                    threads=128,
                    value_tile=32,
                    prefetch_qk=False,
                    token_unroll=1,
                    dynamic_rows=True,
                    key_heads=g.k_heads,
                    value_heads=g.v_heads,
                ),
                dict(
                    Q=buf(verify_wf.gdn_q),
                    K=buf(verify_wf.gdn_k),
                    V=buf(verify_wf.gdn_v),
                    G=buf(verify_wf.g_gate),
                    Beta=buf(verify_wf.beta),
                    State=buf(f"State_{layer}_gdn"),
                    Prefix=buf(verify_gdn_update[layer]),
                    Out=buf(verify_wf.recurrent),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )
            em.emit(
                f"causal_rows/verify/layer{layer}/private/k3",
                f"save-gdn-{VERIFY_CAP}-kh{g.k_heads}-vh{g.v_heads}-dyn1",
                lambda: speculative_factors.save_gdn_factors.__wrapped__(
                    VERIFY_CAP, dynamic_rows=True, key_heads=g.k_heads, value_heads=g.v_heads
                ),
                dict(
                    K=buf(verify_wf.gdn_k),
                    G=buf(verify_wf.g_gate),
                    SavedK=buf(verify_gdn_k[layer]),
                    SavedG=buf(verify_gdn_g[layer]),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )

            # restore: 3 kernels for layer 1 (PLE + conv + gdn), 2 for other GDN layers
            rslot = 0
            if layer == g.ple_layer:
                em.emit(
                    f"causal_rows/restore/layer{layer}/k{rslot}",
                    f"select-prefix-{VERIFY_CAP}-{9 * g.hc_width}-f16-dyn1",
                    lambda: speculation.select_prefix.__wrapped__(
                        VERIFY_CAP, 9 * g.hc_width, "float16", dynamic_rows=True
                    ),
                    dict(
                        Prefix=buf(verify_ple_prefix),
                        Count=buf("AcceptedInputs"),
                        State=buf("State_ple"),
                    ),
                    rows=VERIFY_CAP,
                    symbolic=True,
                )
                rslot += 1
            em.emit(
                f"causal_rows/restore/layer{layer}/k{rslot}",
                f"select-prefix-{VERIFY_CAP}-{g.history_taps * g.conv_channels}-f16-dyn1",
                lambda: speculation.select_prefix.__wrapped__(
                    VERIFY_CAP, g.history_taps * g.conv_channels, "float16", dynamic_rows=True
                ),
                dict(
                    Prefix=buf(verify_conv_prefix[layer]),
                    Count=buf("AcceptedInputs"),
                    State=buf(f"State_{layer}_conv"),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )
            rslot += 1
            em.emit(
                f"causal_rows/restore/layer{layer}/k{rslot}",
                f"gdn-commit-{VERIFY_CAP}-kh{g.k_heads}-vh{g.v_heads}-dyn1",
                lambda: gdn_commit.__wrapped__(
                    VERIFY_CAP, dynamic_rows=True, key_heads=g.k_heads, value_heads=g.v_heads
                ),
                dict(
                    K=buf(verify_gdn_k[layer]),
                    G=buf(verify_gdn_g[layer]),
                    Update=buf(verify_gdn_update[layer]),
                    Accepted=buf("AcceptedInputs"),
                    State=buf(f"State_{layer}_gdn"),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )
        else:
            # target QSA: 19 kernels
            s = _emit_qsa_private(
                em,
                f"causal_rows/target/layer{layer}/private",
                0,
                layer,
                w_prefix,
                target_wf,
                g,
                SEG_CAP,
                True,
            )
            s = _emit_qsa_index_and_attn(
                em,
                f"causal_rows/target/layer{layer}/private",
                s,
                layer,
                w_prefix,
                target_wf,
                g,
                SEG_CAP,
                True,
            )
            assert s == 19
            # verify QSA: 20 kernels
            s = _emit_qsa_private(
                em,
                f"causal_rows/verify/layer{layer}/private",
                0,
                layer,
                w_prefix,
                verify_wf,
                g,
                VERIFY_CAP,
                True,
            )
            s = _emit_qsa_index_and_attn(
                em,
                f"causal_rows/verify/layer{layer}/private",
                s,
                layer,
                w_prefix,
                verify_wf,
                g,
                VERIFY_CAP,
                True,
                verify=True,
                pending_prefix_buf=verify_pending_prefix[layer],
            )
            assert s == 20
            # restore QSA: 1 kernel
            em.emit(
                f"causal_rows/restore/layer{layer}/k0",
                f"select-prefix-{VERIFY_CAP}-512-f16-dyn1",
                lambda: speculation.select_prefix.__wrapped__(
                    VERIFY_CAP, 4 * 128, "float16", dynamic_rows=True
                ),
                dict(
                    Prefix=buf(verify_pending_prefix[layer]),
                    Count=buf("AcceptedInputs"),
                    State=buf(f"State_{layer}_pending"),
                ),
                rows=VERIFY_CAP,
                symbolic=True,
            )

    # Target/verify capture & verify controls
    em.emit(
        "causal_rows/target/capture",
        f"capture-{SEG_CAP}-{g.hc_width}-r{CHUNK}-dyn1",
        lambda: fc.capture.__wrapped__(SEG_CAP, g.hc_width, ring=CHUNK, dynamic_rows=True),
        dict(
            Hidden=buf("FlashDecode_Residual"), Position=buf("Position"), Ring=buf("MtpHiddenRing")
        ),
        rows=SEG_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/verify/capture",
        f"capture-{VERIFY_CAP}-{g.hc_width}-r{CHUNK}-dyn1",
        lambda: fc.capture.__wrapped__(VERIFY_CAP, g.hc_width, ring=CHUNK, dynamic_rows=True),
        dict(
            Hidden=buf("FlashDecode_Residual"), Position=buf("Position"), Ring=buf("MtpHiddenRing")
        ),
        rows=VERIFY_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/verify/advance",
        f"advance-{VERIFY_CAP}-dyn1",
        lambda: control.advance.__wrapped__(VERIFY_CAP, dynamic_rows=True),
        dict(Step=buf("Position")),
        rows=VERIFY_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/verify/selections",
        f"selections-{VERIFY_CAP}-dyn1",
        lambda: fc.selections.__wrapped__(VERIFY_CAP, dynamic_rows=True),
        dict(
            Pair=buf("VerificationPairs"),
            Tokens=buf("VerificationTokens"),
            Status=buf("VerificationStatus"),
        ),
        rows=VERIFY_CAP,
        symbolic=True,
    )

    # DraftRows frame (capacity 512)
    reg.add("DraftRows_Embedding", "f16", [DRAFT_CAP, g.hidden], "workspace")
    reg.add("DraftRows_Condition", "f16", [DRAFT_CAP, g.hc_streams, g.hidden], "workspace")
    reg.add("DraftRows_Hidden", "f16", [DRAFT_CAP, g.hc_streams, g.hidden], "workspace")
    draft_wf = WorkspaceFrame(
        reg,
        g,
        "DraftRows",
        DRAFT_CAP,
        expert_bm=EXPERT_BM_DECODE,
        score_buf=f"DraftIndexScoresM{DRAFT_CAP}",
        residual_name="DraftRows_Hidden",
        embedding_name="DraftRows_Embedding",
        logits_name="FlashDecode_Logits",
        selected_name="FlashDecode_Selected",
        head_rows=HEAD_CAP,
    )
    draft_norm_emb = reg.add("DraftRows_NormEmb", "f16", [DRAFT_CAP, g.hidden], "workspace")
    draft_fused_emb = reg.add("DraftRows_FusedEmb", "f16", [DRAFT_CAP, g.hidden], "workspace")
    draft_norm_hid = reg.add(
        "DraftRows_NormHid", "f16", [DRAFT_CAP, g.hc_streams, g.hidden], "workspace"
    )
    draft_fused_hid = reg.add(
        "DraftRows_FusedHid", "f16", [DRAFT_CAP, g.hc_streams, g.hidden], "workspace"
    )

    # causal_rows/warm/*
    em.emit(
        "causal_rows/warm/gather",
        f"gather-target-{DRAFT_CAP}-{g.hc_width}-r{CHUNK}-dyn1",
        lambda: speculation.gather_target_hidden.__wrapped__(
            DRAFT_CAP, g.hc_width, CHUNK, ring=True, dynamic_rows=True
        ),
        dict(Target=buf("MtpHiddenRing"), Step=buf("MtpPosition"), Out=buf("DraftM512_Condition")),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/warm/length",
        f"causal-len-{DRAFT_CAP}",
        lambda: cr.length.__wrapped__(DRAFT_CAP),
        dict(Length=buf("MtpLength")),
        rows=DRAFT_CAP,
        symbolic=True,
        raw_prim=True,
    )
    em.emit(
        "causal_rows/warm/embedding",
        f"causal-copy-{DRAFT_CAP}-{g.hidden}",
        lambda: cr.copy.__wrapped__(DRAFT_CAP, g.hidden, "float16"),
        dict(Source=buf("DraftM512_Embedding"), Destination=buf("DraftRows_Embedding")),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/warm/condition",
        f"causal-copy-{DRAFT_CAP}-{g.hc_width}",
        lambda: cr.copy.__wrapped__(DRAFT_CAP, g.hc_width, "float16"),
        dict(Source=buf("DraftM512_Condition"), Destination=buf("DraftRows_Condition")),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/warm/advance",
        f"advance-{DRAFT_CAP}-dyn1",
        lambda: control.advance.__wrapped__(DRAFT_CAP, dynamic_rows=True),
        dict(Step=buf("MtpPosition")),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    em.emit(
        "causal_rows/warm/capture",
        f"gather-last-{DRAFT_CAP}-{g.hc_width}",
        lambda: fn.gather_last_row.__wrapped__(DRAFT_CAP, g.hc_width, dynamic_rows=True),
        dict(Source=buf("DraftRows_Hidden"), Destination=buf("DraftM1_Condition")),
        rows=DRAFT_CAP,
        symbolic=True,
        raw_prim=True,
    )

    # causal_rows/draft (19 QSA kernels for layer = g.mtp_layer)
    dw_prefix = f"DW_blk.{g.mtp_layer}."
    s = _emit_qsa_private(
        em,
        "causal_rows/draft",
        0,
        g.mtp_layer,
        dw_prefix,
        draft_wf,
        g,
        DRAFT_CAP,
        True,
        pos_buf="MtpPosition",
    )
    s = _emit_qsa_index_and_attn(
        em,
        "causal_rows/draft",
        s,
        g.mtp_layer,
        dw_prefix,
        draft_wf,
        g,
        DRAFT_CAP,
        True,
        pos_buf="MtpPosition",
    )
    assert s == 19

    # draft_rows/begin (5 kernels)
    em.emit(
        "draft_rows/begin/k0",
        f"mtp-norm-{DRAFT_CAP}-{g.hidden}-dyn1",
        lambda: fm.norm.__wrapped__(DRAFT_CAP, g.hidden, dynamic_rows=True),
        dict(
            X=buf("DraftRows_Embedding"),
            Gamma=buf("DW_pre_fc_norm_embedding.weight_value"),
            Out=buf(draft_norm_emb),
        ),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    em.emit(
        "draft_rows/begin/k1",
        f"mtp-norm-{DRAFT_CAP}-{g.hc_width}-dyn1",
        lambda: fm.norm.__wrapped__(DRAFT_CAP, g.hc_width, dynamic_rows=True),
        dict(
            X=buf("DraftRows_Condition"),
            Gamma=buf("DW_pre_fc_norm_hidden.weight_value"),
            Out=buf(draft_norm_hid),
        ),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    _emit_bf16_proj(
        em,
        "draft_rows/begin/k2",
        draft_norm_emb,
        "DW_fc_embedding.weight_value",
        draft_fused_emb,
        g.hidden,
        g.hidden,
        DRAFT_CAP,
        True,
    )
    em.emit(
        "draft_rows/begin/k3",
        f"bf16-{DRAFT_CAP * g.hc_streams}-{g.hidden}-{g.hidden}-float16-64-64-dyn1",
        lambda: fn.dense_projection.__wrapped__(
            DRAFT_CAP * g.hc_streams,
            g.hidden,
            g.hidden,
            "bfloat16",
            "float16",
            block_m=64,
            block_n=64,
            dynamic_rows=True,
        ),
        dict(
            A=buf(draft_norm_hid),
            Weight=buf("DW_fc_hidden.weight_value"),
            Output=buf(draft_fused_hid),
        ),
        rows=DRAFT_CAP,
        symbolic=True,
        multiplier=g.hc_streams,
    )
    em.emit(
        "draft_rows/begin/k4",
        f"mtp-fuse-{DRAFT_CAP}-{g.hidden}-dyn1",
        lambda: fm.fuse.__wrapped__(DRAFT_CAP, g.hidden, g.hc_streams, dynamic_rows=True),
        dict(
            Embedding=buf(draft_fused_emb), Hidden=buf(draft_fused_hid), Out=buf("DraftRows_Hidden")
        ),
        rows=DRAFT_CAP,
        symbolic=True,
    )

    def emit_draft_mixer(
        nxt, w_prefix: str, inject_buf: str | None, cap: int, res_buf: str
    ) -> None:
        em.emit(
            nxt(),
            f"hc-norm-{cap}-{g.hidden}-dyn1",
            lambda cap=cap: hc.hc_norm.__wrapped__(
                cap, g.hidden, g.hc_streams, dtype="float16", dynamic_rows=True
            ),
            dict(
                Residual=buf(res_buf),
                Weight=buf(f"{w_prefix}norm.weight_value"),
                Normed=buf(draft_wf.normed),
            ),
            rows=cap,
            symbolic=True,
        )
        _emit_hc_proj(
            em,
            nxt(),
            draft_wf.normed,
            f"{w_prefix}down.weight_value",
            draft_wf.down,
            g.hc_rank,
            g.hc_width,
            cap,
            True,
            g,
            silu=False,
        )
        em.emit(
            nxt(),
            f"hc-silu-{cap}-{g.hc_rank}-dyn1",
            lambda cap=cap: hc.hc_silu.__wrapped__(
                cap, g.hc_rank, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(Down=buf(draft_wf.down), Activated=buf(draft_wf.activated)),
            rows=cap,
            symbolic=True,
        )
        _emit_hc_proj(
            em,
            nxt(),
            draft_wf.activated,
            f"{w_prefix}up.weight_value",
            draft_wf.up,
            g.hc_width,
            g.hc_rank,
            cap,
            True,
            g,
            silu=False,
        )
        em.emit(
            nxt(),
            f"hc-mix-{cap}-{g.hidden}-dyn1",
            lambda cap=cap: hc.hc_mix.__wrapped__(
                cap, g.hidden, g.hc_streams, "float16", dynamic_rows=True
            ),
            dict(Normed=buf(draft_wf.normed), Up=buf(draft_wf.up), Mixed=buf(draft_wf.mixed)),
            rows=cap,
            symbolic=True,
        )
        if inject_buf is not None:
            _emit_hc_proj(
                em,
                nxt(),
                draft_wf.normed,
                f"{w_prefix}inject.weight_value",
                inject_buf,
                g.hc_streams,
                g.hc_width,
                cap,
                True,
                g,
            )

    # draft_rows/pre (11 kernels; draft Q is W8)
    dpre = 0

    def dprenxt() -> str:
        nonlocal dpre
        n = f"draft_rows/pre/k{dpre}"
        dpre += 1
        return n

    emit_draft_mixer(
        dprenxt, f"{dw_prefix}hc_attn_", draft_wf.inject_attn, DRAFT_CAP, draft_wf.residual
    )
    _emit_quant(
        em,
        dprenxt(),
        draft_wf.mixed,
        draft_wf.quant_q[g.hidden],
        draft_wf.quant_s[g.hidden],
        g.hidden,
        DRAFT_CAP,
        True,
    )
    _emit_w8(
        em,
        dprenxt(),
        draft_wf.quant_q[g.hidden],
        draft_wf.quant_s[g.hidden],
        f"{dw_prefix}attn_q.weight",
        draft_wf.qgate,
        2 * g.qsa_width,
        g.hidden,
        DRAFT_CAP,
        True,
    )
    _emit_w8(
        em,
        dprenxt(),
        draft_wf.quant_q[g.hidden],
        draft_wf.quant_s[g.hidden],
        f"{dw_prefix}attn_k.weight",
        draft_wf.qsa_k,
        g.kv_width,
        g.hidden,
        DRAFT_CAP,
        True,
    )
    _emit_w8(
        em,
        dprenxt(),
        draft_wf.quant_q[g.hidden],
        draft_wf.quant_s[g.hidden],
        f"{dw_prefix}attn_v.weight",
        draft_wf.qsa_v,
        g.kv_width,
        g.hidden,
        DRAFT_CAP,
        True,
    )
    _emit_w8(
        em,
        dprenxt(),
        draft_wf.quant_q[g.hidden],
        draft_wf.quant_s[g.hidden],
        f"{dw_prefix}index_qk.weight",
        draft_wf.index_qk,
        640,
        g.hidden,
        DRAFT_CAP,
        True,
    )
    assert dpre == 11

    # draft_rows/post (28 kernels)
    dpost = 0

    def dpostnxt() -> str:
        nonlocal dpost
        n = f"draft_rows/post/k{dpost}"
        dpost += 1
        return n

    _emit_quant(
        em,
        dpostnxt(),
        draft_wf.qsa_out,
        draft_wf.quant_q[g.qsa_width],
        draft_wf.quant_s[g.qsa_width],
        g.qsa_width,
        DRAFT_CAP,
        True,
    )
    _emit_w8(
        em,
        dpostnxt(),
        draft_wf.quant_q[g.qsa_width],
        draft_wf.quant_s[g.qsa_width],
        f"{dw_prefix}attn_output.weight",
        draft_wf.block,
        g.hidden,
        g.qsa_width,
        DRAFT_CAP,
        True,
    )
    em.emit(
        dpostnxt(),
        f"hc-comb-{DRAFT_CAP}-{g.hidden}-dyn1",
        lambda: hc.hc_combine.__wrapped__(
            DRAFT_CAP, g.hidden, g.hc_streams, "float16", dynamic_rows=True
        ),
        dict(
            Block=buf(draft_wf.block),
            Residual=buf(draft_wf.residual),
            Inject=buf(draft_wf.inject_attn),
            Output=buf(draft_wf.residual),
        ),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    emit_draft_mixer(
        dpostnxt, f"{dw_prefix}hc_ffn_", draft_wf.inject_ffn, DRAFT_CAP, draft_wf.residual
    )
    _emit_expert_block(
        em,
        dpostnxt,
        dw_prefix,
        draft_wf,
        g,
        DRAFT_CAP,
        True,
        large_hist=False,
        fused_shared_swiglu=False,
    )
    em.emit(
        dpostnxt(),
        f"hc-comb-{DRAFT_CAP}-{g.hidden}-dyn1",
        lambda: hc.hc_combine.__wrapped__(
            DRAFT_CAP, g.hidden, g.hc_streams, "float16", dynamic_rows=True
        ),
        dict(
            Block=buf(draft_wf.block),
            Residual=buf(draft_wf.residual),
            Inject=buf(draft_wf.inject_ffn),
            Output=buf(draft_wf.residual),
        ),
        rows=DRAFT_CAP,
        symbolic=True,
    )
    assert dpost == 28

    # draft_rows/head (9 kernels, capacity 128; shares Q4_output, uses DW_output_hc_*)
    dh = 0

    def dhnxt() -> str:
        nonlocal dh
        n = f"draft_rows/head/k{dh}"
        dh += 1
        return n

    emit_draft_mixer(dhnxt, "DW_output_hc_", None, HEAD_CAP, "DraftRows_Hidden")
    _emit_quant(
        em, dhnxt(), draft_wf.mixed, draft_wf.head_q, draft_wf.head_s, g.hidden, HEAD_CAP, True
    )
    _emit_q4(
        em,
        dhnxt(),
        draft_wf.mixed,
        draft_wf.head_q4_q,
        draft_wf.head_q4_s,
        "Q4_output",
        "Q4_output_signs",
        "FlashDecode_Logits",
        g.vocab,
        g.hidden,
        HEAD_CAP,
        True,
        emit_rotation=True,
        out_dtype="float32",
    )
    em.emit(
        dhnxt(),
        f"greedy-part-{HEAD_CAP}-{g.vocab}-dyn1",
        lambda: greedy.greedy_partials.__wrapped__(g.vocab, HEAD_CAP, dynamic_rows=True),
        dict(
            Logits=buf("FlashDecode_Logits"),
            Values=buf(draft_wf.top_values),
            Indices=buf(draft_wf.top_indices),
            Invalid=buf(draft_wf.top_invalid),
        ),
        rows=HEAD_CAP,
        symbolic=True,
    )
    em.emit(
        dhnxt(),
        f"greedy-merge-{HEAD_CAP}-{g.vocab}-dyn1",
        lambda: greedy.greedy_merge.__wrapped__(g.vocab, HEAD_CAP, dynamic_rows=True),
        dict(
            Values=buf(draft_wf.top_values),
            Indices=buf(draft_wf.top_indices),
            Invalid=buf(draft_wf.top_invalid),
            Output=buf("FlashDecode_Selected"),
        ),
        rows=HEAD_CAP,
        symbolic=True,
    )
    assert dh == 9

    em.emit(
        "draft_rows/selections",
        "selections-1-dyn0",
        lambda: fc.selections.__wrapped__(1, dynamic_rows=False),
        dict(Pair=buf("FlashDecode_Selected"), Tokens=buf("MtpToken"), Status=buf("MtpStatus")),
        rows=1,
        symbolic=False,
        raw_prim=True,
    )


def build_package(args) -> str:
    import tilelang
    import torch
    from orinfer_build.compiler.cuda.common import configure
    from orinfer_build.models.sampling import append as append_sampling

    started = time.monotonic()
    configure()
    checkpoint = args.checkpoint.resolve(strict=True)
    config = json.loads((checkpoint / "config.json").read_text())
    g = Geometry.from_config(config, args.context)
    source = Checkpoint(checkpoint, verify_hashes=False)

    args.output.mkdir(parents=True, exist_ok=True)
    engine = args.engine.resolve(strict=True) if args.engine else (ROOT / "target/release/orinfer")

    with atomic_model(args.model_output) as staging:
        staging.mkdir(parents=True, exist_ok=True)
        # Copy config and frontend files
        for name in ("config.json", *FRONTEND):
            src = checkpoint / name
            if src.is_file():
                shutil.copyfile(src, staging / name)

        reg = BufferRegistry()
        input_assets, weight_bytes, weight_params = export_weights_and_cpu(
            source, g, reg, staging, args.output
        )
        reset_buffers, kv_buffers, prefix_divisors, score_workspace = (
            allocate_sequence_and_controls(reg, g)
        )

        pkg_root = staging / "cache/.pkg-staging"
        pkg_root.mkdir(parents=True, exist_ok=True)
        em = KernelEmitter(pkg_root, args.output)

        print("Emitting decode (m=1)...", flush=True)
        emit_target_program(em, reg, g, mode="decode")
        print("Emitting prefill_m4096 (dynamic 1..4096)...", flush=True)
        emit_target_program(em, reg, g, mode="prefill")
        print("Emitting unified flash_decode + private state...", flush=True)
        decode_wf, batch_layout = emit_unified_decode(em, reg, g)
        print("Emitting causal_rows + draft_rows (MTP)...", flush=True)
        emit_causal_and_draft(em, reg, g, decode_wf)

        mtp_spec = dict(
            position="MtpPosition",
            input="MtpInput",
            token="MtpToken",
            status="MtpStatus",
            verification_tokens="VerificationTokens",
            verification_status="VerificationStatus",
            draft_logits="DraftLogits",
            verification_logits="VerificationLogits",
            accepted_inputs="AcceptedInputs",
            target_length="PositionOut",
            draft_program="mtp_draft",
            hidden_ring="MtpHiddenRing",
            commit_always=True,
            draft_snapshot_program="mtp_snapshot",
            draft_restore_program="mtp_restore_draft",
            default_verification_tokens=4,
            capture_plans=[
                dict(tokens=1, program="mtp_capture_m1"),
                dict(tokens=CHUNK, program="mtp_capture_m4096"),
            ],
            warm_plans=[
                dict(min_tokens=1, tokens=DRAFT_CAP, program="mtp_warm", head_program="mtp_head"),
            ],
            verification_plans=[
                dict(
                    min_tokens=2,
                    tokens=VERIFY_CAP,
                    program="mtp_verify",
                    restore_program="mtp_restore",
                    capture_program="mtp_capture",
                ),
            ],
            batch_verification_tokens=list(range(2, VERIFY_CAP + 1)),
            batch_draft_profiles=[8],
            batch_warm=True,
            batch_warm_capacity=64,
            batch_programs=[
                "draft_rows/begin",
                "draft_rows/pre",
                "draft_rows/post",
                "draft_rows/head",
                "causal_rows/draft",
                *[f"causal_rows/verify/layer{layer}/private" for layer in range(g.layers)],
                f"causal_rows/verify/layer{g.ple_layer}/ple",
                "causal_rows/verify/capture",
            ],
        )

        metadata = dict(
            schema_version=2,
            target="sm_87",
            model=g.model_name,
            chunk_tokens=CHUNK,
            max_context=g.context,
            vocab=g.vocab,
            toolchain=dict(
                tilelang=tilelang.__version__,
                torch=torch.__version__,
                cuda=torch.version.cuda,
            ),
            buffers=list(reg.buffers.values()),
            reset_buffers=reset_buffers,
            input="Input",
            token="Token",
            status="Status",
            logits="Logits",
            position="Position",
            weight_bytes=weight_bytes,
            weight_parameters=weight_params,
            weight_scope="Qwen4 single-resident E8P Q2 experts, Row-Q4 QKV/Z/Q/head, W8 dense, BF16 HC, CPU E8P PLE",
            input_assets=input_assets,
            kv_cache=dict(
                direct_prefill=True,
                demand_mapping=True,
                buffers=kv_buffers,
                prefix_divisors=prefix_divisors,
                prefill_workspace=score_workspace,
                growth={},
            ),
            batch_layout=batch_layout,
            mtp=mtp_spec,
        )

        data = dict(
            schema_version=1,
            architecture="flash_next",
            compute_policy="int8_quality",
            execution_package="",
            buffer_scopes=dict(reg.scopes),
            frontend_assets={},
            metadata=metadata,
        )

        signature = dict(
            text=config["text_config"],
            quantization=config["quantization_config"],
        )
        package = dict(
            schema_version=2,
            target="sm_87",
            architecture="flash_next",
            compute_policy="int8_quality",
            config_signature=signature,
            prefill_profiles=[dict(tokens=CHUNK, min_tokens=1, kind="flash_dynamic_recurrent")],
            batch_profiles=[2, 4, 8, 16, 32, 64, 128],
            prefill_batch_profiles=[dict(tokens=DECODE_CAP, kind="flash_mixed_grouped")],
            greedy_sampling=False,
            batch_gdn=False,
            toolchain=dict(metadata["toolchain"]),
            buffer_contracts=[
                {k: v for k, v in b.items() if k != "data"} for b in metadata["buffers"]
            ],
            kernels=em.kernels,
            dynamic_batch_kernels=em.dynamic,
            plan_kernel_contracts=sorted(k["name"] for k in em.kernels),
        )

        print("Appending GPU sampling kernels...", flush=True)
        append_sampling(data, package, pkg_root, args.output / "sampling")
        # Ensure all non-sampling kernels stay in plan_kernel_contracts as well
        package["plan_kernel_contracts"] = sorted(k["name"] for k in package["kernels"])

        print("Compacting Schema 2 execution package...", flush=True)
        digest = compact_package(pkg_root, package, staging / "cache/packages")
        shutil.rmtree(pkg_root)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
        pin_assets(staging)

        print(f"Validating plan with {engine} plan-model...", flush=True)
        completed = subprocess.run(
            [str(engine), "plan-model", str(staging)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"orinfer plan-model failed (code {completed.returncode}):\n{completed.stderr}"
            )
        plan_report = json.loads(completed.stdout)["manifest"]
        print(
            f"plan-model OK: {len(plan_report['programs'])} programs, "
            f"{len(plan_report['kernels'])} kernels, package={digest[:12]}...",
            flush=True,
        )

    write_json(
        args.output / "bootstrap-result.json",
        dict(
            complete=True,
            model=str(args.model_output),
            execution_package=digest,
            seconds=round(time.monotonic() - started, 2),
        ),
    )
    print(f"COMPLETE {digest} ({time.monotonic() - started:.1f}s)", flush=True)
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, required=True, help="Published quantized Qwen4/Flash model dir"
    )
    p.add_argument(
        "--model-output", type=Path, required=True, help="Destination native Schema 2 model dir"
    )
    p.add_argument("--output", type=Path, required=True, help="Build cache / scratch output dir")
    p.add_argument(
        "--context", type=int, default=262144, help="Max context length (default: 262144)"
    )
    p.add_argument(
        "--engine", type=Path, help="Path to orinfer binary (default: target/release/orinfer)"
    )
    args = p.parse_args()
    build_package(args)


if __name__ == "__main__":
    main()
