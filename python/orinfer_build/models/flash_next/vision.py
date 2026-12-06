"""Attach the 27-layer ViT encoder, visual overlays, and MRoPE to a Flash/Qwen4 package.

Works on top of any sealed Schema 2 Flash Next / Qwen4-35B-A3B model package (both
bootstrapped and SM87-tuned), preserving all tuned text and MTP projection/expert
weights and cubins while adding exact FP16 ViT weights, dynamic ``vision`` kernels,
visual overlays, and MRoPE QSA/indexer bindings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.common.paths import ROOT, work_path
from orinfer_build.compiler.compile import primitive
from orinfer_build.compiler.cuda.common import configure, export_kernel
from orinfer_build.compiler.host_compiler import Compiler
from orinfer_build.contracts.abi import evaluate, parse_host, validate_parameter_count
from orinfer_build.contracts.row_contract import contract as row_contract
from orinfer_build.contracts.vision import validate_vision
from orinfer_build.packaging.compact import compact_package
from orinfer_build.packaging.package import pin_assets
from orinfer_build.packaging.publication import atomic_model, clone_model, load_model
from orinfer_build.tuning.row_convergence import divide_rows


PATCHES = 8192
HEAD_CAP = 128
CHUNK = 4096
QSA_SPLITS = 8

DTYPE_BYTES = {
    "u8": 1,
    "i8": 1,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "u32": 4,
    "i32": 4,
    "i64": 8,
    "u64": 8,
}


def _buf(name: str, offset: int = 0) -> dict:
    if offset:
        return dict(kind="buffer_slice", name=name, offset=offset)
    return dict(kind="buffer", name=name)


def _add_buffer(
    data: dict,
    package: dict,
    buffers: dict[str, dict],
    name: str,
    dtype: str,
    shape: list[int],
    scope: str,
    *,
    access: str = "read_write",
    tensor_data: dict | None = None,
) -> dict:
    if name in buffers:
        raise ValueError(f"Vision buffer collides with existing buffer: {name}")
    contract = dict(
        name=name,
        dtype=dtype,
        shape=list(shape),
        alignment=256,
        layout="native_contiguous",
        access=access,
    )
    entry = dict(contract, data=tensor_data)
    data["metadata"]["buffers"].append(entry)
    data["buffer_scopes"][name] = scope
    package["buffer_contracts"].append(contract)
    buffers[name] = entry
    return entry


def _export_vision_weights(
    checkpoint: Path,
    weights_dir: Path,
    data: dict,
    package: dict,
    buffers: dict[str, dict],
) -> int:
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        src_map = json.loads(index_path.read_text())["weight_map"]
        visual_keys = sorted(k for k in src_map if k.startswith("model.visual."))
        by_shard: dict[str, list[str]] = {}
        for k in visual_keys:
            by_shard.setdefault(src_map[k], []).append(k)
    else:
        single = checkpoint / "model.safetensors"
        with safe_open(single, framework="pt", device="cpu") as f:
            visual_keys = sorted(k for k in f.keys() if k.startswith("model.visual."))
        by_shard = {"model.safetensors": visual_keys}

    if not visual_keys:
        raise ValueError(f"No model.visual.* weights found in {checkpoint}")

    shard_name = "vision.safetensors"
    shard_path = weights_dir / shard_name
    shard_tensors: dict[str, np.ndarray] = {}
    params = 0

    for src_file, keys in sorted(by_shard.items()):
        with safe_open(checkpoint / src_file, framework="pt", device="cpu") as stream:
            for key in keys:
                original = stream.get_tensor(key)
                tensor = original.to(torch.float16)
                if not torch.equal(tensor.to(original.dtype), original):
                    delta = (tensor.float() - original.float()).abs()
                    if not bool(torch.isfinite(tensor).all()) or float(delta.max()) > 2**-25:
                        raise ValueError(
                            f"Vision weight conversion exceeds FP16 subnormal rounding: {key}"
                        )
                if key == "model.visual.patch_embed.proj.weight":
                    tensor = tensor.flatten(1)
                arr = tensor.contiguous().numpy()
                buf_name = "Vision_" + key.removeprefix("model.visual.").replace(".", "_")
                raw = arr.tobytes()
                sha = hashlib.sha256(raw).hexdigest()
                shard_tensors[buf_name] = arr
                params += int(arr.size)
                _add_buffer(
                    data,
                    package,
                    buffers,
                    buf_name,
                    "f16",
                    list(arr.shape),
                    "weights",
                    access="read",
                    tensor_data=dict(tensor=buf_name, sha256=sha),
                )

    save_file(
        shard_tensors,
        shard_path,
        metadata={f"orin.layout.{buf_name}": "native_contiguous" for buf_name in shard_tensors},
    )
    idx_file = weights_dir / "model.safetensors.index.json"
    idx = json.loads(idx_file.read_text())
    for buf_name in shard_tensors:
        idx["weight_map"][buf_name] = shard_name
    total_bytes = sum(
        int(math.prod(b["shape"])) * DTYPE_BYTES[b["dtype"]]
        for b in data["metadata"]["buffers"]
        if b["access"] == "read"
    )
    idx["metadata"]["total_size"] = total_bytes
    write_json(idx_file, idx)
    data["metadata"]["weight_bytes"] = total_bytes
    data["metadata"]["weight_parameters"] += params
    return params


class _VisionEmitter:
    """Compile and cache SM87 vision/MRoPE/overlay kernels using the package layout."""

    def __init__(self, pkg_root: Path, aot_cache: Path):
        self.pkg_root = pkg_root
        self.aot_cache = aot_cache
        self.aot_cache.mkdir(parents=True, exist_ok=True)
        self.compiled: dict[str, tuple[dict, dict, str]] = {}

    def _compile(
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
        folder = self.aot_cache / key
        if not all((folder / f).is_file() for f in ("kernel.cubin", "kernel.cu", "host.txt")):
            import tilelang
            from kernels.shared.rows import explicit_rows

            print(f"COMPILE {key}", flush=True)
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
                    pass_configs=pass_configs or {},
                )
            export_kernel(kernel, folder)
        assets = {}
        for field, filename in (
            ("module", "kernel.cubin"),
            ("source", "kernel.cu"),
            ("host_abi", "host.txt"),
        ):
            target = self.pkg_root / "kernels" / key / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(folder / filename, target)
            assets[field] = dict(
                file=str(target.relative_to(self.pkg_root)),
                sha256=file_hash(target),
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
        rows: int,
        symbolic: bool = True,
        raw_prim: bool = False,
        row_divisor: int = 1,
        pass_configs: dict | None = None,
    ) -> tuple[dict, dict | None]:
        import re

        host, assets, source = self._compile(
            key, build, symbolic=symbolic, raw_prim=raw_prim, pass_configs=pass_configs
        )
        dims = dict(M=rows, m=rows, rows=rows, batch=rows)
        launch = host["launch_expressions"]
        args = []
        for arg in host["ordered_arguments"]:
            value, ctype = arg["value"], arg["ctype"]
            if ctype in ("ctypes.c_int32", "c_int32", "ctypes.c_int"):
                args.append(dict(kind="i32", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_int64", "c_int64"):
                args.append(dict(kind="i64", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_uint32", "c_uint32"):
                args.append(dict(kind="u32", value=evaluate(value, dims)))
            elif ctype in ("ctypes.c_void_p", "c_void_p") and value.endswith(".data_ptr()"):
                param = value.removesuffix(".data_ptr()")
                if param not in bindings:
                    raise KeyError(
                        f"{name} ({key}): missing binding '{param}', have {sorted(bindings)}"
                    )
                args.append(dict(bindings[param]))
            else:
                raise ValueError(f"{name} ({key}): unsupported ABI arg {arg}")
        entry = dict(
            name=name,
            **assets,
            symbol=host["symbol"],
            grid=[evaluate(launch["gridDim" + a], dims) for a in "XYZ"],
            block=[evaluate(launch["blockDim" + a], dims) for a in "XYZ"],
            shared_memory_bytes=evaluate(launch["sharedMemBytes"], dims),
            cooperative=False,
            args=args,
        )
        proto = re.search(r"\b" + re.escape(entry["symbol"]) + r"\s*\(([^)]*)\)", source)
        if proto is None or len(proto[1].split(",")) != len(args):
            raise ValueError(f"{name}: CUDA prototype mismatch for {entry['symbol']}")
        entry["readonly_arguments"] = [
            "*" not in v or bool(re.search(r"\bconst\b", v)) for v in proto[1].split(",")
        ]
        dyn = None
        if symbolic:
            dyn = row_contract(entry, host, rows)
            if row_divisor != 1:
                dyn = divide_rows(dyn, row_divisor)
                dyn["capacity"] = rows * row_divisor
        return entry, dyn


def _strip_packet_table(data: dict, package: dict, buffers: dict[str, dict]) -> None:
    """Remove generated indirect packet kernels/tables so packet_graph rebuilds cleanly."""
    meta = data["metadata"]
    for obj in (meta, meta.get("mtp")):
        if isinstance(obj, dict):
            obj.pop("packet_table", None)
    table_name = "QwenMtpPacketPointers"
    meta["buffers"] = [b for b in meta["buffers"] if b["name"] != table_name]
    package["buffer_contracts"] = [
        b for b in package["buffer_contracts"] if b["name"] != table_name
    ]
    data["buffer_scopes"].pop(table_name, None)
    buffers.pop(table_name, None)
    prefixes = ("qwen_rows/packet_kernel/", "qwen_rows/packet_copy/", "flash_decode/packet_kernel/")
    package["kernels"] = [
        k
        for k in package["kernels"]
        if not k["name"].startswith(prefixes) and "/packet_kernel/" not in k["name"]
    ]
    package["dynamic_batch_kernels"] = [
        k
        for k in package["dynamic_batch_kernels"]
        if not k["name"].startswith(prefixes) and "/packet_kernel/" not in k["name"]
    ]
    package["plan_kernel_contracts"] = sorted(k["name"] for k in package["kernels"])


def _rebuild_flash_decode_private_with_mrope(
    em: _VisionEmitter,
    data: dict,
    package: dict,
    buffers: dict[str, dict],
    text: dict,
    max_features: int,
) -> None:
    """Add MRopePositions to state_columns and rebuild flash_decode_state + packet I/O."""
    from kernels.cuda.model import (
        decode_packet,
        flash_next as fn,
        ple,
        qsa,
        qsa_attention as qsat,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence
    from kernels.cuda.model.independent_rows import history_commit, independent_rows
    from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep

    meta = data["metadata"]
    layout = meta["batch_layout"]
    layers = int(text["num_hidden_layers"])
    hidden = int(text["hidden_size"])
    hc_streams = int(text["hc_count"])
    hc_width = hidden * hc_streams
    q_heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    k_heads = int(text["linear_num_key_heads"])
    v_heads = int(text["linear_num_value_heads"])
    k_dim = int(text["linear_key_head_dim"])
    v_dim = int(text["linear_value_head_dim"])
    conv_ch = 2 * k_heads * k_dim + v_heads * v_dim
    taps = int(text["linear_conv_kernel_dim"])
    hist_taps = taps - 1
    context = int(meta["max_context"])
    vocab = int(meta["vocab"])
    attention = [k in ("full_attention", "indexed_attention") for k in text["layer_types"]]

    # Update state_columns (sorted) and resize FlashBatchPointers
    cols = sorted(set(layout["state_columns"]) | {"MRopePositions"})
    layout["state_columns"] = cols
    col_map = {name: i for i, name in enumerate(cols)}
    private_stride = layers * len(cols)
    new_ptr_shape = [HEAD_CAP * (private_stride + 10)]
    for buf_list in (meta["buffers"], package["buffer_contracts"]):
        for b in buf_list:
            if b["name"] == "FlashBatchPointers":
                b["shape"] = new_ptr_shape
    buffers["FlashBatchPointers"]["shape"] = new_ptr_shape

    # Compute FlashPrivateScratch offsets (identical layout to bootstrap.py)
    blocks = (context + 3) // 4
    segments = (blocks + 1023) // 1024
    scratch_specs = [
        ("M1_HistoryOut", 2 * hist_taps * conv_ch),
        ("GdnQ", 2 * k_heads * k_dim),
        ("GdnK", 2 * k_heads * k_dim),
        ("GdnV", 2 * v_heads * v_dim),
        ("GdnPrefixDummy", 4 * v_heads * k_dim * v_dim),
        ("QsaQuery", 2 * q_heads * head_dim),
        ("QsaGate", 2 * q_heads * head_dim),
        ("StagedK", 2 * kv_heads * head_dim),
        ("StagedV", 2 * kv_heads * head_dim),
        ("IndexQ", 2 * 4 * 128),
        ("IndexScores", 4 * blocks),
        ("IndexPrefix", 4),
        ("IndexRemaining", 4),
        ("IndexGreater", 4),
        ("IndexHist", 4 * segments * 256),
        ("IndexCounts", 4 * 2 * segments),
        ("IndexOffsets", 4 * 2 * segments),
        ("SelectedIdx", 4 * 2051),
        ("SparseMax", 4 * q_heads * QSA_SPLITS),
        ("SparseDen", 4 * q_heads * QSA_SPLITS),
        ("SparseOut", 4 * q_heads * QSA_SPLITS * head_dim),
    ]
    scratch_offsets: dict[str, int] = {}
    cursor = 0
    for sname, nbytes in scratch_specs:
        cursor = (cursor + 255) // 256 * 256
        scratch_offsets[sname] = cursor
        cursor += nbytes

    kernels_by_name = {k["name"]: k for k in package["kernels"]}
    dyn_by_name = {k["name"]: k for k in package["dynamic_batch_kernels"]}

    def put(name: str, item: dict, dyn: dict | None) -> None:
        kernels_by_name[name] = item
        if dyn is not None:
            dyn_by_name[name] = dyn

    # Remove old flash_decode_state/* sub-variants (e.g. auxiliary qsa_pair overrides) so canonical is clean
    for dead in [
        k
        for k in list(kernels_by_name)
        if k.startswith("flash_decode_state/")
        and ("/rows/" in k or "/choice/" in k or "/skip/" in k)
    ]:
        kernels_by_name.pop(dead, None)
        dyn_by_name.pop(dead, None)

    # Rebuild flash_decode/packet/{inputs,end,outputs} with new private_stride + vision=True
    put(
        "flash_decode/packet/inputs",
        *em.emit(
            "flash_decode/packet/inputs",
            f"pkt-in-vis-s{private_stride}-h{hidden}-f{max_features}",
            lambda: decode_packet.inputs.__wrapped__(
                private_stride, context, max_features, True, hidden=hidden
            ),
            dict(
                Pointers=_buf("FlashBatchPointers"),
                Embedding=_buf("FlashDecode_M1_Embedding"),
                Ple=_buf("FlashDecode_M1_Ple"),
            ),
            rows=HEAD_CAP,
            symbolic=True,
            raw_prim=True,
        ),
    )
    put(
        "flash_decode/packet/end",
        *em.emit(
            "flash_decode/packet/end",
            f"pkt-end-s{private_stride}-hw{hc_width}",
            lambda: decode_packet.end.__wrapped__(private_stride, CHUNK, True, hc_width=hc_width),
            dict(Pointers=_buf("FlashBatchPointers"), Hidden=_buf("FlashDecode_Residual")),
            rows=HEAD_CAP,
            symbolic=True,
            raw_prim=True,
        ),
    )
    put(
        "flash_decode/packet/outputs",
        *em.emit(
            "flash_decode/packet/outputs",
            f"pkt-out-s{private_stride}-v{vocab}",
            lambda: decode_packet.outputs.__wrapped__(private_stride, vocab),
            dict(
                Pointers=_buf("FlashBatchPointers"),
                Logits=_buf("FlashDecode_Logits"),
                Selected=_buf("FlashDecode_Selected"),
            ),
            rows=HEAD_CAP,
            symbolic=True,
            raw_prim=True,
        ),
    )

    def emit_indep(
        name: str,
        key: str,
        fn_factory,
        roles: dict[str, tuple[str, str]],
        offsets: dict[str, int],
        extra_bindings: dict[str, dict],
        *,
        ptr_offset: int,
        cols_map: dict[str, int],
        stride: int,
        pass_configs: dict | None = None,
    ) -> None:
        def build():
            wrapped, _ = independent_rows(
                fn_factory(),
                HEAD_CAP,
                roles,
                cols_map,
                row_stride=stride,
                dynamic=True,
                offsets=offsets,
            )
            return wrapped

        all_bindings = dict(extra_bindings)
        all_bindings["Pointers"] = _buf("FlashBatchPointers", ptr_offset)
        put(
            name,
            *em.emit(
                name,
                key,
                build,
                all_bindings,
                rows=HEAD_CAP,
                symbolic=True,
                raw_prim=True,
                pass_configs=pass_configs,
            ),
        )

    # Rebuild flash_decode_ple with updated ple_ptr_offset
    ple_ptr_offset = HEAD_CAP * private_stride * 8
    ple_cols = {"State_ple": 9}
    emit_indep(
        "flash_decode_ple/k0",
        f"indep-ple-conv-{hc_width}",
        lambda: ple.ple_conv.__wrapped__(1, hc_width),
        dict(
            Normed=("row", "PleNormed"),
            Gated=("row", "PleGated"),
            State=("private", "State_ple"),
            Weight=("weight", "PleConvHalf"),
            Output=("row", "PleOut"),
        ),
        {},
        dict(
            Normed=_buf("FlashDecode_PleNormed"),
            Gated=_buf("FlashDecode_PleGated"),
            Weight=_buf("PleConvHalf"),
            Output=_buf("FlashDecode_PleOut"),
        ),
        ptr_offset=ple_ptr_offset,
        cols_map=ple_cols,
        stride=10,
    )
    emit_indep(
        "flash_decode_ple/k1",
        f"indep-ple-hist-{hc_width}",
        lambda: ple.ple_history.__wrapped__(1, hc_width),
        dict(
            Normed=("row", "PleNormed"),
            State=("private", "State_ple"),
            NextState=("private", "State_ple"),
        ),
        {},
        dict(Normed=_buf("FlashDecode_PleNormed")),
        ptr_offset=ple_ptr_offset,
        cols_map=ple_cols,
        stride=10,
    )

    gdn_passes = {
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
    }
    for layer in range(layers):
        layer_ptr_offset = layer * len(cols) * 8
        w_prefix = f"W_blk.{layer}."
        if not attention[layer]:
            emit_indep(
                f"flash_decode_state/layer{layer}/k0",
                f"indep-gdn-conv-kh{k_heads}-vh{v_heads}-s{private_stride}",
                lambda: gdn_conv_prep.__wrapped__(
                    B=1,
                    tokens=1,
                    normalize_round_fp16=False,
                    conv_product_round_fp16=False,
                    weight_dtype="float32",
                    key_heads=k_heads,
                    value_heads=v_heads,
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
                dict(X=_buf("FlashDecode_Qkv"), W=_buf(f"{w_prefix}ssm_conv1d.weight_value")),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            put(
                f"flash_decode_state/layer{layer}/k1",
                *em.emit(
                    f"flash_decode_state/layer{layer}/k1",
                    f"indep-hist-commit-ch{conv_ch}-s{private_stride}",
                    lambda: history_commit(
                        len(cols),
                        col_map["FlashPrivateScratch"],
                        col_map["State_conv"],
                        row_stride=private_stride,
                        channels=conv_ch,
                    ),
                    dict(Pointers=_buf("FlashBatchPointers", layer_ptr_offset)),
                    rows=HEAD_CAP,
                    symbolic=True,
                    raw_prim=False,
                ),
            )
            emit_indep(
                f"flash_decode_state/layer{layer}/k2",
                f"indep-gdn-seq-kh{k_heads}-vh{v_heads}-s{private_stride}",
                lambda: _gdn_sequence(1, in_place=True, key_heads=k_heads, value_heads=v_heads),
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
                dict(
                    G=_buf("FlashDecode_GGate"),
                    Beta=_buf("FlashDecode_Beta"),
                    Out=_buf("FlashDecode_Recurrent"),
                ),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
                pass_configs=gdn_passes,
            )
        else:
            qslot = 0

            def qnxt(layer=layer) -> str:
                nonlocal qslot
                n = f"flash_decode_state/layer{layer}/k{qslot}"
                qslot += 1
                return n

            emit_indep(
                qnxt(),
                f"indep-qsa-prep-mrope-h{q_heads}-c{context}-s{private_stride}",
                lambda: fn.qsa_prepare.__wrapped__(
                    1,
                    context,
                    heads=q_heads,
                    kv_heads=kv_heads,
                    is_neox_style=True,
                    staged=True,
                    mrope=True,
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
                    Coordinates=("private", "MRopePositions"),
                ),
                dict(
                    Query=scratch_offsets["QsaQuery"],
                    KCache=scratch_offsets["StagedK"],
                    VCache=scratch_offsets["StagedV"],
                    Gate=scratch_offsets["QsaGate"],
                ),
                dict(
                    QGate=_buf("FlashDecode_QGate"),
                    Key=_buf("FlashDecode_QsaK"),
                    Value=_buf("FlashDecode_QsaV"),
                    QWeight=_buf(f"{w_prefix}attn_q_norm.weight_value"),
                    KWeight=_buf(f"{w_prefix}attn_k_norm.weight_value"),
                ),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-store-c{context}-s{private_stride}",
                lambda: qsa.kv_store.__wrapped__(1, context),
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
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-q-mrope-c{context}-s{private_stride}",
                lambda: qsa.index_query.__wrapped__(1, context),
                dict(
                    QK=("row", "IndexQK"),
                    Weight=("weight", "iqw"),
                    Position=("private", "Position"),
                    Query=("private", "FlashPrivateScratch"),
                    Coordinates=("private", "MRopePositions"),
                ),
                dict(Query=scratch_offsets["IndexQ"]),
                dict(
                    QK=_buf("FlashDecode_IndexQK"),
                    Weight=_buf(f"{w_prefix}index_q_norm.weight_value"),
                ),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-comp-mrope-c{context}-s{private_stride}",
                lambda: qsa.index_compress.__wrapped__(1, context, mrope=True),
                dict(
                    QK=("row", "IndexQK"),
                    Pending=("private", "State_pending"),
                    Weight=("weight", "ikw"),
                    Position=("private", "Position"),
                    Cache=("private", "State_index"),
                    Coordinates=("private", "MRopePositions"),
                ),
                {},
                dict(
                    QK=_buf("FlashDecode_IndexQK"),
                    Weight=_buf(f"{w_prefix}index_k_norm.weight_value"),
                ),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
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
                dict(QK=_buf("FlashDecode_IndexQK")),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-scores-c{context}-s{private_stride}",
                lambda: qsa.index_scores.__wrapped__(1, context),
                dict(
                    Query=("private", "FlashPrivateScratch"),
                    Cache=("private", "State_index"),
                    Position=("private", "Position"),
                    Scores=("private", "FlashPrivateScratch"),
                ),
                dict(Query=scratch_offsets["IndexQ"], Scores=scratch_offsets["IndexScores"]),
                {},
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            for shift in (24, 16, 8, 0):
                emit_indep(
                    qnxt(),
                    f"indep-idx-hist-c{context}-sh{shift}-s{private_stride}",
                    lambda shift=shift: qsa.radix_histogram.__wrapped__(1, context, shift),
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
                    cols_map=col_map,
                    stride=private_stride,
                )
                emit_indep(
                    qnxt(),
                    f"indep-idx-choose-c{context}-sh{shift}-s{private_stride}",
                    lambda shift=shift: qsa.radix_choose.__wrapped__(1, context, shift),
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
                    cols_map=col_map,
                    stride=private_stride,
                )
            emit_indep(
                qnxt(),
                f"indep-idx-cnt-c{context}-s{private_stride}",
                lambda: qsa.selection_counts.__wrapped__(1, context),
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
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-off-c{context}-s{private_stride}",
                lambda: qsa.selection_offsets.__wrapped__(1, context),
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
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-idx-scat-c{context}-s{private_stride}",
                lambda: qsa.selection_scatter.__wrapped__(1, context),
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
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-attn-h{q_heads}-c{context}-s{private_stride}",
                lambda: qsat.sparse_attention.__wrapped__(
                    1,
                    context,
                    splits=QSA_SPLITS,
                    packed=True,
                    single_buffer=False,
                    heads=q_heads,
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
                cols_map=col_map,
                stride=private_stride,
            )
            emit_indep(
                qnxt(),
                f"indep-qsa-merge-h{q_heads}-s{private_stride}",
                lambda: qsa.sparse_merge.__wrapped__(1, QSA_SPLITS, heads=q_heads),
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
                dict(Output=_buf("FlashDecode_QsaOut")),
                ptr_offset=layer_ptr_offset,
                cols_map=col_map,
                stride=private_stride,
            )
            assert qslot == 19

    package["kernels"] = list(kernels_by_name.values())
    package["dynamic_batch_kernels"] = list(dyn_by_name.values())
    package["plan_kernel_contracts"] = sorted(kernels_by_name)


def attach_vision(args) -> str:
    from kernels.cuda.model import flash_next as fn, qsa
    from kernels.cuda.vision import encoder as ve
    from kernels.cuda.vision.features import overlay
    from orinfer_build.compiler.packet_graph import compile_package, inspect as inspect_packets
    from orinfer_build.tuning.auxiliary_tuning import publish as publish_auxiliary

    started = time.monotonic()
    configure()
    manifest: dict = {}
    data, origin, package = load_model(args.model, plan=manifest)
    meta = data["metadata"]
    if meta.get("vision") is not None:
        raise ValueError("Source model already has a vision encoder attached")

    official_cfg = json.loads((args.checkpoint / "config.json").read_text())
    model_cfg = json.loads((args.model / "config.json").read_text())
    v = official_cfg["vision_config"]
    text = model_cfg["text_config"]
    hidden = int(text["hidden_size"])
    q_heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    context = int(meta["max_context"])
    max_patches = int(args.max_patches)
    max_features = int(args.max_features or context)
    validate_vision(v, hidden)

    contract_doc = json.loads((ROOT / "configs/architecture-contract.json").read_text())
    family_name = "qwen4_35b_a3b" if model_cfg.get("model_type") == "qwen4_moe" else "flash_next"
    expected_vision = contract_doc["families"][family_name]["supported_vision"]
    for key, val in expected_vision.items():
        if v.get(key) != val:
            raise ValueError(f"Unsupported vision_config.{key}: {v.get(key)} != {val}")

    preproc = args.checkpoint / "preprocessor_config.json"
    if not preproc.is_file():
        raise FileNotFoundError(f"Missing {preproc}")

    args.output.mkdir(parents=True, exist_ok=True)
    aot_cache = args.cache / "vision-aot"

    with atomic_model(args.model_output) as staging:
        root = clone_model(args.model, staging, origin)
        shutil.copyfile(preproc, staging / "preprocessor_config.json")

        # Update config.json & config_signature for multimodal
        model_cfg["language_model_only"] = False
        model_cfg["vision_config"] = v
        for key in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ):
            if key in official_cfg:
                model_cfg[key] = official_cfg[key]
        write_json(staging / "config.json", model_cfg)
        package["config_signature"]["vision"] = v
        package["config_signature"]["image_tokens"] = [
            model_cfg["image_token_id"],
            model_cfg["vision_start_token_id"],
            model_cfg["vision_end_token_id"],
        ]

        buffers = {b["name"]: b for b in meta["buffers"]}
        compiler = Compiler(origin, root, args.output, buffers)

        print("Exporting 27-layer ViT weights (exact FP16)...", flush=True)
        vis_params = _export_vision_weights(
            args.checkpoint, staging / "cache/weights", data, package, buffers
        )
        print(f"Exported ViT weights: {vis_params:,} parameters", flush=True)

        # Allocate ViT workspace & sequence buffers
        vh, vf, vout = int(v["hidden_size"]), int(v["intermediate_size"]), int(v["out_hidden_size"])
        for bname, bshape, bdtype in (
            ("VPixels", [max_patches, 1536], "f16"),
            ("VGrid", [2], "i32"),
            ("VLength", [1], "i32"),
            ("VHidden", [max_patches, vh], "f16"),
            ("VNorm", [max_patches, vh], "f16"),
            ("VQKV", [max_patches, 3 * vh], "f16"),
            ("VQ", [max_patches, vh], "f16"),
            ("VK", [max_patches, vh], "f16"),
            ("VV", [max_patches, vh], "f16"),
            ("VAttention", [max_patches, vh], "f16"),
            ("VProjection", [max_patches, vh], "f16"),
            ("VFFN", [max_patches, vf], "f16"),
            ("VMerged", [max_patches // 4, 4 * vh], "f16"),
            ("VOutput", [max_patches // 4, vout], "f16"),
        ):
            _add_buffer(data, package, buffers, bname, bdtype, bshape, "workspace")

        _add_buffer(data, package, buffers, "Features", "f16", [max_features, vout], "sequence")
        _add_buffer(data, package, buffers, "FeatureIndex", "i32", [context], "sequence")
        _add_buffer(data, package, buffers, "MRopePositions", "i32", [context, 3], "sequence")
        if meta.get("mtp") is not None:
            _add_buffer(data, package, buffers, "MtpFeatureIndex", "i32", [context], "sequence")
            meta["mtp"]["feature_index"] = "MtpFeatureIndex"

        # Strip old indirect packet table so packet_graph rebuilds cleanly with MRoPE + overlays
        _strip_packet_table(data, package, buffers)

        em = _VisionEmitter(root, aot_cache)
        kernels_by_name = {k["name"]: k for k in package["kernels"]}
        dyn_by_name = {k["name"]: k for k in package["dynamic_batch_kernels"]}

        def put(name: str, item: dict, dyn: dict | None) -> None:
            kernels_by_name[name] = item
            if dyn is not None:
                dyn_by_name[name] = dyn

        # 1. Emit dynamic 27-layer ViT program (`vision/*`)
        print("Compiling 27-layer ViT kernels...", flush=True)
        grid_side = math.isqrt(int(v["num_position_embeddings"]))
        vheads = int(v["num_heads"])

        def v_emit(
            section: str, slot: int, key: str, build, bindings: dict[str, str], *, divisor: int = 1
        ) -> None:
            name = f"vision/{section}/k{slot}"
            item, dyn = em.emit(
                name,
                f"vit-{key}",
                build,
                {k: _buf(val) for k, val in bindings.items()},
                rows=max_patches // divisor,
                symbolic=True,
                raw_prim=True,
                row_divisor=divisor,
            )
            put(name, item, dyn)

        v_emit(
            "begin",
            0,
            f"patch-{vh}-1536",
            lambda: primitive(ve.linear, vh, 1536, "none", separate_bias=True),
            dict(
                X="VPixels",
                W="Vision_patch_embed_proj_weight",
                Bias="Vision_patch_embed_proj_bias",
                Y="VNorm",
            ),
        )
        v_emit(
            "begin",
            1,
            f"pos-{vh}-{grid_side}-fp32",
            lambda: primitive(ve.position, vh, grid_side, fp32_interpolation=True),
            dict(
                X="VNorm", W="Vision_pos_embed_weight", Grid="VGrid", Length="VLength", Y="VHidden"
            ),
        )
        for i in range(int(v["depth"])):
            sec = f"layer{i}"
            pfx = f"Vision_blocks_{i}_"
            v_emit(
                sec,
                0,
                f"norm-{vh}",
                lambda: primitive(ve.layer_norm, vh),
                dict(X="VHidden", W=f"{pfx}norm1_weight", B=f"{pfx}norm1_bias", Y="VNorm"),
            )
            v_emit(
                sec,
                1,
                f"linear-{3 * vh}-{vh}-none",
                lambda: primitive(ve.linear, 3 * vh, vh, "none"),
                dict(X="VNorm", W=f"{pfx}attn_qkv_weight", Bias=f"{pfx}attn_qkv_bias", Y="VQKV"),
            )
            v_emit(
                sec,
                2,
                f"rope-{vh}-{vheads}",
                lambda: primitive(ve.qkv_rope, vh, vheads),
                dict(X="VQKV", Grid="VGrid", Length="VLength", Q="VQ", K="VK", V="VV"),
            )
            v_emit(
                sec,
                3,
                f"attn-{vh}-{vheads}",
                lambda: primitive(ve.attention, vh, vheads),
                dict(Q="VQ", K="VK", V="VV", Length="VLength", Y="VAttention"),
            )
            v_emit(
                sec,
                4,
                f"linear-{vh}-{vh}-none",
                lambda: primitive(ve.linear, vh, vh, "none"),
                dict(
                    X="VAttention",
                    W=f"{pfx}attn_proj_weight",
                    Bias=f"{pfx}attn_proj_bias",
                    Y="VProjection",
                ),
            )
            v_emit(
                sec,
                5,
                f"add-{vh}",
                lambda: primitive(ve.add, vh),
                dict(X="VProjection", Residual="VHidden", Y="VHidden"),
            )
            v_emit(
                sec,
                6,
                f"norm-{vh}",
                lambda: primitive(ve.layer_norm, vh),
                dict(X="VHidden", W=f"{pfx}norm2_weight", B=f"{pfx}norm2_bias", Y="VNorm"),
            )
            v_emit(
                sec,
                7,
                f"linear-{vf}-{vh}-gelu_tanh",
                lambda: primitive(ve.linear, vf, vh, "gelu_tanh"),
                dict(
                    X="VNorm",
                    W=f"{pfx}mlp_linear_fc1_weight",
                    Bias=f"{pfx}mlp_linear_fc1_bias",
                    Y="VFFN",
                ),
            )
            v_emit(
                sec,
                8,
                f"linear-{vh}-{vf}-none",
                lambda: primitive(ve.linear, vh, vf, "none"),
                dict(
                    X="VFFN",
                    W=f"{pfx}mlp_linear_fc2_weight",
                    Bias=f"{pfx}mlp_linear_fc2_bias",
                    Y="VProjection",
                ),
            )
            v_emit(
                sec,
                9,
                f"add-{vh}",
                lambda: primitive(ve.add, vh),
                dict(X="VProjection", Residual="VHidden", Y="VHidden"),
            )
        v_emit(
            "end",
            0,
            f"norm-{vh}",
            lambda: primitive(ve.layer_norm, vh),
            dict(
                X="VHidden", W="Vision_merger_norm_weight", B="Vision_merger_norm_bias", Y="VNorm"
            ),
        )
        v_emit(
            "end",
            1,
            f"linear-{4 * vh}-{4 * vh}-gelu",
            lambda: primitive(ve.linear, 4 * vh, 4 * vh, "gelu"),
            dict(
                X="VNorm",
                W="Vision_merger_linear_fc1_weight",
                Bias="Vision_merger_linear_fc1_bias",
                Y="VMerged",
            ),
            divisor=4,
        )
        v_emit(
            "end",
            2,
            f"linear-{vout}-{4 * vh}-none",
            lambda: primitive(ve.linear, vout, 4 * vh, "none", output_dtype="float16"),
            dict(
                X="VMerged",
                W="Vision_merger_linear_fc2_weight",
                Bias="Vision_merger_linear_fc2_bias",
                Y="VOutput",
            ),
            divisor=4,
        )

        # 2. Emit visual overlays (`decode/begin/k0`, `prefill_m4096/begin/k0`, `mtp_verify/begin/k0`, `causal_rows/warm/overlay`)
        print("Emitting visual overlays...", flush=True)
        for prog in ("decode", "prefill_m4096"):
            old_k0 = kernels_by_name.pop(f"{prog}/begin/k0")
            old_k0 = dict(old_k0, name=f"{prog}/begin/k1")
            kernels_by_name[old_k0["name"]] = old_k0
            if f"{prog}/begin/k0" in dyn_by_name:
                old_d0 = dyn_by_name.pop(f"{prog}/begin/k0")
                old_d0 = dict(old_d0, name=f"{prog}/begin/k1")
                dyn_by_name[old_d0["name"]] = old_d0
            rows = 1 if prog == "decode" else CHUNK
            sym = prog != "decode"
            emb = "M1_Embedding" if prog == "decode" else f"M{CHUNK}_Embedding"
            put(
                f"{prog}/begin/k0",
                *em.emit(
                    f"{prog}/begin/k0",
                    f"vis-overlay-{rows}-{hidden}-c{context}-f{max_features}-dyn{int(sym)}",
                    lambda rows=rows, sym=sym: overlay.__wrapped__(
                        rows, hidden, context, max_features, dynamic_rows=sym
                    ),
                    dict(
                        Embedding=_buf(emb),
                        Features=_buf("Features"),
                        Index=_buf("FeatureIndex"),
                        Position=_buf("Position"),
                    ),
                    rows=rows,
                    symbolic=sym,
                    raw_prim=not sym,
                ),
            )

        if meta.get("mtp") is not None:
            put(
                "mtp_verify/begin/k0",
                *em.emit(
                    "mtp_verify/begin/k0",
                    f"vis-overlay-8-{hidden}-c{context}-f{max_features}-dyn1",
                    lambda: overlay.__wrapped__(
                        8, hidden, context, max_features, dynamic_rows=True
                    ),
                    dict(
                        Embedding=_buf("M8_Embedding"),
                        Features=_buf("Features"),
                        Index=_buf("FeatureIndex"),
                        Position=_buf("Position"),
                    ),
                    rows=8,
                    symbolic=True,
                ),
            )
            put(
                "causal_rows/warm/overlay",
                *em.emit(
                    "causal_rows/warm/overlay",
                    f"vis-overlay-512-{hidden}-c{context}-f{max_features}-dyn1",
                    lambda: overlay.__wrapped__(
                        512, hidden, context, max_features, dynamic_rows=True
                    ),
                    dict(
                        Embedding=_buf("DraftM512_Embedding"),
                        Features=_buf("Features"),
                        Index=_buf("MtpFeatureIndex"),
                        Position=_buf("MtpPosition"),
                    ),
                    rows=512,
                    symbolic=True,
                ),
            )

        # 3. Upgrade direct QSA prepare & indexer kernels to MRoPE (`Coordinates = MRopePositions`)
        print("Upgrading direct QSA/indexer kernels to MRoPE...", flush=True)
        qsa_prep_roles = {
            "QGate",
            "Key",
            "Value",
            "QWeight",
            "KWeight",
            "Position",
            "Query",
            "KCache",
            "VCache",
            "Gate",
        }
        idx_q_roles = {"QK", "Weight", "Position", "Query"}
        idx_c_roles = {"QK", "Pending", "Weight", "Position", "Cache"}
        mrope_counts = {"qsa_prepare": 0, "index_query": 0, "index_compress": 0}

        for name, old in list(kernels_by_name.items()):
            if name.startswith("flash_decode_state/"):
                continue
            ptrs = compiler.pointers(old)
            roles = set(ptrs)
            dyn_old = dyn_by_name.get(name)
            sym = dyn_old is not None
            rows = (
                dyn_old["capacity"]
                if sym
                else (1 if name.startswith("decode/") else old["grid"][0])
            )
            if roles == qsa_prep_roles:
                bindings = dict(ptrs, Coordinates=_buf("MRopePositions"))
                item, dyn = em.emit(
                    name,
                    f"qsa-prep-mrope-{rows}-h{q_heads}-c{context}-dyn{int(sym)}",
                    lambda rows=rows, sym=sym: fn.qsa_prepare.__wrapped__(
                        rows,
                        context,
                        heads=q_heads,
                        kv_heads=kv_heads,
                        is_neox_style=True,
                        staged=True,
                        mrope=True,
                        dynamic_rows=sym,
                    ),
                    bindings,
                    rows=rows,
                    symbolic=sym,
                    raw_prim=not sym,
                )
                put(name, item, dyn)
                mrope_counts["qsa_prepare"] += 1
            elif roles == idx_q_roles:
                bindings = dict(ptrs, Coordinates=_buf("MRopePositions"))
                item, dyn = em.emit(
                    name,
                    f"idx-q-mrope-{rows}-c{context}-dyn{int(sym)}",
                    lambda rows=rows, sym=sym: qsa.index_query.__wrapped__(
                        rows, context, dynamic_rows=sym
                    ),
                    bindings,
                    rows=rows,
                    symbolic=sym,
                    raw_prim=not sym,
                )
                put(name, item, dyn)
                mrope_counts["index_query"] += 1
            elif roles == idx_c_roles:
                bindings = dict(ptrs, Coordinates=_buf("MRopePositions"))
                item, dyn = em.emit(
                    name,
                    f"idx-comp-mrope-{rows}-c{context}-dyn{int(sym)}",
                    lambda rows=rows, sym=sym: qsa.index_compress.__wrapped__(
                        rows, context, mrope=True, dynamic_rows=sym
                    ),
                    bindings,
                    rows=rows,
                    symbolic=sym,
                    raw_prim=not sym,
                )
                put(name, item, dyn)
                mrope_counts["index_compress"] += 1
        print("MRoPE upgraded:", mrope_counts, flush=True)
        if min(mrope_counts.values()) == 0:
            raise ValueError(f"Expected non-zero MRoPE upgrades, got {mrope_counts}")

        package["kernels"] = list(kernels_by_name.values())
        package["dynamic_batch_kernels"] = list(dyn_by_name.values())
        package["plan_kernel_contracts"] = sorted(kernels_by_name)

        # 4. Rebuild flash_decode_state & packet I/O with MRopePositions + vision overlay
        print("Rebuilding flash_decode_state & packet I/O with MRoPE + vision...", flush=True)
        _rebuild_flash_decode_private_with_mrope(em, data, package, buffers, text, max_features)

        # 5. Populate metadata.vision
        meta["vision"] = dict(
            dtype="f16",
            hidden=vout,
            patch_size=int(v["patch_size"]),
            temporal_patch_size=int(v["temporal_patch_size"]),
            merge_size=int(v["spatial_merge_size"]),
            max_patches=max_patches,
            max_features=max_features,
            pixels="VPixels",
            grid="VGrid",
            length="VLength",
            output="VOutput",
            features="Features",
            feature_index="FeatureIndex",
            mrope_positions="MRopePositions",
            plans=[dict(patches=max_patches, min_patches=4, program="vision")],
            image_token_id=int(model_cfg["image_token_id"]),
            vision_start_token_id=int(model_cfg["vision_start_token_id"]),
            vision_end_token_id=int(model_cfg["vision_end_token_id"]),
        )
        if "vision" not in meta.get("weight_scope", ""):
            meta["weight_scope"] += "; original 27-layer ViT in FP16 with MRoPE"

        # 6. Write provisional package so plan-model gives us the multimodal manifest for aux + packet_graph
        provisional = compact_package(root, package, staging / "cache/packages")
        data["execution_package"] = provisional
        write_json(staging / "cache/model.json", data)
        pin_assets(staging)

        engine = ROOT / "target/release/orinfer"
        if not engine.is_file():
            engine = ROOT / "target/debug/orinfer"
        plan_cmd = subprocess.run(
            [str(engine), "plan-model", str(staging)],
            capture_output=True,
            text=True,
            check=False,
        )
        if plan_cmd.returncode != 0:
            raise RuntimeError(f"orinfer plan-model (pre-packet) failed:\n{plan_cmd.stderr}")
        new_manifest = json.loads(plan_cmd.stdout)["manifest"]

        # Re-apply QSA auxiliary fusion on the rebuilt flash_decode_state & rebuild packet_graph
        print("Re-applying QSA auxiliary fusion and indirect packet graph...", flush=True)
        compiler2 = Compiler(root, root, args.output, buffers)
        publish_auxiliary(
            data, package, new_manifest, compiler2, args.output / "auxiliary", ("qsa",)
        )
        packet_layout = inspect_packets(staging)
        compile_package(
            data,
            package,
            new_manifest,
            root,
            root,
            args.output / "packets",
            args.cache / "packets",
            packet_layout,
        )

        # Clean old provisional package dir, compact final package, re-pin, and validate
        for old_pkg in (staging / "cache/packages").iterdir():
            if old_pkg.is_dir() and old_pkg != root:
                shutil.rmtree(old_pkg)
        digest = compact_package(root, package, staging / "cache/packages")
        shutil.rmtree(root)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
        pin_assets(staging)

        final_plan = subprocess.run(
            [str(engine), "plan-model", str(staging)],
            capture_output=True,
            text=True,
            check=False,
        )
        if final_plan.returncode != 0:
            raise RuntimeError(f"orinfer plan-model (final) failed:\n{final_plan.stderr}")
        rep = json.loads(final_plan.stdout)["manifest"]
        print(
            f"plan-model OK: {len(rep['programs'])} programs, {len(rep['kernels'])} kernels, "
            f"vision={rep['vision']['plans']}, package={digest[:12]}...",
            flush=True,
        )

    elapsed = time.monotonic() - started
    write_json(
        args.output / "vision-result.json",
        dict(
            complete=True,
            model=str(args.model_output),
            execution_package=digest,
            vision_parameters=vis_params,
            seconds=elapsed,
        ),
    )
    print(f"COMPLETE {digest} ({elapsed:.1f}s)", flush=True)
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Existing sealed Schema 2 model")
    p.add_argument("--checkpoint", type=Path, required=True, help="Official BF16 HF checkpoint dir")
    p.add_argument("--model-output", type=Path, required=True, help="Output multimodal model dir")
    p.add_argument("--output", type=Path, required=True, help="Build log/working directory")
    p.add_argument("--cache", type=Path, default=work_path("cache", "build", "flash-next"))
    p.add_argument("--max-patches", type=int, default=PATCHES)
    p.add_argument("--max-features", type=int, default=0, help="0 uses model max_context")
    args = p.parse_args()
    if args.model.resolve() == args.model_output.resolve():
        p.error("model-output must differ from input model")
    attach_vision(args)


if __name__ == "__main__":
    main()
