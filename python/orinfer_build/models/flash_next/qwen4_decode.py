"""Geometry-driven decode row specializations and HC/MoE fusions for Flash/Qwen4.

Specializes small-batch ``flash_decode`` and ``draft_rows`` operators across rows
1..31 (single-stream decode, MTP verification 2..4, and concurrent decode batches)
using fast SM87 DP4A/vec4/Tensor-Core tiles and fused HC/MoE kernels.
"""

from __future__ import annotations

import argparse
from functools import partial
from itertools import pairwise
import math
from pathlib import Path
import shutil
import subprocess
import time

from orinfer_build.common.files import write_json
from orinfer_build.common.paths import ROOT
from orinfer_build.compiler.cuda.common import configure
from orinfer_build.compiler.host_compiler import Compiler
from orinfer_build.packaging.compact import compact_package
from orinfer_build.packaging.publication import atomic_model, clone_model, load_model


def publish(
    package: dict, manifest: dict, compiler: Compiler, *, data: dict | None = None
) -> list[str]:
    from kernels.cuda.model.hyperconnection import (
        bf16_projection_small,
        hc_combine_norm,
        hc_combine_norm_fast_4m,
        hc_down_finish,
        hc_down_partial,
        hc_injection_fast,
        hc_up_mix,
        moe_combine_hc_norm_4m,
        moe_combine_vec4,
        shexp_gate_fast,
    )
    from kernels.cuda.model.int8_projection import int8_projection, int8_small_projection
    from kernels.cuda.model.q4_projection import q4_decode, q4_dp4a_vec4

    text = package["config_signature"]["text"]
    hidden = int(text["hidden_size"])
    streams = int(text["hc_count"])
    hc_width = hidden * streams
    rank = int(text["hc_lowrank"])
    experts = int(text["num_experts"])
    top_k = int(text["num_experts_per_tok"])
    vocab = int(text["vocab_size"])
    layers = int(text["num_hidden_layers"])
    ple_layers = {int(i) - 1 for i in text.get("ple_layer_ids", [])}

    kernels = {k["name"]: k for k in package["kernels"]}
    launches = {d["name"]: d for d in package["dynamic_batch_kernels"]}
    added: dict[str, dict] = {}
    retired: set[str] = set()

    next_op: dict[str, str] = {}
    prev_op: dict[str, str] = {}
    for pname, ops in manifest["programs"].items():
        if pname.startswith(("flash_decode/", "draft_rows/")):
            knames = [op["name"] for op in ops if op["kind"] == "kernel"]
            for a, b in pairwise(knames):
                next_op[a] = b
                prev_op[b] = a

    def retire_overlap(base_name: str, lo: int, hi: int) -> None:
        for prefix in (f"{base_name}/rows/", f"{base_name}/skip/", f"{base_name}/choice/"):
            for kname in list(kernels.keys()) + list(added.keys()):
                if kname.startswith(prefix):
                    rng = kname[len(prefix) :].split("/", 1)[0]
                    a, b = map(int, rng.split("-"))
                    if a <= hi and b >= lo:
                        retired.add(kname)
                        added.pop(kname, None)
                        if kname not in kernels:
                            launches.pop(kname, None)

    def add_choice(
        old: dict,
        suffix: str,
        build,
        key: str,
        *,
        pointers: dict | None = None,
        rows: int | None = None,
        symbolic: bool = True,
        multiplier: int = 1,
        pass_configs: dict | None = None,
    ) -> None:
        lo, hi = map(int, suffix.split("-"))
        retire_overlap(old["name"], lo, hi)
        name = f"{old['name']}/rows/{suffix}"
        capacity = launches[old["name"]]["capacity"]
        bindings = compiler.pointers(old) if pointers is None else pointers
        item, launch = compiler.emit(
            old,
            name,
            bindings,
            capacity if rows is None else rows,
            build=build,
            key=key,
            symbolic=symbolic,
            multiplier=multiplier,
            pass_configs=pass_configs,
        )
        if not symbolic:
            launch["capacity"] = capacity
        added[name] = item
        launches[name] = launch

    def add_skip(old: dict, suffix: str) -> None:
        lo, hi = map(int, suffix.split("-"))
        retire_overlap(old["name"], lo, hi)
        sk = f"{old['name']}/skip/{suffix}"
        added[sk] = dict(old, name=sk)
        launches[sk] = dict(launches[old["name"]], name=sk)

    counts = {
        "hc_inject": 0,
        "hc_down": 0,
        "hc_up_mix": 0,
        "shexp_gate": 0,
        "bf16_small": 0,
        "q4_pre": 0,
        "q4_head": 0,
        "w8_small": 0,
        "hc_combine_norm": 0,
        "moe_hc_norm": 0,
        "moe_vec4": 0,
    }

    for name, old in list(kernels.items()):
        is_flash = name.startswith("flash_decode/")
        is_draft = name.startswith("draft_rows/")
        if not (is_flash or is_draft) or any(
            tok in name for tok in ("/rows/", "/skip/", "/choice/")
        ):
            continue
        if name not in launches:
            continue
        capacity = launches[name]["capacity"]
        pointers = compiler.pointers(old)
        roles = set(pointers)

        # 1. Fast vectorized HC injection (streams x hc_width BF16), HC down/up-mix, & shared-expert gate
        if roles == {"A", "W", "C"} and (is_flash or is_draft):
            w = compiler.buffers[pointers["W"]["name"]]
            if w["dtype"] == "bf16" and w["shape"] == [streams, hc_width] and hc_width % 1024 == 0:
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(
                        hc_injection_fast.__wrapped__,
                        capacity,
                        hc_width,
                        outputs=streams,
                        dynamic_rows=True,
                    ),
                    f"q4d-hc-inject-{hc_width}-s{streams}-{capacity}",
                    pointers={"A": pointers["A"], "Weight": pointers["W"], "Output": pointers["C"]},
                )
                counts["hc_inject"] += 1
                continue
            # HC down (rank x hc_width) + next hc_silu -> split-K hc_down_partial/bf16_small + hc_down_finish
            if w["dtype"] == "bf16" and w["shape"] == [rank, hc_width] and hc_width % (64 * 4) == 0:
                silu_name = next_op.get(name)
                silu_k = kernels.get(silu_name) if silu_name else None
                partials_name = "DraftRows_HcPartials" if is_draft else "FlashDecode_HcPartials"
                if silu_k and silu_name in launches and partials_name in compiler.buffers:
                    ps = compiler.pointers(silu_k)
                    if set(ps) == {"Down", "Activated"} and ps["Down"] == pointers["C"]:
                        partials = dict(kind="buffer", name=partials_name)
                        a_buf = compiler.buffers[pointers["A"]["name"]]
                        can_pad = (
                            capacity % 8 == 0
                            and math.prod(a_buf["shape"]) >= capacity * hc_width
                            and a_buf["dtype"] == "f16"
                        )
                        for r in (1, 2, 3, 4):
                            add_choice(
                                old,
                                f"{r}-{r}",
                                partial(
                                    hc_down_partial.__wrapped__,
                                    r,
                                    rank,
                                    hc_width,
                                    4,
                                    dynamic_rows=False,
                                ),
                                f"q4d-hc-down-part-r{r}-n{rank}-k{hc_width}",
                                pointers={
                                    "A": pointers["A"],
                                    "W": pointers["W"],
                                    "Partials": partials,
                                },
                                rows=r,
                                symbolic=False,
                            )
                            add_choice(
                                silu_k,
                                f"{r}-{r}",
                                partial(
                                    hc_down_finish.__wrapped__,
                                    r,
                                    rank,
                                    4,
                                    streams,
                                    dynamic_rows=False,
                                ),
                                f"q4d-hc-down-fin-r{r}-n{rank}-s{streams}",
                                pointers={"Partials": partials, "Out": ps["Activated"]},
                                rows=r,
                                symbolic=False,
                            )
                        for suf, bm, bn, bk, st, th in (
                            ("5-8", 8, 32, 128, 4, 64),
                            ("9-16", 16, 32, 128, 4, 64),
                            ("17-32", 32, 32, 128, 4, 64),
                        ):
                            pad_ok = can_pad and (capacity % bm == 0)
                            add_choice(
                                old,
                                suf,
                                partial(
                                    bf16_projection_small.__wrapped__,
                                    capacity,
                                    rank,
                                    hc_width,
                                    splits=4,
                                    block_m=bm,
                                    block_n=bn,
                                    block_k=bk,
                                    stages=st,
                                    threads=th,
                                    dynamic_rows=True,
                                    padded_inputs=pad_ok,
                                ),
                                f"q4d-hc-down-s4-m{bm}-n{bn}-k{bk}-p{int(pad_ok)}-n{rank}-k{hc_width}-{capacity}",
                                pointers={
                                    "A": pointers["A"],
                                    "Weight": pointers["W"],
                                    "Output": partials,
                                },
                            )
                        if capacity > 32:
                            add_choice(
                                old,
                                f"33-{capacity}",
                                partial(
                                    bf16_projection_small.__wrapped__,
                                    capacity,
                                    rank,
                                    hc_width,
                                    splits=4,
                                    block_m=64,
                                    block_n=64,
                                    block_k=64,
                                    stages=2,
                                    threads=128,
                                    dynamic_rows=True,
                                    padded_inputs=can_pad and (capacity % 64 == 0),
                                ),
                                f"q4d-hc-down-s4-m64-n64-k64-n{rank}-k{hc_width}-{capacity}",
                                pointers={
                                    "A": pointers["A"],
                                    "Weight": pointers["W"],
                                    "Output": partials,
                                },
                            )
                        add_choice(
                            silu_k,
                            f"5-{capacity}",
                            partial(
                                hc_down_finish.__wrapped__,
                                capacity,
                                rank,
                                4,
                                streams,
                                dynamic_rows=True,
                            ),
                            f"q4d-hc-down-fin-dyn-n{rank}-s{streams}-{capacity}",
                            pointers={"Partials": partials, "Out": ps["Activated"]},
                        )
                        counts["hc_down"] += 1
                        continue
            # HC up (hc_width x rank) + next hc_mix -> fused hc_up_mix + skip hc_mix
            if w["dtype"] == "bf16" and w["shape"] == [hc_width, rank]:
                mix_name = next_op.get(name)
                mix_k = kernels.get(mix_name) if mix_name else None
                if mix_k and mix_name in launches:
                    pm = compiler.pointers(mix_k)
                    if set(pm) == {"Normed", "Up", "Mixed"} and pm["Up"] == pointers["C"]:
                        up_ptr = {
                            "A": pointers["A"],
                            "W": pointers["W"],
                            "Normed": pm["Normed"],
                            "Out": pm["Mixed"],
                        }
                        for r in (1, 2, 3, 4):
                            add_choice(
                                old,
                                f"{r}-{r}",
                                partial(
                                    hc_up_mix.__wrapped__,
                                    r,
                                    hidden,
                                    rank,
                                    streams=streams,
                                    dynamic_rows=False,
                                ),
                                f"q4d-hc-up-mix-r{r}-h{hidden}-r{rank}",
                                pointers=up_ptr,
                                rows=r,
                                symbolic=False,
                            )
                        add_choice(
                            old,
                            "5-32",
                            partial(
                                hc_up_mix.__wrapped__,
                                capacity,
                                hidden,
                                rank,
                                streams=streams,
                                dynamic_rows=True,
                                block_m=16,
                            ),
                            f"q4d-hc-up-mix-m16-h{hidden}-r{rank}-{capacity}",
                            pointers=up_ptr,
                        )
                        if capacity > 32:
                            add_choice(
                                old,
                                f"33-{capacity}",
                                partial(
                                    hc_up_mix.__wrapped__,
                                    capacity,
                                    hidden,
                                    rank,
                                    streams=streams,
                                    dynamic_rows=True,
                                    block_m=64,
                                ),
                                f"q4d-hc-up-mix-m64-h{hidden}-r{rank}-{capacity}",
                                pointers=up_ptr,
                            )
                        add_skip(mix_k, f"1-{capacity}")
                        counts["hc_up_mix"] += 1
                        continue
            if w["dtype"] == "bf16" and w["shape"] == [1, hidden] and hidden % 512 == 0:
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(shexp_gate_fast.__wrapped__, capacity, hidden, dynamic_rows=True),
                    f"q4d-shexp-gate-{hidden}-{capacity}",
                    pointers={"A": pointers["A"], "Weight": pointers["W"], "Output": pointers["C"]},
                )
                counts["shexp_gate"] += 1
                continue

        if roles == {"A", "Weight", "Output"} and (
            name.startswith("flash_decode/layer") or is_draft
        ):
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if (
                w["dtype"] == "bf16"
                and w["shape"] == [1, hidden]
                and out["dtype"] == "f16"
                and hidden % 512 == 0
            ):
                add_choice(
                    old,
                    f"1-{capacity}",
                    partial(shexp_gate_fast.__wrapped__, capacity, hidden, dynamic_rows=True),
                    f"q4d-shexp-gate-{hidden}-{capacity}",
                    pointers=pointers,
                )
                counts["shexp_gate"] += 1
                continue
            # MoE router BF16 projection (experts x hidden -> f32)
            if w["dtype"] == "bf16" and w["shape"] == [experts, hidden] and out["dtype"] == "f32":
                a_buf = compiler.buffers[pointers["A"]["name"]]
                can_pad = (
                    capacity % 8 == 0
                    and math.prod(a_buf["shape"]) >= capacity * hidden
                    and a_buf["dtype"] == "f16"
                )
                add_choice(
                    old,
                    "1-32",
                    partial(
                        bf16_projection_small.__wrapped__,
                        capacity,
                        experts,
                        hidden,
                        splits=1,
                        block_m=8,
                        block_n=32,
                        block_k=128,
                        stages=4,
                        threads=64,
                        dynamic_rows=True,
                        padded_inputs=can_pad,
                    ),
                    f"q4d-router-e{experts}-h{hidden}-m8-p{int(can_pad)}-{capacity}",
                )
                if capacity > 32:
                    add_choice(
                        old,
                        f"33-{capacity}",
                        partial(
                            bf16_projection_small.__wrapped__,
                            capacity,
                            experts,
                            hidden,
                            splits=1,
                            block_m=64,
                            block_n=64,
                            block_k=64,
                            stages=2,
                            threads=128,
                            dynamic_rows=True,
                            padded_inputs=True,
                        ),
                        f"q4d-router-e{experts}-h{hidden}-m64-{capacity}",
                    )
                counts["bf16_small"] += 1
                continue

        # 2. Q4 projections (pre QKV/Z/Q in f16 + LM head in f32)
        if roles == {"A", "W", "S", "AS", "Out"}:
            w = compiler.buffers[pointers["W"]["name"]]
            out = compiler.buffers[pointers["Out"]["name"]]
            if w["dtype"] == "u16" and len(w["shape"]) == 2 and w["shape"][1] * 4 == hidden:
                n_dim = w["shape"][0]
                out_dtype = "float32" if out["dtype"] == "f32" else "float16"
                is_head = n_dim == vocab and out_dtype == "float32"
                # 1-1..4-4: vectorized DP4A vec4 (huge win for single decode & MTP verification 2..4)
                for r in (1, 2, 3, 4):
                    add_choice(
                        old,
                        f"{r}-{r}",
                        partial(
                            q4_dp4a_vec4.__wrapped__,
                            r,
                            n_dim,
                            hidden,
                            block_m=r,
                            block_n=16,
                            output_dtype=out_dtype,
                            dynamic_rows=False,
                        ),
                        f"q4d-q4-vec4-r{r}-n{n_dim}-k{hidden}-{out_dtype}",
                        rows=r,
                        symbolic=False,
                        pass_configs={"tl.disable_thread_storage_sync": True},
                    )
                # 5..31: Tensor-Core Q4 decode tiles
                tc_specs = (
                    (("5-8", 8, 32, 2), ("9-15", 16, 64, 1), ("16-31", 32, 32, 1))
                    if is_head
                    else (("5-8", 8, 32, 1), ("9-15", 16, 32, 1), ("16-31", 32, 64, 1))
                )
                for suf, bm, bn, st in tc_specs:
                    add_choice(
                        old,
                        suf,
                        partial(
                            q4_decode,
                            capacity,
                            n_dim,
                            hidden,
                            algorithm="tensor_core",
                            block_m=bm,
                            block_n=bn,
                            block_k=256,
                            stages=st,
                            output_dtype=out_dtype,
                            dynamic_rows=True,
                        ),
                        f"q4d-q4-tc-m{bm}-n{bn}-k256-s{st}-n{n_dim}-k{hidden}-{out_dtype}-{capacity}",
                    )
                counts["q4_head" if is_head else "q4_pre"] += 1
                continue

        # 3. Small-row W8 projections (rows 1..4 DP4A, 5..16 TC BM=16)
        if roles == {"A", "Weight", "WeightScale", "TokenScale", "Output"}:
            w = compiler.buffers[pointers["Weight"]["name"]]
            out = compiler.buffers[pointers["Output"]["name"]]
            if w["dtype"] == "i8" and len(w["shape"]) == 2 and out["dtype"] == "f16":
                n_dim, k_dim = w["shape"]
                if k_dim % 128 == 0:
                    bn_small = 4 if n_dim <= 64 else (8 if n_dim <= 512 else 16)
                    for r in (1, 2, 3, 4):
                        add_choice(
                            old,
                            f"{r}-{r}",
                            partial(
                                int8_small_projection.__wrapped__,
                                r,
                                n_dim,
                                k_dim,
                                output_dtype="float16",
                                dynamic_rows=False,
                                block_m=r,
                                block_n=bn_small,
                            ),
                            f"q4d-w8-dp4a-r{r}-n{n_dim}-k{k_dim}-bn{bn_small}",
                            rows=r,
                            symbolic=False,
                        )
                    add_choice(
                        old,
                        "5-16",
                        partial(
                            int8_projection.__wrapped__,
                            capacity,
                            n_dim,
                            k_dim,
                            output_dtype="float16",
                            block_m=16,
                            block_n=64,
                            block_k=64,
                            dynamic_rows=True,
                        ),
                        f"q4d-w8-tc-m16-n64-k64-n{n_dim}-k{k_dim}-{capacity}",
                    )
                    counts["w8_small"] += 1
                    continue

    # 4. Dynamic HC combine + norm & cross-layer MoE combine + HC combine + norm fusions
    def is_combine_norm(first_name: str, second_name: str) -> bool:
        c_k, n_k = kernels.get(first_name), kernels.get(second_name)
        if not c_k or not n_k or first_name not in launches or second_name not in launches:
            return False
        pc, pn = compiler.pointers(c_k), compiler.pointers(n_k)
        return (
            set(pc) == {"Block", "Inject", "Output", "Residual"}
            and set(pn) == {"Normed", "Residual", "Weight"}
            and pc["Output"] == pn["Residual"]
            and pc["Residual"] == pn["Residual"]
            and compiler.buffers[pn["Weight"]["name"]]["shape"] == [streams, hidden]
        )

    if hidden % 256 == 0 and streams == 4:
        # 4a. Intra-layer post pairs: hc_combine + hc_norm -> hc_combine_norm_fast_4m
        for layer in range(layers):
            ops = [
                op["name"]
                for op in manifest["programs"].get(f"flash_decode/layer{layer}/post", [])
                if op["kind"] == "kernel"
            ]
            for a, b in pairwise(ops):
                if is_combine_norm(a, b):
                    c_k, n_k = kernels[a], kernels[b]
                    cap = launches[a]["capacity"]
                    pc, pn = compiler.pointers(c_k), compiler.pointers(n_k)
                    fused_ptr = {
                        "Block": pc["Block"],
                        "Residual": pc["Residual"],
                        "Inject": pc["Inject"],
                        "Weight": pn["Weight"],
                        "Output": pc["Output"],
                        "Normed": pn["Normed"],
                    }
                    add_choice(
                        c_k,
                        f"1-{cap}",
                        partial(
                            hc_combine_norm_fast_4m.__wrapped__,
                            cap,
                            hidden,
                            streams=streams,
                            dynamic_rows=True,
                        ),
                        f"q4d-hc-combine-norm-4m-h{hidden}-s{streams}-{cap}",
                        pointers=fused_ptr,
                    )
                    add_skip(n_k, f"1-{cap}")
                    counts["hc_combine_norm"] += 1

        # 4b. Cross-layer MoE combine + hc_combine + next-layer hc_norm -> moe_combine_hc_norm_4m
        for layer in range(layers - 1):
            if (layer + 1) in ple_layers:
                continue
            post_ops = [
                op["name"]
                for op in manifest["programs"].get(f"flash_decode/layer{layer}/post", [])
                if op["kind"] == "kernel"
            ]
            next_pre = [
                op["name"]
                for op in manifest["programs"].get(f"flash_decode/layer{layer + 1}/pre", [])
                if op["kind"] == "kernel"
            ]
            if len(post_ops) < 2 or not next_pre:
                continue
            moe_name, comb_name, norm_name = post_ops[-2], post_ops[-1], next_pre[0]
            if not is_combine_norm(comb_name, norm_name):
                continue
            m_k, c_k, n_k = kernels[moe_name], kernels[comb_name], kernels[norm_name]
            pm, pc, pn = compiler.pointers(m_k), compiler.pointers(c_k), compiler.pointers(n_k)
            if (
                set(pm) == {"Expert", "SlotMap", "Prob", "Shared", "SharedGate", "Output"}
                and pm["Output"] == pc["Block"]
            ):
                cap = launches[moe_name]["capacity"]
                fused_ptr = {
                    "Expert": pm["Expert"],
                    "SlotMap": pm["SlotMap"],
                    "Prob": pm["Prob"],
                    "Shared": pm["Shared"],
                    "SharedGate": pm["SharedGate"],
                    "Residual": pc["Residual"],
                    "Inject": pc["Inject"],
                    "Weight": pn["Weight"],
                    "Output": pc["Output"],
                    "Normed": pn["Normed"],
                }
                add_choice(
                    m_k,
                    f"1-{cap}",
                    partial(
                        moe_combine_hc_norm_4m.__wrapped__,
                        cap,
                        hidden,
                        top_k,
                        streams=streams,
                        dynamic_rows=True,
                    ),
                    f"q4d-moe-hc-norm-4m-h{hidden}-k{top_k}-s{streams}-{cap}",
                    pointers=fused_ptr,
                )
                add_skip(c_k, f"1-{cap}")
                add_skip(n_k, f"1-{cap}")
                counts["moe_hc_norm"] += 1

        # 4c. Remaining unfused moe_combine (layer 0 before PLE, last layer, draft_rows) -> moe_combine_vec4
        for pname, ops in manifest["programs"].items():
            if (
                not (pname.startswith("flash_decode/layer") and pname.endswith("/post"))
                and pname != "draft_rows/post"
            ):
                continue
            knames = [op["name"] for op in ops if op["kind"] == "kernel"]
            for kname in knames:
                if f"{kname}/rows/1-{launches.get(kname, {}).get('capacity', 0)}" in added:
                    continue
                old = kernels.get(kname)
                if not old or kname not in launches:
                    continue
                pm = compiler.pointers(old)
                if set(pm) == {"Expert", "SlotMap", "Prob", "Shared", "SharedGate", "Output"}:
                    cap = launches[kname]["capacity"]
                    add_choice(
                        old,
                        f"1-{cap}",
                        partial(
                            moe_combine_vec4.__wrapped__,
                            cap,
                            hidden,
                            top_k,
                            dynamic_rows=True,
                        ),
                        f"q4d-moe-vec4-h{hidden}-k{top_k}-{cap}",
                        pointers=pm,
                    )
                    counts["moe_vec4"] += 1

        # 4d. draft_rows/post intra-layer hc_combine + hc_norm -> hc_combine_norm
        dops = [
            op["name"]
            for op in manifest["programs"].get("draft_rows/post", [])
            if op["kind"] == "kernel"
        ]
        for a, b in pairwise(dops):
            if is_combine_norm(a, b):
                c_k, n_k = kernels[a], kernels[b]
                cap = launches[a]["capacity"]
                pc, pn = compiler.pointers(c_k), compiler.pointers(n_k)
                fused_ptr = {
                    "Block": pc["Block"],
                    "Residual": pc["Residual"],
                    "Inject": pc["Inject"],
                    "Weight": pn["Weight"],
                    "Output": pc["Output"],
                    "Normed": pn["Normed"],
                }
                add_choice(
                    c_k,
                    f"1-{cap}",
                    partial(
                        hc_combine_norm.__wrapped__,
                        cap,
                        hidden,
                        streams=streams,
                        dtype="float16",
                        dynamic_rows=True,
                    ),
                    f"q4d-draft-hc-combine-norm-h{hidden}-s{streams}-{cap}",
                    pointers=fused_ptr,
                )
                add_skip(n_k, f"1-{cap}")
                counts["hc_combine_norm"] += 1

    print("Qwen4 decode specializations:", counts, flush=True)
    for dead in retired:
        kernels.pop(dead, None)
        launches.pop(dead, None)
    kernels.update(added)
    package["kernels"] = list(kernels.values())
    package["dynamic_batch_kernels"] = list(launches.values())
    package["plan_kernel_contracts"] = sorted(kernels)
    return sorted(added)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--model-output", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.model.resolve() == args.model_output.resolve():
        p.error("model-output must differ from input model")
    started = time.monotonic()
    configure()
    manifest: dict = {}
    data, origin, package = load_model(args.model, plan=manifest)
    buffers = {b["name"]: b for b in data["metadata"]["buffers"]}
    args.output.mkdir(parents=True, exist_ok=True)
    with atomic_model(args.model_output) as staging:
        root = clone_model(args.model, staging, origin)
        compiler = Compiler(origin, root, args.output, buffers)
        bindings = publish(package, manifest, compiler, data=data)
        digest = compact_package(root, package, staging / "cache/packages")
        shutil.rmtree(root)
        data["execution_package"] = digest
        write_json(staging / "cache/model.json", data)
        engine = ROOT / "target/release/orinfer"
        if not engine.is_file():
            engine = ROOT / "target/debug/orinfer"
        res = subprocess.run(
            [str(engine), "plan-model", str(staging)], capture_output=True, text=True, check=False
        )
        if res.returncode != 0:
            raise RuntimeError(f"orinfer plan-model failed:\n{res.stderr}")
    elapsed = time.monotonic() - started
    write_json(
        args.output / "results.json",
        dict(complete=True, execution_package=digest, bindings=len(bindings), seconds=elapsed),
    )
    print(f"COMPLETE {digest} ({len(bindings)} bindings in {elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
