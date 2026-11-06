"""Count the operations a model really executes, from ONNX Runtime's profiler.

ORT's profile records every executed node with its real input/output shapes, so the
count follows the actual run (dynamic shapes, key-value-cached decoder steps, If
branches) rather than a formula. Profile with graph optimisation disabled so the nodes
are the model's own (fusion could hide attention/GEMM shapes).

    1 MAC = 1 multiply + 1 add = 2 OPs;  GOPs = 2 * MACs / 1e9.

Counted: Conv / ConvInteger, MatMul / MatMulInteger, Gemm. Not counted: element-wise ops,
softmax, normalisation, resize etc. (a few % of the total for conv/transformer nets, and
the usual convention for "GOPs"/"GFLOPs"). `Einsum` cannot be counted from a profile
(equation not recorded); it is reported in `uncounted` so you can see if it matters.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CONV = {"Conv", "ConvInteger", "FusedConv", "NhwcConv", "NhwcFusedConv"}
MATMUL = {"MatMul", "MatMulInteger", "FusedMatMul", "MatMulIntegerToFloat"}
GEMM = {"Gemm", "FusedGemm"}
UNCOUNTABLE = {"Einsum", "Attention", "MultiHeadAttention", "GroupQueryAttention"}


@dataclass
class OpCount:
    macs: int = 0
    by_op: Counter = field(default_factory=Counter)        # op type -> MACs
    nodes: Counter = field(default_factory=Counter)        # op type -> executions counted
    uncounted: Counter = field(default_factory=Counter)    # op types we could not count

    @property
    def gops(self) -> float:
        return 2 * self.macs / 1e9

    def __iadd__(self, o: "OpCount"):
        self.macs += o.macs
        self.by_op += o.by_op
        self.nodes += o.nodes
        self.uncounted += o.uncounted
        return self


def _shape(entry) -> list[int]:
    """{'float': [1, 3, 384, 640]} -> [1, 3, 384, 640]"""
    return list(next(iter(entry.values()))) if entry else []


def node_macs(op: str, ins: list[list[int]], outs: list[list[int]]) -> int | None:
    """MACs for one executed node, or None if this op/shape isn't countable."""
    if not outs or not outs[0]:
        return None
    out = outs[0]
    if op in CONV:
        if len(ins) < 2 or len(ins[1]) < 3:
            return None
        w = ins[1]                                       # [Cout, Cin/groups, *kernel]
        return math.prod(out) * w[1] * math.prod(w[2:])
    if op in MATMUL or op in GEMM:
        if not ins or not ins[0]:
            return None
        return math.prod(out) * ins[0][-1]               # contraction dim = last dim of A
    return None


def count_profile(path: str | os.PathLike) -> OpCount:
    oc = OpCount()
    for e in json.load(open(path)):
        if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
            continue
        a = e.get("args", {})
        op = a.get("op_name", "")
        ins = [_shape(x) for x in a.get("input_type_shape", [])]
        outs = [_shape(x) for x in a.get("output_type_shape", [])]
        m = node_macs(op, ins, outs)
        if m is not None:
            oc.macs += m
            oc.by_op[op] += m
            oc.nodes[op] += 1
        elif op in UNCOUNTABLE:
            oc.uncounted[op] += 1
    return oc


def profiling_options(threads: int = 1, out_dir: str | os.PathLike | None = None, tag: str = "ort"):
    """SessionOptions for a profiling pass (no graph optimisation, profile file in out_dir)."""
    import onnxruntime as ort
    out_dir = Path(out_dir or tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = str(out_dir / f"{tag}_profile")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return so


def finish(sessions) -> OpCount:
    """End profiling on the given sessions, sum their op counts, delete the profile files."""
    total = OpCount()
    for s in sessions:
        p = s.end_profiling()
        try:
            total += count_profile(p)
        finally:
            try:
                os.remove(p)
            except OSError:
                pass
    return total
