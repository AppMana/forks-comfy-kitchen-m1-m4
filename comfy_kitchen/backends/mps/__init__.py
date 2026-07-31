"""MPS backend: int8 / ConvRot kernels for Apple-silicon GPUs (M1-M4).

Implements the int8 path that has no torch-MPS support upstream
(``aten::_int_mm`` is unimplemented on MPS, so eager falls back to a ~25x
slower CPU path). Kernels are compiled at first use through MLX's
``mx.fast.metal_kernel``; results were certified bit-exact against an int64
reference on adversarial inputs (all-max/min, alternating-sign,
cancellation-heavy) for every dispatch route.

Numerical basis (measured on M1 Max, holds for M1-M4 GPU families):
- fp16/fp32 matrix ops form exact products and accumulate in fp32; an int8
  dot is exact iff the sum of |products| stays <= 2^24 (worst case K <= 1040).
- Decode shapes (M <= 32) use int8-streaming kernels: direct fp32-accumulate
  for M <= 4, fp16 simdgroup MMA with int32 spills every 512 columns for
  M = 8..32. Weights stream as int8 (half of fp16's bytes; decode GEMV is
  bandwidth-bound).
- Larger M uses fp32 matmuls over K-blocks of <= 1024 combined in int32,
  which is exact by the bound above and runs at ~0.95x fp16 rate.

Bridge note: torch-MPS and MLX run separate Metal queues over unified
memory. Crossing requires draining the producer queue first —
``torch.mps.synchronize()`` before MLX reads a torch buffer, and
``mx.synchronize()`` before torch reads an MLX buffer via dlpack. Both
directions were observed to silently read zeros without this.

Set ``COMFY_KITCHEN_DISABLE_MPS=1`` to remove the backend from dispatch.
"""
from __future__ import annotations

import logging
import os
import platform
import sys

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "int8_linear",
    "quantize_and_rotate_rowwise",
    "quantize_int8_rowwise",
]

_MLX_AVAILABLE = False
_MLX_ERROR: str | None = None
if platform.system() == "Darwin":
    try:
        import mlx.core as mx

        from . import kernels as _k

        _MLX_AVAILABLE = True
    except Exception as exc:  # pragma: no cover - environment dependent
        _MLX_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _MLX_ERROR = "not macOS"


# ---------------------------------------------------------------------------
# torch <-> mlx bridge (sync-safe, see module docstring)
# ---------------------------------------------------------------------------

_TORCH_TO_MX_DTYPE = {}


def _dtype_map():
    if not _TORCH_TO_MX_DTYPE:
        _TORCH_TO_MX_DTYPE.update({
            torch.float32: mx.float32,
            torch.float16: mx.float16,
            torch.bfloat16: mx.bfloat16,
            torch.int8: mx.int8,
            torch.int32: mx.int32,
        })
    return _TORCH_TO_MX_DTYPE


def _to_mx(t: torch.Tensor) -> "mx.array":
    if t.device.type != "mps":
        t = t.to("mps")
    torch.mps.synchronize()
    return mx.array(t.contiguous())


def _to_torch(a: "mx.array") -> torch.Tensor:
    mx.eval(a)
    mx.synchronize()
    return torch.from_dlpack(a)


# ---------------------------------------------------------------------------
# exact helpers
# ---------------------------------------------------------------------------

def _quantize_rowwise_mx(x: "mx.array"):
    """Rowwise int8 quantization matching eager semantics (no rotation)."""
    scale = mx.maximum(mx.abs(x).max(axis=-1) / 127.0, 1e-30).astype(mx.float32)
    q = mx.clip(mx.round(x / scale[:, None].astype(x.dtype)), -128, 127).astype(mx.int8)
    return q, scale


def _exact_int8_mm_f32_kblocked(x8: "mx.array", w8: "mx.array",
                                kblock: int = 1024) -> "mx.array":
    """Exact int32 [M,N] = x8[M,K] @ w8[N,K]^T for any M.

    fp32 matmul per K-block (sum of |products| <= 1024 * 2^14 < 2^24, exact),
    int32 accumulation across blocks.
    """
    k = x8.shape[1]
    acc = None
    for i in range(0, k, kblock):
        xa = x8[:, i:i + kblock].astype(mx.float32)
        wb = w8[:, i:i + kblock].astype(mx.float32)
        part = (xa @ wb.T).astype(mx.int32)
        acc = part if acc is None else acc + part
    return acc


# ---------------------------------------------------------------------------
# backend ops (torch in / torch out, eager-compatible signatures)
# ---------------------------------------------------------------------------

def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    k = orig_shape[-1]
    if k != weight.shape[-1]:
        raise ValueError(f"inner dims mismatch: {k} vs {weight.shape[-1]}")

    xm = _to_mx(x.reshape(-1, k))
    if input_act == "silu":
        xm = xm * mx.sigmoid(xm)
    elif input_act == "gelu":
        xm = 0.5 * xm * (1 + mx.erf(xm / 2 ** 0.5))
    elif input_act:
        raise ValueError(f"unsupported input_act {input_act}")

    wm = _to_mx(weight)
    wsm = _to_mx(weight_scale.to(torch.float32).reshape(-1))
    bm = _to_mx(bias.to(torch.float32)) if bias is not None else None

    if convrot:
        if convrot_groupsize != _k.GROUP_SIZE:
            raise NotImplementedError(
                f"mps backend implements ConvRot group_size={_k.GROUP_SIZE}")
        if k % convrot_groupsize != 0:
            raise ValueError(
                f"ConvRot group size {convrot_groupsize} does not divide {k}")
        x8, x_scale = _k.convrot_quantize(xm.astype(mx.float16))
    else:
        x8, x_scale = _quantize_rowwise_mx(xm)

    m = x8.shape[0]
    if m <= 32:
        out = _k.int8_linear_fused(x8, x_scale, wm, wsm, bias=bm)
    else:
        c = _exact_int8_mm_f32_kblocked(x8, wm)
        out = c.astype(mx.float32) * (x_scale.reshape(-1, 1) * wsm.reshape(1, -1))
        if bm is not None:
            out = out + bm.reshape(1, -1)

    out = out.astype(_dtype_map().get(out_dtype, mx.float16))
    res = _to_torch(out)
    if res.dtype != out_dtype:
        res = res.to(out_dtype)
    return res.reshape(*orig_shape[:-1], weight.shape[0])


def quantize_and_rotate_rowwise(
    x: torch.Tensor,
    h: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
):
    if stochastic_rounding:
        raise NotImplementedError("stochastic rounding not implemented on mps")
    g = h.shape[-1] if h is not None else group_size
    if g != _k.GROUP_SIZE:
        raise NotImplementedError(
            f"mps backend implements ConvRot group_size={_k.GROUP_SIZE}")
    xm = _to_mx(x.reshape(-1, x.shape[-1])).astype(mx.float16)
    x8, x_scale = _k.convrot_quantize(xm)
    q = _to_torch(x8).reshape(x.shape)
    s = _to_torch(x_scale).reshape(*x.shape[:-1], 1).to(torch.float32)
    return q, s


def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
):
    if stochastic_rounding:
        raise NotImplementedError("stochastic rounding not implemented on mps")
    xm = _to_mx(x.reshape(-1, x.shape[-1]))
    q, s = _quantize_rowwise_mx(xm)
    return (_to_torch(q).reshape(x.shape),
            _to_torch(s).reshape(*x.shape[:-1], 1).to(torch.float32))


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def _build_constraints() -> dict:
    from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

    floats = frozenset({torch.float32, torch.float16, torch.bfloat16})
    mps_only = frozenset({"mps"})

    return {
        "int8_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "weight": ParamConstraint(dtypes=frozenset({torch.int8})),
                "weight_scale": ParamConstraint(dtypes=floats),
                "convrot": ParamConstraint(dtypes=frozenset({bool})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=mps_only,
        ),
        "quantize_and_rotate_rowwise": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "h": ParamConstraint(dtypes=floats),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=mps_only,
        ),
        "quantize_int8_rowwise": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=mps_only,
        ),
    }


def _register():
    from comfy_kitchen.registry import registry

    if os.getenv("COMFY_KITCHEN_DISABLE_MPS") == "1":
        registry.mark_unavailable("mps", "disabled by COMFY_KITCHEN_DISABLE_MPS=1")
        return
    if platform.system() != "Darwin":
        registry.mark_unavailable("mps", "not macOS")
        return
    if not torch.backends.mps.is_available():
        registry.mark_unavailable("mps", "torch MPS not available")
        return
    if not _MLX_AVAILABLE:
        registry.mark_unavailable(
            "mps", f"mlx not importable ({_MLX_ERROR}); pip install mlx")
        return

    registry.register(
        name="mps",
        module=sys.modules[__name__],
        capabilities=_build_constraints(),
    )
    logger.debug("registered MPS backend (mlx %s)", mx.__version__)


_register()
