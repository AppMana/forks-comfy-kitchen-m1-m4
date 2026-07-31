"""MPS backend: registration, dispatch, and exactness tests.

The int8 GEMM core must be bit-exact against an int64 reference before
scales; int8_linear must match eager semantics to fp16-rotation rounding.
"""
from __future__ import annotations

import math
import platform
import subprocess
import sys

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.registry import registry

mps_ready = (
    platform.system() == "Darwin"
    and torch.backends.mps.is_available()
    and ck.list_backends().get("mps", {}).get("available", False)
)
requires_mps = pytest.mark.skipif(not mps_ready, reason="mps backend unavailable")


def _int64_mm_ref(a8: torch.Tensor, b8t: torch.Tensor) -> torch.Tensor:
    """Exact C[M,N] = a8[M,K] @ b8t[N,K]^T via int64."""
    return (a8.long() @ b8t.long().T).to(torch.int32)


def _adversarial_cases(m, k, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    yield "uniform", torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=g), \
        torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=g)
    yield "allmax", torch.full((m, k), 127, dtype=torch.int8), \
        torch.full((n, k), 127, dtype=torch.int8)
    yield "allmin", torch.full((m, k), -128, dtype=torch.int8), \
        torch.full((n, k), -128, dtype=torch.int8)
    a = torch.full((m, k), 127, dtype=torch.int8)
    a.view(-1)[::2] = -128
    b = torch.full((n, k), 127, dtype=torch.int8)
    b.view(-1)[1::2] = -128
    yield "altsign", a, b


def test_backend_state_reported():
    info = ck.list_backends()
    assert "mps" in info
    if platform.system() != "Darwin":
        assert not info["mps"]["available"]


@requires_mps
def test_mps_in_priority_before_eager():
    # Fresh interpreter: other tests mutate the singleton registry's priority.
    code = (
        "from comfy_kitchen.registry import registry;"
        "import comfy_kitchen;"
        "p = registry._priority;"
        "assert 'mps' in p and p.index('mps') < p.index('eager'), p;"
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


@requires_mps
@pytest.mark.parametrize("m", [1, 4, 8, 32, 128])
def test_int8_linear_exact_core(m):
    """Route x through int8_linear with pre-quantized activations so the
    integer core is directly observable: identity scales -> int32 values."""
    from comfy_kitchen.backends import mps as mps_backend

    k, n = 2048, 384
    for name, a8, w8 in _adversarial_cases(m, k, n):
        ref = _int64_mm_ref(a8, w8)
        xm = mps_backend._to_mx(a8.to("mps"))
        wm = mps_backend._to_mx(w8.to("mps"))
        if m <= 32:
            got = mps_backend._k.gemm_int8_nt(xm, wm)
        else:
            got = mps_backend._exact_int8_mm_f32_kblocked(xm, wm)
        got_t = mps_backend._to_torch(got).cpu()
        assert torch.equal(got_t, ref), f"int8 core mismatch: M={m} case={name}"


@requires_mps
@pytest.mark.parametrize("m,k,n", [(1, 1024, 512), (8, 4096, 1024), (64, 1024, 256)])
def test_int8_linear_convrot_matches_eager(m, k, n):
    torch.manual_seed(m)
    x = (torch.randn(m, k) * 0.5).to(torch.float16)
    w = torch.randn(n, k, dtype=torch.float32)

    wq, ws = torch.ops.comfy_kitchen.quantize_int8_convrot_weight(w, 256)
    ws = ws.reshape(-1)

    eager_impl = registry.get_implementation(
        "int8_linear", kwargs={"x": x, "weight": wq, "weight_scale": ws},
        backend="eager")
    ref = eager_impl(x=x, weight=wq, weight_scale=ws, out_dtype=torch.float32,
                     convrot=True, convrot_groupsize=256)

    got = ck.int8_linear(
        x.to("mps"), wq.to("mps"), ws.to("mps"),
        out_dtype=torch.float32, convrot=True, convrot_groupsize=256,
    ).cpu()

    rel = (got - ref).norm() / ref.norm()
    assert rel < 5e-3, f"convrot int8_linear diverged: rel={rel}"


@requires_mps
def test_int8_linear_dispatches_to_mps():
    """The registry must select the mps backend for mps tensors."""
    x = torch.randn(2, 512, dtype=torch.float16, device="mps")
    wq = torch.randint(-128, 128, (128, 512), dtype=torch.int8, device="mps")
    ws = torch.ones(128, dtype=torch.float32, device="mps")
    impl = registry.get_implementation(
        "int8_linear", kwargs={"x": x, "weight": wq, "weight_scale": ws})
    assert impl.__module__.endswith("backends.mps"), impl.__module__


@requires_mps
def test_quantize_and_rotate_rowwise_matches_eager():
    from comfy_kitchen.tensor.int8_utils import _build_hadamard

    torch.manual_seed(0)
    x = (torch.randn(16, 1024) * 2).to(torch.float16)
    h = _build_hadamard(256, dtype=torch.float16)

    eager_impl = registry.get_implementation(
        "quantize_and_rotate_rowwise",
        kwargs={"x": x, "h": h, "group_size": 256}, backend="eager")
    q_ref, s_ref = eager_impl(x=x, h=h, group_size=256)

    q, s = ck.registry.get_implementation(
        "quantize_and_rotate_rowwise",
        kwargs={"x": x.to("mps"), "h": h.to("mps"), "group_size": 256},
        backend="mps",
    )(x=x.to("mps"), h=h.to("mps"), group_size=256)

    q, s = q.cpu(), s.cpu()
    # fp16 rotation order may differ; codes agree except rare round-boundary
    # off-by-ones, scales match to fp16 eps.
    diff = (q.int() - q_ref.int()).abs()
    assert diff.max() <= 1
    assert (diff > 0).float().mean() < 1e-2
    assert torch.allclose(s, s_ref, rtol=1e-3, atol=0)


@requires_mps
def test_disable_env_removes_backend():
    code = (
        "import os; os.environ['COMFY_KITCHEN_DISABLE_MPS']='1';"
        "import comfy_kitchen as ck;"
        "info = ck.list_backends()['mps'];"
        "assert not info['available'] and 'DISABLE' in info['unavailable_reason'];"
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


@requires_mps
def test_out_dtypes():
    x = torch.randn(2, 512, dtype=torch.float16, device="mps")
    wq = torch.randint(-128, 128, (64, 512), dtype=torch.int8, device="mps")
    ws = torch.full((64,), 0.01, dtype=torch.float32, device="mps")
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        out = ck.int8_linear(x, wq, ws, out_dtype=dt)
        assert out.dtype == dt and out.shape == (2, 64)
        assert not out.isnan().any()
