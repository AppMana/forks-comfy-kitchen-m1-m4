"""Direct INT8 GEMV/GEMM Metal kernels for MLX on Apple GPUs (M1 Max).

'Baseline B done right': weights stream as int8 (no materialized fp16 copy),
widened in-kernel to fp32 (or int32), accumulated exactly, int32 (or fused
fp16-epilogue) out.

Kernels
-------
- gemm_int8_nt(x8, w8)            exact C_int32[M,N] = x8[M,K] @ w8[N,K]^T
- int8_linear_fused(...)          same + fused per-row/per-col scale + bias -> fp16
- convrot_quantize(x)             fused 256-group regular-Hadamard rotate +
                                  rowwise absmax int8 quantizer (fp16 in)
- int8_linear_convrot(...)        convrot_quantize + int8_linear_fused
                                  (the full comfy_kitchen int8_linear contract)

Exactness
---------
The GEMM core is bit-exact vs harness.reference.int8_mm_ref for K <= 32768:
each lane accumulates K/32 products; |product| <= 2^14, so per-lane fp32
partial sums stay <= (K/32)*2^14 <= 2^24 and every intermediate is an exactly
representable integer.  Lane partials are converted to int32 (exact) and
reduced with simd_sum on int32 (exact).  The i32acc variant is exact for
K < 2^17 by construction.  Wrappers assert these bounds.

The convrot quantizer is approximate by nature (fp16 rotation), matching the
comfy_kitchen eager fp16 reference semantics: the rotated row is stored as
fp16, absmax/scale computed from the fp16 values, and the final division is
performed in fp16 before round-to-nearest-even, mirroring
`(x / scale.to(x.dtype)).round_()`.
"""
from __future__ import annotations

import functools

import mlx.core as mx

MAX_ACCS = 64          # scalar accumulators per thread (M * rows)
DEFAULT_ROWS = {1: 4, 2: 4, 4: 4, 8: 1, 16: 1, 32: 1}
GROUP_SIZE = 256       # ConvRot regular-Hadamard group (power of 4)
QUANT_THREADS = 256    # threads per row-threadgroup in the quantizer
QUANT_CHUNK = 1024     # elements (4 groups) rotated per threadgroup pass


def _rows_for(m: int, n: int, rows: int | None) -> int:
    if rows is None:
        rows = DEFAULT_ROWS.get(m, 1)
    while m * rows > MAX_ACCS:
        rows //= 2
    return max(rows, 1)


# ---------------------------------------------------------------------------
# GEMM source generation
# ---------------------------------------------------------------------------

def _store_code(m: int, rows: int, acc: str, epilogue: bool) -> list[str]:
    L: list[str] = []
    for i in range(m):
        for r in range(rows):
            cast = "(int)" if acc == "f32" else ""
            L.append(f"    int i_{i}_{r} = simd_sum({cast}acc_{i}_{r});")
    L.append("    if (lane == 0) {")
    for r in range(rows):
        L.append(f"        if (n0 + {r} < N) {{")
        if epilogue:
            L.append(f"            float ws_{r} = WS[n0 + {r}];")
            L.append(f"            float b_{r} = B[n0 + {r}];")
        for i in range(m):
            if epilogue:
                L.append(f"            O[(size_t){i} * N + n0 + {r}] = "
                         f"half((float)i_{i}_{r} * (XS[{i}] * ws_{r}) + b_{r});")
            else:
                L.append(f"            O[(size_t){i} * N + n0 + {r}] = i_{i}_{r};")
        L.append("        }")
    L.append("    }")
    return L


def _gemm_tg_source(m: int, rows: int, acc: str, epilogue: bool,
                    kc: int) -> str:
    """M >= 8 variant: the A tile is staged in threadgroup memory *already
    widened to fp32*, so the inner loop over W bytes is pure loads + FMA (the
    per-simdgroup char->float unpack of A was the ALU bottleneck).  256
    threads/TG, one simdgroup per `rows` output columns, K processed in
    KC-column chunks."""
    n4 = m * kc // 16  # int4 words in the A tile
    L: list[str] = []
    L.append("    uint lane = thread_index_in_simdgroup;")
    L.append("    uint tid = thread_position_in_threadgroup.y * 32 + lane;")
    L.append(f"    uint n0 = thread_position_in_grid.y * {rows};")
    L.append(f"    threadgroup float4 Asf[{m * kc // 4}];")
    for r in range(rows):
        L.append(f"    uint nr{r} = min(n0 + {r}u, (uint)N - 1u);")
        L.append(f"    auto w{r} = reinterpret_cast<device const int4*>"
                 f"(W + (size_t)nr{r} * K);")
    ftype = "float" if acc == "f32" else "int"
    for i in range(m):
        for r in range(rows):
            L.append(f"    {ftype} acc_{i}_{r} = 0;")
    L.append("    int4 wv, av;")
    L.append(f"    for (uint kc = 0; kc < (uint)K; kc += {kc}) {{")
    L.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    L.append(f"        for (uint idx = tid; idx < {n4}; idx += 256) {{")
    L.append(f"            uint mrow = idx / {kc // 16};")
    L.append(f"            uint off  = idx % {kc // 16};")
    L.append("            av = reinterpret_cast<device const int4*>"
             "(A + (size_t)mrow * K + kc)[off];")
    L.append(f"            uint fb = mrow * {kc // 4} + off * 4;")
    L.append("            Asf[fb    ] = float4(as_type<char4>(av.x));")
    L.append("            Asf[fb + 1] = float4(as_type<char4>(av.y));")
    L.append("            Asf[fb + 2] = float4(as_type<char4>(av.z));")
    L.append("            Asf[fb + 3] = float4(as_type<char4>(av.w));")
    L.append("        }")
    L.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    L.append("        if (n0 >= (uint)N) continue;")
    L.append(f"        for (uint k = lane; k < {kc // 16}; k += 32) {{")
    L.append("            uint kw = kc / 16 + k;")
    if acc == "f32":
        for r in range(rows):
            L.append(f"            wv = w{r}[kw];")
            for c, comp in enumerate("xyzw"):
                L.append(f"            float4 wf{r}_{c} = "
                         f"float4(as_type<char4>(wv.{comp}));")
            for i in range(m):
                L.append(f"            acc_{i}_{r} += "
                         f"dot(wf{r}_0, Asf[{i * (kc // 4)} + k*4]) + "
                         f"dot(wf{r}_1, Asf[{i * (kc // 4)} + k*4 + 1]) + "
                         f"dot(wf{r}_2, Asf[{i * (kc // 4)} + k*4 + 2]) + "
                         f"dot(wf{r}_3, Asf[{i * (kc // 4)} + k*4 + 3]);")
    else:
        # i32: accumulate exact integer products of the fp32-staged values
        L.append("            float4 p;")
        for r in range(rows):
            L.append(f"            wv = w{r}[kw];")
            for c, comp in enumerate("xyzw"):
                L.append(f"            float4 wf{r}_{c} = "
                         f"float4(as_type<char4>(wv.{comp}));")
            for i in range(m):
                L.append(f"            p = wf{r}_0 * Asf[{i * (kc // 4)} + k*4] + "
                         f"wf{r}_1 * Asf[{i * (kc // 4)} + k*4 + 1] + "
                         f"wf{r}_2 * Asf[{i * (kc // 4)} + k*4 + 2] + "
                         f"wf{r}_3 * Asf[{i * (kc // 4)} + k*4 + 3];")
                L.append(f"            acc_{i}_{r} += (int)p.x + (int)p.y + "
                         "(int)p.z + (int)p.w;")
    L.append("        }")
    L.append("    }")
    L.append("    if (n0 >= (uint)N) return;")
    L.extend(_store_code(m, rows, acc, epilogue))
    return "\n".join(L)


def _gemm_mma_source(mtiles: int, epilogue: bool) -> str:
    """M >= 8 variant using fp16 simdgroup MMA with exact int32 correction.

    int8 tiles are widened to fp16 in threadgroup memory (int8 values are
    exact in fp16); simdgroup_multiply_accumulate(float C, half A, half B)
    computes exact integer-valued fp32 partial sums.  Every CH=512 columns
    (|C| <= 512*2^14 = 2^23 < 2^24, every intermediate exactly representable)
    C is spilled and accumulated into per-thread int32 registers, which makes
    the full reduction exact for any K.

    Layout: TG = 256 threads = 8 simdgroups; a TG covers 64 output columns
    (simdgroup sg owns cols [nb+8*sg, nb+8*sg+8)) and M = 8*mtiles rows.
    """
    kc = 64   # staged K-chunk
    ch = 512  # correction interval (multiple of kc)
    L: list[str] = []
    L.append("    uint lane = thread_index_in_simdgroup;")
    L.append("    uint sg = simdgroup_index_in_threadgroup;")
    L.append("    uint tid = sg * 32 + lane;")
    L.append("    uint nb = threadgroup_position_in_grid.y * 64;")
    L.append(f"    threadgroup half Ah[{mtiles * 8 * kc}];")
    L.append(f"    threadgroup half Wh[64 * {kc}];")
    L.append("    threadgroup float Cs[8 * 64];")
    for t in range(mtiles):
        L.append(f"    simdgroup_float8x8 C{t} = simdgroup_float8x8(0);")
        L.append(f"    int ia{t}_0 = 0; int ia{t}_1 = 0;")
    L.append(f"    for (uint kc0 = 0; kc0 < (uint)K; kc0 += {kc}) {{")
    L.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    # stage A (mtiles*8 rows x kc cols) as half
    L.append(f"        for (uint idx = tid; idx < {mtiles * 8 * kc // 4}; "
             "idx += 256) {")
    L.append(f"            uint mr = idx / {kc // 4}; uint off = idx % {kc // 4};")
    L.append("            char4 v = reinterpret_cast<device const char4*>"
             "(A + (size_t)mr * K + kc0)[off];")
    L.append("            half4 h = half4(v);")
    L.append(f"            Ah[mr * {kc} + off*4    ] = h.x;")
    L.append(f"            Ah[mr * {kc} + off*4 + 1] = h.y;")
    L.append(f"            Ah[mr * {kc} + off*4 + 2] = h.z;")
    L.append(f"            Ah[mr * {kc} + off*4 + 3] = h.w;")
    L.append("        }")
    # stage W (64 rows x kc cols) as half; clamp row for the N tail
    L.append(f"        for (uint idx = tid; idx < {64 * kc // 4}; idx += 256) {{")
    L.append(f"            uint nr = idx / {kc // 4}; uint off = idx % {kc // 4};")
    L.append("            uint nrow = min(nb + nr, (uint)N - 1u);")
    L.append("            char4 v = reinterpret_cast<device const char4*>"
             "(W + (size_t)nrow * K + kc0)[off];")
    L.append("            half4 h = half4(v);")
    L.append(f"            Wh[nr * {kc} + off*4    ] = h.x;")
    L.append(f"            Wh[nr * {kc} + off*4 + 1] = h.y;")
    L.append(f"            Wh[nr * {kc} + off*4 + 2] = h.z;")
    L.append(f"            Wh[nr * {kc} + off*4 + 3] = h.w;")
    L.append("        }")
    L.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    L.append(f"        for (uint kk = 0; kk < {kc}; kk += 8) {{")
    L.append("            simdgroup_half8x8 wfrag, afrag;")
    L.append(f"            simdgroup_load(wfrag, &Wh[sg * 8 * {kc} + kk], "
             f"{kc}, ulong2(0, 0), true);")
    for t in range(mtiles):
        L.append(f"            simdgroup_load(afrag, &Ah[{t * 8 * kc} + kk], {kc});")
        L.append(f"            simdgroup_multiply_accumulate(C{t}, afrag, "
                 f"wfrag, C{t});")
    L.append("        }")
    # periodic exact correction: spill C into int32 registers.  The
    # condition is uniform across the threadgroup, so full TG barriers are
    # legal (and required: simdgroup_barrier does not order the cooperative
    # simdgroup_store against reads by the upper lanes).
    L.append(f"        if ((((kc0 + {kc}) & {ch - 1}) == 0) || "
             f"(kc0 + {kc} >= (uint)K)) {{")
    for t in range(mtiles):
        L.append(f"            simdgroup_store(C{t}, &Cs[sg * 64], 8);")
        L.append("            threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append(f"            ia{t}_0 += (int)Cs[sg * 64 + 2 * lane];")
        L.append(f"            ia{t}_1 += (int)Cs[sg * 64 + 2 * lane + 1];")
        L.append("            threadgroup_barrier(mem_flags::mem_threadgroup);")
        L.append(f"            C{t} = simdgroup_float8x8(0);")
    L.append("        }")
    L.append("    }")
    # store: thread owns elements (r, c) and (r, c+1) of each 8x8 tile
    L.append("    uint r = (2 * lane) / 8; uint c = (2 * lane) % 8;")
    L.append("    uint col = nb + sg * 8 + c;")
    for t in range(mtiles):
        for e in range(2):
            L.append(f"    if (col + {e} < (uint)N) {{")
            row = f"({t} * 8 + r)"
            if epilogue:
                L.append(f"        O[(size_t){row} * N + col + {e}] = "
                         f"half((float)ia{t}_{e} * (XS[{row}] * "
                         f"WS[col + {e}]) + B[col + {e}]);")
            else:
                L.append(f"        O[(size_t){row} * N + col + {e}] = "
                         f"ia{t}_{e};")
            L.append("    }")
    return "\n".join(L)


_MMA_HEADER = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"


def _pick_kc(m: int, k: int, budget: int = 6144) -> int:
    """Largest KC dividing K, multiple of 16, with M*KC <= budget floats
    (fp32-staged A tile must fit threadgroup memory: 6144*4 = 24 KiB)."""
    best = 0
    kc = 16
    while kc <= k:
        if k % kc == 0 and m * kc <= budget:
            best = kc
        kc += 16
    if best == 0:
        raise ValueError(f"no valid KC for M={m} K={k}")
    return best


def _gemm_source(m: int, rows: int, acc: str, epilogue: bool) -> str:
    """Kernel body: one simdgroup computes `rows` output columns for all M
    rows of x.  Lane-strided int4 (16 B) loads stream W coalesced; x rows are
    tiny and stay in L1."""
    preload = m <= 4  # keep unpacked x in registers when it fits comfortably
    L: list[str] = []
    L.append("    uint lane = thread_index_in_simdgroup;")
    L.append(f"    uint n0 = thread_position_in_grid.y * {rows};")
    L.append("    if (n0 >= N) return;")
    for r in range(rows):
        L.append(f"    uint nr{r} = min(n0 + {r}u, (uint)N - 1u);")
        L.append(f"    auto w{r} = reinterpret_cast<device const int4*>"
                 f"(W + (size_t)nr{r} * K);")
    for i in range(m):
        L.append(f"    auto a{i} = reinterpret_cast<device const int4*>"
                 f"(A + (size_t){i} * K);")
    ftype = "float" if acc == "f32" else "int"
    for i in range(m):
        for r in range(rows):
            L.append(f"    {ftype} acc_{i}_{r} = 0;")
    L.append("    int4 wv, av;")
    L.append("    for (uint k = lane; k < K/16; k += 32) {")
    if acc == "f32":
        if preload:
            for i in range(m):
                L.append(f"        av = a{i}[k];")
                for c, comp in enumerate("xyzw"):
                    L.append(f"        float4 am{i}_{c} = "
                             f"float4(as_type<char4>(av.{comp}));")
            for r in range(rows):
                L.append(f"        wv = w{r}[k];")
                for c, comp in enumerate("xyzw"):
                    L.append(f"        float4 wf{r}_{c} = "
                             f"float4(as_type<char4>(wv.{comp}));")
                for i in range(m):
                    L.append(
                        f"        acc_{i}_{r} += "
                        f"dot(wf{r}_0, am{i}_0) + dot(wf{r}_1, am{i}_1) + "
                        f"dot(wf{r}_2, am{i}_2) + dot(wf{r}_3, am{i}_3);")
        else:
            for r in range(rows):
                L.append(f"        wv = w{r}[k];")
                for c, comp in enumerate("xyzw"):
                    L.append(f"        float4 wf{r}_{c} = "
                             f"float4(as_type<char4>(wv.{comp}));")
                for i in range(m):
                    L.append(f"        av = a{i}[k];")
                    L.append(f"        acc_{i}_{r} += "
                             f"dot(wf{r}_0, float4(as_type<char4>(av.x))) + "
                             f"dot(wf{r}_1, float4(as_type<char4>(av.y))) + "
                             f"dot(wf{r}_2, float4(as_type<char4>(av.z))) + "
                             f"dot(wf{r}_3, float4(as_type<char4>(av.w)));")
    else:  # i32
        L.append("        int4 p;")
        for r in range(rows):
            L.append(f"        wv = w{r}[k];")
            for c, comp in enumerate("xyzw"):
                L.append(f"        int4 wi{r}_{c} = "
                         f"int4(as_type<char4>(wv.{comp}));")
            for i in range(m):
                L.append(f"        av = a{i}[k];")
                L.append(f"        p = wi{r}_0 * int4(as_type<char4>(av.x)) + "
                         f"wi{r}_1 * int4(as_type<char4>(av.y)) + "
                         f"wi{r}_2 * int4(as_type<char4>(av.z)) + "
                         f"wi{r}_3 * int4(as_type<char4>(av.w));")
                L.append(f"        acc_{i}_{r} += p.x + p.y + p.z + p.w;")
    L.append("    }")
    L.extend(_store_code(m, rows, acc, epilogue))
    return "\n".join(L)


@functools.lru_cache(maxsize=None)
def _gemm_kernel(m: int, rows: int, acc: str, epilogue: bool,
                 style: str = "direct", kc: int = 0):
    inputs = ["A", "W"] + (["XS", "WS", "B"] if epilogue else [])
    name = (f"gemm_int8_{acc}_m{m}_r{rows}_{style}{kc}"
            + ("_epi" if epilogue else ""))
    header = ""
    if style == "mma":
        src = _gemm_mma_source(m // 8, epilogue)
        header = _MMA_HEADER
    elif style == "tg":
        src = _gemm_tg_source(m, rows, acc, epilogue, kc)
    else:
        src = _gemm_source(m, rows, acc, epilogue)
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["O"],
        source=src,
        header=header,
    )


def _pick_style(m: int, k: int, style: str | None, acc: str) -> str:
    if style is None:
        if m >= 8 and acc == "f32":
            style = "mma"
        elif m >= 8:
            style = "tg"
        else:
            style = "direct"
    if style == "mma" and (m % 8 or k % 64):
        style = "tg"
    if style == "tg" and (m * 16 > 16384 or k % 16):
        style = "direct"
    return style


def _check_gemm_args(x8: mx.array, w8: mx.array, acc: str):
    assert x8.dtype == mx.int8 and w8.dtype == mx.int8
    m, k = x8.shape
    n, k2 = w8.shape
    assert k == k2, (k, k2)
    assert k % 16 == 0, "K must be a multiple of 16 (int4 loads)"
    if acc == "f32":
        assert k <= 32768, "f32acc exactness bound: K <= 32768"
    else:
        assert k < (1 << 17), "i32acc exactness bound: K < 2^17"
    assert m <= MAX_ACCS
    return m, k, n


def _run_gemm(x8, w8, extra_inputs, m, k, n, rows, acc, epilogue, style,
              out_dtype):
    style = _pick_style(m, k, style, acc)
    if style == "mma":
        mp = ((m + 7) // 8) * 8
        if mp != m:  # pad rows so the 8x8 MMA tiles are full
            x8 = mx.concatenate(
                [x8, mx.zeros((mp - m, k), dtype=mx.int8)], axis=0)
            if epilogue:
                extra_inputs = [mx.concatenate(
                    [extra_inputs[0],
                     mx.zeros((mp - m,), dtype=mx.float32)])] + extra_inputs[1:]
        kern = _gemm_kernel(mp, 0, "f32", epilogue, "mma")
        out = kern(
            inputs=[x8, w8] + extra_inputs,
            template=[("K", k), ("N", n)],
            grid=(256, (n + 63) // 64, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(mp, n)],
            output_dtypes=[out_dtype],
        )[0]
        return out[:m] if mp != m else out
    kc = _pick_kc(m, k) if style == "tg" else 0
    kern = _gemm_kernel(m, rows, acc, epilogue, style, kc)
    gy = (n + rows - 1) // rows
    if style == "tg":
        # every simdgroup in a TG participates in the cooperative A load, so
        # pad the grid to a full threadgroup multiple
        gy = ((gy + 7) // 8) * 8
    return kern(
        inputs=[x8, w8] + extra_inputs,
        template=[("K", k), ("N", n)],
        grid=(32, gy, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


def gemm_int8_nt(x8: mx.array, w8: mx.array, *, acc: str = "f32",
                 rows: int | None = None, style: str | None = None) -> mx.array:
    """Exact C_int32[M,N] = x8[M,K] @ w8[N,K]^T.  M <= 32 (decode shapes)."""
    m, k, n = _check_gemm_args(x8, w8, acc)
    rows = _rows_for(m, n, rows)
    return _run_gemm(x8, w8, [], m, k, n, rows, acc, False, style, mx.int32)


_ZERO_BIAS: dict[int, mx.array] = {}


def _bias_or_zero(bias, n: int) -> mx.array:
    if bias is None:
        z = _ZERO_BIAS.get(n)
        if z is None:
            z = mx.zeros((n,), dtype=mx.float32)
            mx.eval(z)
            _ZERO_BIAS[n] = z
        return z
    return bias.astype(mx.float32)


def int8_linear_fused(x8: mx.array, x_scale: mx.array, w8: mx.array,
                      w_scale: mx.array, bias: mx.array | None = None, *,
                      acc: str = "f32", rows: int | None = None,
                      style: str | None = None) -> mx.array:
    """fp16[M,N] = (x8 @ w8^T) * (x_scale[M] (x) w_scale[N]) + bias.

    Epilogue order mirrors comfy_kitchen eager: c * (x_scale * w_scale) + bias,
    computed in fp32, cast to fp16."""
    m, k, n = _check_gemm_args(x8, w8, acc)
    rows = _rows_for(m, n, rows)
    extra = [x_scale.reshape(-1).astype(mx.float32),
             w_scale.reshape(-1).astype(mx.float32), _bias_or_zero(bias, n)]
    return _run_gemm(x8, w8, extra, m, k, n, rows, acc, True, style,
                     mx.float16)


# ---------------------------------------------------------------------------
# Fused ConvRot quantizer: 256-group regular Hadamard rotate + rowwise int8
# ---------------------------------------------------------------------------
# One threadgroup per row.  The 256-point regular-Hadamard transform is 4
# stages of radix-4 butterflies with the signed pattern of the seed
# [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (symmetric, so x@H == Hx).
# Groups are rotated in fp32 threadgroup memory in chunks of QUANT_CHUNK
# elements, results stored to a fp16 threadgroup buffer (matches the fp16
# reference dtype), then absmax -> scale -> fp16 divide -> rint -> int8.

_QUANT_SRC = """
    uint t = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float ws[1024];
    threadgroup half rot[K];
    threadgroup float red[9];
    device const half* xr = X + (size_t)row * K;

    for (uint cb = 0; cb < K; cb += 1024) {
        uint nelem = min(1024u, K - cb);
        for (uint i = t; i < nelem; i += 256) ws[i] = float(xr[cb + i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 1; st <= 64; st *= 4) {
            for (uint b = t; b < nelem / 4; b += 256) {
                uint g = b >> 6;
                uint u = b & 63u;
                uint lo = (u % st) + (u / st) * (st << 2);
                uint base = (g << 8) + lo;
                float va = ws[base];
                float vb = ws[base + st];
                float vc = ws[base + 2 * st];
                float vd = ws[base + 3 * st];
                ws[base]          =  va + vb + vc - vd;
                ws[base + st]     =  va + vb - vc + vd;
                ws[base + 2 * st] =  va - vb + vc + vd;
                ws[base + 3 * st] = -va + vb + vc + vd;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = t; i < nelem; i += 256) rot[cb + i] = half(ws[i] * 0.0625f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float amax = 0.0f;
    for (uint i = t; i < K; i += 256) amax = max(amax, fabs(float(rot[i])));
    amax = simd_max(amax);
    if (lane == 0) red[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float mval = 0.0f;
        for (uint i = 0; i < 8; i++) mval = max(mval, red[i]);
        float scale = max(mval / 127.0f, 1e-30f);
        red[8] = scale;
        S[row] = scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = red[8];
    if (scale <= 1e-30f) {
        for (uint i = t; i < K; i += 256) Q[(size_t)row * K + i] = 0;
    } else {
        half hs = half(scale);
        for (uint i = t; i < K; i += 256) {
            float q = rint(float(rot[i] / hs));
            Q[(size_t)row * K + i] = char(clamp(q, -128.0f, 127.0f));
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _quant_kernel():
    return mx.fast.metal_kernel(
        name="convrot_quant256",
        input_names=["X"],
        output_names=["Q", "S"],
        source=_QUANT_SRC,
    )


def convrot_quantize(x: mx.array, group_size: int = GROUP_SIZE):
    """x[M,K] fp16 -> (q int8 [M,K], scales fp32 [M]).

    Fused blockdiag(H_256) rotation (normalized regular Hadamard) + rowwise
    absmax int8 quantization, matching comfy_kitchen eager fp16 semantics."""
    assert group_size == GROUP_SIZE, "only group_size=256 implemented"
    assert x.dtype == mx.float16
    m, k = x.shape
    assert k % GROUP_SIZE == 0
    assert k * 2 + 4096 + 64 <= 32768, "row too large for threadgroup memory"
    kern = _quant_kernel()
    q, s = kern(
        inputs=[x],
        template=[("K", k)],
        grid=(QUANT_THREADS, m, 1),
        threadgroup=(QUANT_THREADS, 1, 1),
        output_shapes=[(m, k), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def int8_linear_convrot(x: mx.array, w8: mx.array, w_scale: mx.array,
                        bias: mx.array | None = None, *, acc: str = "f32",
                        rows: int | None = None) -> mx.array:
    """Full comfy_kitchen int8_linear(convrot=True) path on Metal:
    fused rotate+quantize, then int8 GEMM with fused scale/bias epilogue."""
    q, s = convrot_quantize(x)
    return int8_linear_fused(q, s, w8, w_scale, bias, acc=acc, rows=rows)


# ---------------------------------------------------------------------------
# Large-M helper (prefill): chunk M through the decode kernel.  This re-streams
# W per chunk, so it exists only to measure honestly -- production should
# dispatch M > 32 to the fp16 path.
# ---------------------------------------------------------------------------

def gemm_int8_nt_chunked(x8: mx.array, w8: mx.array, *, acc: str = "f32",
                         rows: int | None = None, chunk: int = 32) -> mx.array:
    m = x8.shape[0]
    if m <= chunk:
        return gemm_int8_nt(x8, w8, acc=acc, rows=rows)
    parts = [gemm_int8_nt(x8[i:i + chunk], w8, acc=acc, rows=rows)
             for i in range(0, m, chunk)]
    return mx.concatenate(parts, axis=0)
