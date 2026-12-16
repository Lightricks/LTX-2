# ruff: noqa: ANN001, N803, ANN202, PLR0913

"""Fused Triton kernels for LTX-2.5 DiffVAE W-chunked attention (`chunked/attn.py`).

Eliminates 25+ unfused eager PyTorch HBM round-trips per W-slab inside
`ltx_core::na_residual_w_chunked` (which is opaque to `torch.compile`):
  1. `_cut_slab_rmsnorm_adaln_kernel`: fused halo-cut + boundary replicate-pad +
     FP32 RMSNorm + AdaLN modulation (supports arbitrary batch size B >= 1).
  2. Single fused QKV cuBLAS GEMM (`[q_w; k_w; v_w]`), reading modulated `y` once.
  3. `_qkv_norm_rope3d_kernel`: fused QK-RMSNorm + attn_scale + 3-axis interleaved
     abs-RoPE (matching `rope_math.rot_abs_axis_impl`) + contiguous Q/K/V split.
  4. Halo-skipped `out_proj`: projects only core width columns before residual add.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def triton_chunked_attn_available() -> bool:
    """True when CUDA + Triton are available for fused W-chunked attention."""
    return _TRITON_AVAILABLE and torch.cuda.is_available()


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


if _TRITON_AVAILABLE:

    @triton.jit
    def _cut_slab_rmsnorm_adaln_kernel(
        x_ptr,
        lh_ptr,
        norm_w_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        T,
        H,
        W,
        ext_w,
        core_start,
        core_len,
        halo,
        lh_len,
        has_left_halo: tl.constexpr,
        has_right_neighbor: tl.constexpr,
        C: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0)
        ew = pid % ext_w
        bth = pid // ext_w
        b = bth // (T * H)

        offs_c = tl.arange(0, C)
        use_lh = has_left_halo and (ew < halo) and (ew >= halo - lh_len)
        if use_lh:
            lh_w = ew - (halo - lh_len)
            src_ptr = lh_ptr + (bth * lh_len + lh_w) * C + offs_c
            v = tl.load(src_ptr).to(tl.float32)
        else:
            if ew < halo:
                xw = core_start
            elif ew < halo + core_len:
                xw = core_start + (ew - halo)
            else:
                if has_right_neighbor:
                    cand = core_start + (ew - halo)
                    xw = tl.minimum(cand, W - 1)
                else:
                    xw = core_start + core_len - 1
            src_ptr = x_ptr + (bth * W + xw) * C + offs_c
            v = tl.load(src_ptr).to(tl.float32)

        w_norm = tl.load(norm_w_ptr + offs_c).to(tl.float32)
        sc = tl.load(scale_ptr + b * C + offs_c).to(tl.float32)
        sh = tl.load(shift_ptr + b * C + offs_c).to(tl.float32)

        mean_sq = tl.sum(v * v, axis=0) * (1.0 / C)
        inv_rms = tl.rsqrt(mean_sq + eps)
        out = (v * inv_rms * w_norm) * (1.0 + sc) + sh

        dst_ptr = y_ptr + pid * C + offs_c
        tl.store(dst_ptr, out.to(y_ptr.dtype.element_ty))

    @triton.jit
    def _qkv_norm_rope3d_kernel(
        qkv_ptr,
        q_norm_w_ptr,
        k_norm_w_ptr,
        cos_t_ptr,
        sin_t_ptr,
        cos_h_ptr,
        sin_h_ptr,
        cos_w_ptr,
        sin_w_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        T,
        H,
        ext_w,
        attn_scale,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        DT_HALF: tl.constexpr,
        DH_HALF: tl.constexpr,
        DW_HALF: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0)
        head = pid % NUM_HEADS
        tok = pid // NUM_HEADS

        ew = tok % ext_w
        bth = tok // ext_w
        h = bth % H
        t = (bth // H) % T

        j = tl.arange(0, HALF_D)
        even_off = 2 * j
        odd_off = 2 * j + 1

        is_t = j < DT_HALF
        is_h = (j >= DT_HALF) & (j < DT_HALF + DH_HALF)
        j_t = tl.where(is_t, j, 0)
        j_h = tl.where(is_h, j - DT_HALF, 0)
        j_w = tl.where(~(is_t | is_h), j - (DT_HALF + DH_HALF), 0)

        c_t = tl.load(cos_t_ptr + t * DT_HALF + j_t)
        s_t = tl.load(sin_t_ptr + t * DT_HALF + j_t)
        c_h = tl.load(cos_h_ptr + h * DH_HALF + j_h)
        s_h = tl.load(sin_h_ptr + h * DH_HALF + j_h)
        c_w = tl.load(cos_w_ptr + ew * DW_HALF + j_w)
        s_w = tl.load(sin_w_ptr + ew * DW_HALF + j_w)

        c = tl.where(is_t, c_t, tl.where(is_h, c_h, c_w))
        s = tl.where(is_t, s_t, tl.where(is_h, s_h, s_w))

        dim = NUM_HEADS * HEAD_DIM
        base_qkv = tok * (3 * dim)
        base_out = pid * HEAD_DIM

        # Q: FP32 RMSNorm + attn_scale + 3D abs-RoPE
        q_base = base_qkv + head * HEAD_DIM
        qe = tl.load(qkv_ptr + q_base + even_off).to(tl.float32)
        qo = tl.load(qkv_ptr + q_base + odd_off).to(tl.float32)
        q_rms = tl.rsqrt(tl.sum(qe * qe + qo * qo, axis=0) * (1.0 / HEAD_DIM) + eps) * attn_scale
        qwe = tl.load(q_norm_w_ptr + even_off).to(tl.float32)
        qwo = tl.load(q_norm_w_ptr + odd_off).to(tl.float32)
        qe = qe * q_rms * qwe
        qo = qo * q_rms * qwo
        tl.store(q_out_ptr + base_out + even_off, (qe * c - qo * s).to(q_out_ptr.dtype.element_ty))
        tl.store(q_out_ptr + base_out + odd_off, (qe * s + qo * c).to(q_out_ptr.dtype.element_ty))

        # K: FP32 RMSNorm + 3D abs-RoPE (reuses c, s in registers)
        k_base = base_qkv + dim + head * HEAD_DIM
        ke = tl.load(qkv_ptr + k_base + even_off).to(tl.float32)
        ko = tl.load(qkv_ptr + k_base + odd_off).to(tl.float32)
        k_rms = tl.rsqrt(tl.sum(ke * ke + ko * ko, axis=0) * (1.0 / HEAD_DIM) + eps)
        kwe = tl.load(k_norm_w_ptr + even_off).to(tl.float32)
        kwo = tl.load(k_norm_w_ptr + odd_off).to(tl.float32)
        ke = ke * k_rms * kwe
        ko = ko * k_rms * kwo
        tl.store(k_out_ptr + base_out + even_off, (ke * c - ko * s).to(k_out_ptr.dtype.element_ty))
        tl.store(k_out_ptr + base_out + odd_off, (ke * s + ko * c).to(k_out_ptr.dtype.element_ty))

        # V: direct coalesced copy
        v_base = base_qkv + 2 * dim + head * HEAD_DIM
        tl.store(v_out_ptr + base_out + even_off, tl.load(qkv_ptr + v_base + even_off))
        tl.store(v_out_ptr + base_out + odd_off, tl.load(qkv_ptr + v_base + odd_off))


_ROPE_TH_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_packed_qkv(attn: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU-offload-safe cache of concatenated [Q; K; V] weights and biases."""
    q_w, q_b = attn.qkv.to_q.weight, attn.qkv.to_q.bias
    k_w, k_b = attn.qkv.to_k.weight, attn.qkv.to_k.bias
    v_w, v_b = attn.qkv.to_v.weight, attn.qkv.to_v.bias
    key = (q_w.data_ptr(), k_w.data_ptr(), v_w.data_ptr(), q_w.device, q_w.dtype)
    cached_key = getattr(attn, "_flash_qkv_cache_key", None)
    if cached_key != key:
        attn._flash_w_qkv = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
        attn._flash_b_qkv = torch.cat([q_b, k_b, v_b], dim=0).contiguous()
        attn._flash_qkv_cache_key = key
    return attn._flash_w_qkv, attn._flash_b_qkv


def _can_use_fused_triton(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    head_dim: int,
) -> bool:
    if not triton_chunked_attn_available() or not x.is_cuda:
        return False
    b, _, _, _, c = x.shape
    if not (_is_power_of_two(c) and _is_power_of_two(head_dim) and head_dim >= 8):
        return False
    if scale.numel() != b * c or shift.numel() != b * c:
        return False
    return True


def fused_chunked_residual_attn(
    x: torch.Tensor,
    attn: torch.nn.Module,
    norm: torch.nn.RMSNorm,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    fallback_fn=None,
) -> torch.Tensor:
    """Drop-in fused Triton replacement for `ltx_core` `chunked/attn.py:chunked()`."""
    head_dim = attn.head_dim
    if not _can_use_fused_triton(x, scale, shift, head_dim):
        if fallback_fn is not None:
            return fallback_fn(x, attn, norm, scale, shift)
        raise RuntimeError("Fused Triton chunked attention requires CUDA + power-of-2 C/head_dim")

    if not x.is_contiguous():
        x = x.contiguous()

    b, t, h, w, c = x.shape
    w_chunks = attn.w_chunks
    _, _, kw = attn.kernel_size
    halo = kw // 2
    chunk_w = (w + w_chunks - 1) // w_chunks
    extent = chunk_w + 2 * halo

    w_qkv, b_qkv = _get_packed_qkv(attn)

    d_t, d_h, d_w = attn.rope_dim_split
    inv_t = attn.rope_inv_t.to(device=x.device)
    inv_h = attn.rope_inv_h.to(device=x.device)
    inv_w = attn.rope_inv_w.to(device=x.device)

    th_key = (t, h, d_t, d_h, inv_t.data_ptr(), inv_h.data_ptr(), x.device)
    if th_key not in _ROPE_TH_CACHE:
        pos_t = torch.arange(t, dtype=torch.float32, device=x.device)
        pos_h = torch.arange(h, dtype=torch.float32, device=x.device)
        ang_t = pos_t[:, None] * inv_t[None, :]
        ang_h = pos_h[:, None] * inv_h[None, :]
        _ROPE_TH_CACHE[th_key] = (
            ang_t.cos().contiguous(),
            ang_t.sin().contiguous(),
            ang_h.cos().contiguous(),
            ang_h.sin().contiguous(),
        )
    cos_t, sin_t, cos_h, sin_h = _ROPE_TH_CACHE[th_key]

    num_heads = attn.num_heads
    attn_scale = float(attn.scale)
    scale_flat = scale.contiguous().reshape(b, c)
    shift_flat = shift.contiguous().reshape(b, c)
    norm_w = norm.weight
    q_norm_w = attn.q_norm.weight
    k_norm_w = attn.k_norm.weight
    proj_w = attn.proj.weight
    proj_b = attn.proj.bias

    # Pre-allocate reusable slab buffers once per block (minimizes allocator churn & peak VRAM)
    y_buf = torch.empty((b, t, h, extent, c), device=x.device, dtype=x.dtype)
    qkv_out_shape = (b, t, h, extent, num_heads, head_dim)
    q_buf = torch.empty(qkv_out_shape, device=x.device, dtype=x.dtype)
    k_buf = torch.empty(qkv_out_shape, device=x.device, dtype=x.dtype)
    v_buf = torch.empty(qkv_out_shape, device=x.device, dtype=x.dtype)

    grid_pre = (b * t * h * extent,)
    grid_qkv = (b * t * h * extent * num_heads,)

    left_halo: torch.Tensor | None = None
    for i in range(w_chunks):
        cs = i * chunk_w
        ce = min(w, (i + 1) * chunk_w)
        cl = ce - cs
        has_r = i + 1 < w_chunks
        next_lh = x[:, :, :, ce - min(halo, cl) : ce, :].clone() if has_r else None

        has_lh = left_halo is not None
        lh_len = left_halo.shape[3] if has_lh else 0
        lh_ptr = left_halo.contiguous() if has_lh else x

        _cut_slab_rmsnorm_adaln_kernel[grid_pre](
            x,
            lh_ptr,
            norm_w,
            scale_flat,
            shift_flat,
            y_buf,
            t,
            h,
            w,
            extent,
            cs,
            cl,
            halo,
            lh_len,
            has_left_halo=has_lh,
            has_right_neighbor=has_r,
            C=c,
            eps=1e-6,
            num_warps=4,
        )
        left_halo = next_lh

        qkv = F.linear(y_buf, w_qkv, b_qkv)

        w_pos = torch.arange(extent, device=x.device, dtype=torch.float32) + (cs - halo)
        ang_w = w_pos[:, None] * inv_w[None, :]
        cos_w = ang_w.cos().contiguous()
        sin_w = ang_w.sin().contiguous()

        _qkv_norm_rope3d_kernel[grid_qkv](
            qkv,
            q_norm_w,
            k_norm_w,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            q_buf,
            k_buf,
            v_buf,
            t,
            h,
            extent,
            attn_scale,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            HALF_D=head_dim // 2,
            DT_HALF=d_t // 2,
            DH_HALF=d_h // 2,
            DW_HALF=d_w // 2,
            eps=1e-6,
            num_warps=2,
        )
        del qkv

        attn_out = attn.attention_function(attn, q_buf, k_buf, v_buf)
        # Skip projecting the wasted halo columns (saves ~19% out_proj FLOPs & HBM)
        out_core = attn_out[:, :, :, halo : halo + cl, :].reshape(b, t, h, cl, c)
        x[:, :, :, cs:ce, :].add_(F.linear(out_core, proj_w, proj_b))
        del attn_out, out_core

    return x
