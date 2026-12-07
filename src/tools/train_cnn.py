"""Offline trainer for Xeniphs V2 Game Detail (CNN FP16) 1.5x Lanczos2-residual + RCAS upscaler.

Architecture & evaluation match shaders/cnn_layer1..3.hlsl + cnn_reconstruct.hlsl + rcas.hlsl 1:1:
  - Base: Separable 4x4 Lanczos2 1.5x (48x48 -> 72x72) clamped to [min4, max4]
  - L1: Conv 3x3 (3 -> 4) + LeakyReLU(0.1) at 720p scale
  - L2: Conv 3x3 (4 -> 4) + LeakyReLU(0.1) at 720p scale
  - L3: Conv 3x3 (4 -> 4) + LeakyReLU(0.1) + skip(L1) at 720p scale
  - L4: C^0-continuous 8 -> 3 residual from [featBi, featBi * subMask] + tight [min4, max4] clamp
  - Post: Exact RCAS(sharpness=0.35) with 3x3 high-contrast ringing guard

Trains on continuous 2x2-SSAA analytic game crops (foliage, micro-window mullions, thin wires,
chain-link fences, 3D geometry, shallow diagonals) + crisp TrueType UI text/digits, validates
strictly against Fast (EASU + RCAS 0.35) and Lanczos2 + RCAS 0.35 on PSNR, GradPSNR, LapPSNR,
and SSIM in FP16, and emits src/upscaler/cnn_weights.h (2,048-byte aligned CnnWeightsCB).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def easu_1_5x_with_bounds(src: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1.5x directional 12-tap EASU matching shaders/easu.hlsl and cnn_reconstruct.hlsl."""
    b, sh, sw, _ = src.shape
    dh, dw = (sh * 3) // 2, (sw * 3) // 2

    cy = (np.arange(dh, dtype=np.float32) + 0.5) * (sh / float(dh)) - 0.5
    cx = (np.arange(dw, dtype=np.float32) + 0.5) * (sw / float(dw)) - 0.5
    by = np.floor(cy).astype(np.int32)
    bx = np.floor(cx).astype(np.int32)
    py = (cy - by)[:, None]
    px = (cx - bx)[None, :]

    ym1 = np.clip(by - 1, 0, sh - 1)
    y0  = np.clip(by + 0, 0, sh - 1)
    y1  = np.clip(by + 1, 0, sh - 1)
    y2  = np.clip(by + 2, 0, sh - 1)

    xm1 = np.clip(bx - 1, 0, sw - 1)
    x0  = np.clip(bx + 0, 0, sw - 1)
    x1  = np.clip(bx + 1, 0, sw - 1)
    x2  = np.clip(bx + 2, 0, sw - 1)

    def tap(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        return src[:, iy[:, None], ix[None, :], :]

    b_c = tap(ym1, x0); c_c = tap(ym1, x1)
    e_c = tap(y0, xm1); f_c = tap(y0, x0); g_c = tap(y0, x1); h_c = tap(y0, x2)
    i_c = tap(y1, xm1); j_c = tap(y1, x0); k_c = tap(y1, x1); l_c = tap(y1, x2)
    n_c = tap(y2, x0);  o_c = tap(y2, x1)

    def luma(c: np.ndarray) -> np.ndarray:
        return c[..., 0] * 0.5 + c[..., 1] + c[..., 2] * 0.5

    bL, cL = luma(b_c), luma(c_c)
    eL, fL, gL, hL = luma(e_c), luma(f_c), luma(g_c), luma(h_c)
    iL, jL, kL, lL = luma(i_c), luma(j_c), luma(k_c), luma(l_c)
    nL, oL = luma(n_c), luma(o_c)

    w00 = (1.0 - px) * (1.0 - py)
    w10 = px * (1.0 - py)
    w01 = (1.0 - px) * py
    w11 = px * py

    dir_x = np.zeros((b, dh, dw), dtype=np.float32)
    dir_y = np.zeros((b, dh, dw), dtype=np.float32)
    len_acc = np.zeros((b, dh, dw), dtype=np.float32)

    def acc_dir(w, la, lb, lc, ld, le):
        nonlocal dir_x, dir_y, len_acc
        lx = np.maximum(np.abs(ld - lc), np.abs(lc - lb))
        dx = ld - lb
        dir_x += dx * w
        flx = np.clip(np.abs(dx) / np.maximum(lx, 1e-3), 0.0, 1.0)
        len_acc += (flx * flx) * w

        ly = np.maximum(np.abs(le - lc), np.abs(lc - la))
        dy = le - la
        dir_y += dy * w
        fly = np.clip(np.abs(dy) / np.maximum(ly, 1e-3), 0.0, 1.0)
        len_acc += (fly * fly) * w

    acc_dir(w00, bL, eL, fL, gL, jL)
    acc_dir(w10, cL, fL, gL, hL, kL)
    acc_dir(w01, fL, iL, jL, kL, nL)
    acc_dir(w11, gL, jL, kL, lL, oL)

    dir_r = dir_x * dir_x + dir_y * dir_y
    zro = dir_r < (1.0 / 32768.0)
    inv_len = 1.0 / np.sqrt(np.maximum(dir_r, 1e-4))
    dir_x = np.where(zro, 1.0, dir_x * inv_len)
    dir_y = np.where(zro, 0.0, dir_y * inv_len)

    flen = (len_acc * 0.5) ** 2
    stretch = np.clip((dir_x * dir_x + dir_y * dir_y) / np.maximum(np.abs(dir_x), np.abs(dir_y)), 1.0, 2.0)
    sx = 1.0 + (stretch - 1.0) * flen
    sy = 1.0 - 0.5 * flen
    lob = 0.5 + ((0.25 - 0.04) - 0.5) * flen
    clp = 1.0 / np.maximum(lob, 0.15)

    acc_col = np.zeros((b, dh, dw, 3), dtype=np.float32)
    acc_w = np.zeros((b, dh, dw), dtype=np.float32)

    taps = [
        (0.0, -1.0, b_c), (1.0, -1.0, c_c),
        (-1.0, 0.0, e_c), (0.0, 0.0, f_c), (1.0, 0.0, g_c), (2.0, 0.0, h_c),
        (-1.0, 1.0, i_c), (0.0, 1.0, j_c), (1.0, 1.0, k_c), (2.0, 1.0, l_c),
        (0.0, 2.0, n_c), (1.0, 2.0, o_c),
    ]
    for ox, oy, col in taps:
        oxx = ox - px
        oyy = oy - py
        vx = (oxx * dir_x + oyy * dir_y) * sx
        vy = (oxx * (-dir_y) + oyy * dir_x) * sy
        d2 = np.minimum(vx * vx + vy * vy, clp)
        wb = 1.5625 * ((0.4 * d2 - 1.0) ** 2) - 0.5625
        wa = (lob * d2 - 1.0) ** 2
        w = wb * wa
        acc_col += col * w[..., None]
        acc_w += w

    min4 = np.minimum(np.minimum(f_c, g_c), np.minimum(j_c, k_c))
    max4 = np.maximum(np.maximum(f_c, g_c), np.maximum(j_c, k_c))
    bilinear = f_c * w00[..., None] + g_c * w10[..., None] + j_c * w01[..., None] + k_c * w11[..., None]
    out = np.where(
        np.abs(acc_w[..., None]) > 1e-3,
        acc_col / np.where(np.abs(acc_w[..., None]) > 1e-3, acc_w[..., None], 1.0),
        bilinear,
    )
    return np.clip(out, min4, max4).astype(np.float32), min4.astype(np.float32), max4.astype(np.float32)


def lanczos2_1_5x_with_bounds(src: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact separable 4x4 Lanczos2 1.5x clamped to [min4, max4], matching shaders/cnn_reconstruct.hlsl."""
    _, sh, sw, _ = src.shape
    dh, dw = (sh * 3) // 2, (sw * 3) // 2

    def lanczos2_w(x: np.ndarray) -> np.ndarray:
        ax = np.abs(x)
        pix = np.pi * ax
        with np.errstate(divide="ignore", invalid="ignore"):
            sinc_term = (np.sin(pix) * np.sin(0.5 * pix)) / (0.5 * pix * pix)
        return np.where(ax < 1e-5, 1.0, np.where(ax >= 2.0, 0.0, sinc_term)).astype(np.float32)

    def build_matrix(src_len: int, dst_len: int):
        coords = (np.arange(dst_len, dtype=np.float32) + 0.5) * (src_len / float(dst_len)) - 0.5
        base = np.floor(coords).astype(np.int32)
        t = coords - base
        ws = [lanczos2_w(t - float(k)) for k in (-1, 0, 1, 2)]
        wsum = np.maximum(ws[0] + ws[1] + ws[2] + ws[3], 1e-5)
        ws = [w / wsum for w in ws]
        mat = np.zeros((dst_len, src_len), dtype=np.float32)
        for k, wk in zip((-1, 0, 1, 2), ws):
            idx = np.clip(base + k, 0, src_len - 1)
            for d in range(dst_len):
                mat[d, idx[d]] += wk[d]
        return mat, np.clip(base, 0, src_len - 1), np.clip(base + 1, 0, src_len - 1)

    my, y0, y1 = build_matrix(sh, dh)
    mx, x0, x1 = build_matrix(sw, dw)
    out = apply_2d_lift(my, mx, src)

    f_c = src[:, y0[:, None], x0[None, :], :]
    g_c = src[:, y0[:, None], x1[None, :], :]
    j_c = src[:, y1[:, None], x0[None, :], :]
    k_c = src[:, y1[:, None], x1[None, :], :]
    min4 = np.minimum(np.minimum(f_c, g_c), np.minimum(j_c, k_c))
    max4 = np.maximum(np.maximum(f_c, g_c), np.maximum(j_c, k_c))
    return np.clip(out, min4, max4).astype(np.float32), min4.astype(np.float32), max4.astype(np.float32)


def rcas_forward(img: np.ndarray, sharpness: float = 0.35) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact RCAS pass matching shaders/rcas.hlsl (with 3x3 high-contrast guard & 5-tap clamp)."""
    xp = np.pad(img, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    a = xp[:, :-2, :-2, :]
    b = xp[:, :-2, 1:-1, :]
    c = xp[:, :-2, 2:, :]
    d = xp[:, 1:-1, :-2, :]
    e = xp[:, 1:-1, 1:-1, :]
    f = xp[:, 1:-1, 2:, :]
    g = xp[:, 2:, :-2, :]
    h = xp[:, 2:, 1:-1, :]
    i = xp[:, 2:, 2:, :]

    def fluma(v):
        return v[..., 0] * 0.5 + v[..., 1] + v[..., 2] * 0.5

    bL, dL, eL, fL, hL = fluma(b), fluma(d), fluma(e), fluma(f), fluma(h)
    aL, cL, gL, iL = fluma(a), fluma(c), fluma(g), fluma(i)

    minL = np.minimum(np.minimum(np.minimum(bL, dL), np.minimum(fL, hL)), eL)
    maxL = np.maximum(np.maximum(np.maximum(bL, dL), np.maximum(fL, hL)), eL)
    min3L = np.minimum(minL, np.minimum(np.minimum(aL, cL), np.minimum(gL, iL)))
    max3L = np.maximum(maxL, np.maximum(np.maximum(aL, cL), np.maximum(gL, iL)))

    min4 = np.minimum(np.minimum(b, d), np.minimum(f, h))
    max4 = np.maximum(np.maximum(b, d), np.maximum(f, h))
    min5 = np.minimum(min4, e)
    max5 = np.maximum(max4, e)

    hitMin = min5 / np.maximum(4.0 * max4, 1e-3)
    hitMax = (1.0 - max5) / np.maximum(4.0 * (1.0 - min4), 1e-3)
    lobeRGB = np.minimum(hitMin, hitMax)
    lobeLimit = np.maximum(0.0, np.min(lobeRGB, axis=-1))

    nz = np.abs(0.25 * (bL + dL + fL + hL) - eL) / np.maximum(maxL - minL, 1e-3)
    nz = 1.0 - 0.5 * np.clip(nz, 0.0, 1.0)

    contrast3x3 = (max3L - min3L) * 0.5
    guard = 1.0 - 0.55 * np.clip((contrast3x3 - 0.50) * 2.5, 0.0, 1.0)
    maxSharp = 0.1875 * sharpness * guard
    w = (-np.minimum(lobeLimit, maxSharp) * nz)[..., None].astype(np.float32)

    sharp = (w * (b + d + f + h) + e) / np.maximum(1.0 + 4.0 * w, 0.1)
    lo_b = np.maximum(0.0, min5)
    hi_b = np.minimum(1.0, max5)
    clamped = np.clip(sharp, lo_b, hi_b).astype(np.float32)
    mask = ((sharp >= lo_b) & (sharp <= hi_b)).astype(np.float32)
    return clamped, w, mask


def rcas_backward(d_out: np.ndarray, w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """5-tap linear adjoint of rcas_forward with clamp-to-edge border accumulation."""
    denom = np.maximum(1.0 + 4.0 * w, 0.1)
    d_s = (d_out * mask) / denom
    B, H, W, C = d_s.shape
    dxp = np.zeros((B, H + 2, W + 2, C), dtype=np.float32)
    wd = w * d_s
    dxp[:, 1:-1, 1:-1, :] += d_s
    dxp[:, :-2, 1:-1, :] += wd
    dxp[:, 2:, 1:-1, :] += wd
    dxp[:, 1:-1, :-2, :] += wd
    dxp[:, 1:-1, 2:, :] += wd

    dxp[:, 1, :, :] += dxp[:, 0, :, :]
    dxp[:, H, :, :] += dxp[:, H + 1, :, :]
    dx = dxp[:, 1 : H + 1, :, :]
    dx[:, :, 1, :] += dx[:, :, 0, :]
    dx[:, :, W, :] += dx[:, :, W + 1, :]
    return np.ascontiguousarray(dx[:, :, 1 : W + 1, :])


def build_bilinear_and_submask(src_len: int, dst_len: int) -> tuple[np.ndarray, np.ndarray]:
    b_val = np.zeros((dst_len, src_len), dtype=np.float32)
    coords = (np.arange(dst_len, dtype=np.float32) + 0.5) * (src_len / float(dst_len)) - 0.5
    base = np.floor(coords).astype(np.int32)
    f = coords - base
    i0 = np.clip(base, 0, src_len - 1)
    i1 = np.clip(base + 1, 0, src_len - 1)
    for d in range(dst_len):
        b_val[d, i0[d]] += 1.0 - f[d]
        b_val[d, i1[d]] += f[d]
    return b_val, (f * (1.0 - f)).astype(np.float32)


def apply_2d_lift(my: np.ndarray, mx: np.ndarray, t: np.ndarray) -> np.ndarray:
    b, h, w, c = t.shape
    oh, ow = my.shape[0], mx.shape[0]
    tmp = np.matmul(my, t.reshape(b, h, w * c)).reshape(b, oh, w, c)
    return np.matmul(mx, tmp.reshape(b * oh, w, c)).reshape(b, oh, ow, c)


def im2col_3x3(x: np.ndarray) -> np.ndarray:
    b, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches = patches.transpose(0, 1, 2, 4, 5, 3).reshape(b * h * w, 9 * c)
    return np.ascontiguousarray(patches)


def col2im_3x3(dcols: np.ndarray, b: int, h: int, w: int, c: int) -> np.ndarray:
    d_33 = dcols.reshape(b, h, w, 3, 3, c)
    dxp = np.zeros((b, h + 2, w + 2, c), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, ky : ky + h, kx : kx + w, :] += d_33[:, :, :, ky, kx, :]
    dxp[:, 1, :, :] += dxp[:, 0, :, :]
    dxp[:, h, :, :] += dxp[:, h + 1, :, :]
    dx = dxp[:, 1 : h + 1, :, :]
    dx[:, :, 1, :] += dx[:, :, 0, :]
    dx[:, :, w, :] += dx[:, :, w + 1, :]
    return np.ascontiguousarray(dx[:, :, 1 : w + 1, :])


def _eval_analytic_2x2_ssaa(eval_fn, size: int) -> np.ndarray:
    """Evaluates continuous scene eval_fn(u, v) using GPU-matched 2x2 sub-pixel offsets +-0.25/size."""
    base = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    off = 0.25 / float(size)
    acc = np.zeros((size, size, 3), dtype=np.float32)
    for dy in (-off, off):
        for dx in (-off, off):
            vv, uu = np.meshgrid(base + dy, base + dx, indexing="ij")
            acc += eval_fn(uu, vv)
    return np.clip(acc * 0.25, 0.0, 1.0)


def value_noise_2d(uu: np.ndarray, vv: np.ndarray, freq: float, seed_off: float) -> np.ndarray:
    """Vectorized continuous 2D value noise matching EvalDistantDetailSample in bench_scenes.hlsl."""
    def h21(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        x = np.mod(px * 123.34 + seed_off, 1.0)
        y = np.mod(py * 456.21 + seed_off * 1.37, 1.0)
        d = x * (x + 45.32) + y * (y + 45.32)
        return np.mod((x + d) * (y + d), 1.0)

    px = uu * freq
    py = vv * freq
    ix = np.floor(px)
    iy = np.floor(py)
    fx = px - ix
    fy = py - iy
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    a = h21(ix, iy)
    b = h21(ix + 1.0, iy)
    c = h21(ix, iy + 1.0)
    d = h21(ix + 1.0, iy + 1.0)
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


def generate_dataset(num_patches: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generates paired (48x48 720p, 72x72 1080p) patches using GPU-matched 2x2 analytic SSAA + BOX."""
    rng = np.random.default_rng(seed)
    lo = np.zeros((num_patches, 48, 48, 3), dtype=np.float32)
    hi = np.zeros((num_patches, 72, 72, 3), dtype=np.float32)

    try:
        fonts = [
            ImageFont.truetype("C:/Windows/Fonts/verdana.ttf", 12),
            ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16),
            ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22),
            ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 14),
        ]
    except Exception:
        fonts = [ImageFont.load_default()]

    for i in range(num_patches):
        kind = i % 6

        if kind == 0:
            # Analytic multi-octave ValueNoise foliage (mirrors EvalDistantDetailSample hill foliage)
            ph1 = rng.uniform(0.0, 25.0)
            ph2 = rng.uniform(0.0, 25.0)
            s_off = rng.uniform(0.0, 50.0)
            has_blobs = (i % 2 == 1)
            blobs = [
                (rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.02, 0.06), rng.uniform(0.02, 0.06),
                 rng.uniform(0, np.pi), rng.uniform([0.10, 0.32, 0.07], [0.56, 0.82, 0.28], size=3).astype(np.float32))
                for _ in range(18)
            ] if has_blobs else []

            def fn_foliage(uu, vv):
                n1 = value_noise_2d(uu + ph1 * 0.01, vv + ph2 * 0.01, 1.8, s_off)
                n2 = value_noise_2d(uu + 0.13, vv + 0.07, 4.5, s_off + 3.1)
                n3 = value_noise_2d(uu + 0.31, vv + 0.19, 10.5, s_off + 7.3)
                leaves = 0.45 * n1 + 0.35 * n2 + 0.20 * n3
                dark_l = np.array([0.06, 0.16, 0.06], dtype=np.float32)
                mid_l  = np.array([0.18, 0.40, 0.12], dtype=np.float32)
                sun_l  = np.array([0.46, 0.68, 0.22], dtype=np.float32)
                t1 = np.clip((leaves - 0.20) / 0.35, 0.0, 1.0)[..., None]
                t2 = np.clip((leaves - 0.38) / 0.34, 0.0, 1.0)[..., None]
                out = (dark_l * (1.0 - t1) + mid_l * t1)
                out = out * (1.0 - t2) + sun_l * t2
                twig = 1.0 - np.clip((np.abs(value_noise_2d(uu, vv, 8.5, s_off + 11.7) - 0.5) - 0.02) / 0.06, 0.0, 1.0)
                out = out * (1.0 - 0.35 * twig[..., None]) + np.array([0.10, 0.09, 0.07], dtype=np.float32) * (0.35 * twig[..., None])
                for cx, cy, rx, ry, ang, lcol in blobs:
                    dx = uu - cx
                    dy = vv - cy
                    u_r = dx * np.cos(ang) + dy * np.sin(ang)
                    v_r = -dx * np.sin(ang) + dy * np.cos(ang)
                    dist = np.sqrt((u_r / rx) ** 2 + (v_r / ry) ** 2)
                    mask = np.clip(1.0 - (dist - 0.85) / 0.25, 0.0, 1.0)[..., None]
                    out = out * (1.0 - mask) + lcol * mask
                return out

            lo[i] = _eval_analytic_2x2_ssaa(fn_foliage, 48)
            hi[i] = _eval_analytic_2x2_ssaa(fn_foliage, 72)

        elif kind == 1:
            # Sunlit distant facades + micro window mullions + 1-2px wires + diamond fence
            sky = rng.uniform([0.16, 0.32, 0.54], [0.68, 0.78, 0.88], size=3).astype(np.float32)
            facade = rng.uniform([0.36, 0.39, 0.43], [0.60, 0.56, 0.50], size=3).astype(np.float32)
            wire_a = rng.uniform(-0.22, 0.22)
            wire_y = rng.uniform(0.15, 0.85)
            has_facade = (i % 2 == 1)
            pan_off = rng.uniform(0.0, 1.0)

            def fn_dist(uu, vv):
                out = sky * (0.75 + 0.25 * vv[..., None])
                if has_facade:
                    mask_f = (vv > 0.22)[..., None]
                    wx = np.mod((uu + pan_off) * 10.0, 1.0)
                    wy = np.mod(vv * 8.5, 1.0)
                    in_win = (wx > 0.22) & (wx < 0.78) & (wy > 0.22) & (wy < 0.76)
                    in_mul = (np.abs(wx - 0.50) < 0.055) | (np.abs(wy - 0.49) < 0.065)
                    glass = np.array([0.16, 0.28, 0.44], dtype=np.float32)
                    mul_c = facade * 0.62
                    bld = np.where(mask_f, facade, out)
                    bld = np.where(mask_f & in_win[..., None], glass, bld)
                    out = np.where(mask_f & in_win[..., None] & in_mul[..., None], mul_c, bld)
                else:
                    # Diamond chain-link fence over sky/foliage
                    d1 = np.abs(np.mod((uu + pan_off) * 4.5 + vv * 2.8, 1.0) - 0.5) * 24.0
                    d2 = np.abs(np.mod((uu + pan_off) * 4.5 - vv * 2.8, 1.0) - 0.5) * 24.0
                    mesh = 1.0 - np.clip((np.minimum(d1, d2) - 0.6) / 0.7, 0.0, 1.0)
                    post = 1.0 - np.clip((np.abs(np.mod((uu + pan_off) * 6.0, 1.0) - 0.5) * 12.0 - 0.8) / 0.8, 0.0, 1.0)
                    metal = np.clip(np.maximum(post, mesh * 0.75), 0.0, 1.0)[..., None]
                    out = out * (1.0 - metal) + np.array([0.76, 0.79, 0.83], dtype=np.float32) * metal
                # Thin 1.4 px overhead wire
                dpx = np.abs(vv - (wire_y + wire_a * (uu - 0.5))) * 72.0
                wm = (1.0 - np.clip((dpx - 0.55) / 0.65, 0.0, 1.0))[..., None]
                return out * (1.0 - wm * 0.9) + np.array([0.07, 0.08, 0.10], dtype=np.float32) * (wm * 0.9)

            lo[i] = _eval_analytic_2x2_ssaa(fn_dist, 48)
            hi[i] = _eval_analytic_2x2_ssaa(fn_dist, 72)

        elif kind == 2:
            # Analytic 3D lit sphere + specular highlight
            c0 = rng.uniform(0.08, 0.25, size=3).astype(np.float32)
            cx, cy = rng.uniform(0.32, 0.68, size=2)
            rad = rng.uniform(0.22, 0.38)
            albedo = rng.uniform([0.20, 0.30, 0.40], [0.95, 0.85, 0.75], size=3).astype(np.float32)

            def fn_3d(uu, vv):
                dx = (uu - cx) / rad
                dy = (vv - cy) / rad
                r2 = dx * dx + dy * dy
                inside = np.clip(1.0 - (np.sqrt(r2) - 0.97) / 0.06, 0.0, 1.0)[..., None]
                nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r2, 1.0)))
                diff = np.clip(dx * 0.5 - dy * 0.5 + nz * 0.707, 0.0, 1.0)[..., None]
                spec = (np.power(np.clip(nz * 0.85 + dx * 0.35 - dy * 0.35, 0.0, 1.0), 32.0) * 0.85)[..., None]
                shaded = np.clip(albedo * (0.18 + 0.82 * diff) + spec, 0.0, 1.0)
                return c0 * (1.0 - inside) + shaded * inside

            lo[i] = _eval_analytic_2x2_ssaa(fn_3d, 48)
            hi[i] = _eval_analytic_2x2_ssaa(fn_3d, 72)

        elif kind == 3:
            # Crisp TrueType UI text & digits
            dark = rng.random() > 0.45
            bg = tuple(int(v) for v in (rng.integers(14, 34, size=3) if dark else rng.integers(228, 250, size=3)))
            fg = tuple(int(v) for v in (rng.integers(220, 252, size=3) if dark else rng.integers(12, 36, size=3)))
            pil = Image.new("RGB", (72, 72), bg)
            drw = ImageDraw.Draw(pil)
            sample_strs = ["FRAME 1920", "60.00 FPS", "0.9412 +12%", "Xeniphs 720p", "pack 42 dogs", "87654.3210"]
            for row in range(3):
                fnt = fonts[rng.integers(0, len(fonts))]
                s = sample_strs[rng.integers(0, len(sample_strs))]
                drw.text((int(rng.integers(1, 8)), row * 23 + int(rng.integers(1, 5))), s, fill=fg, font=fnt)
            hi[i] = np.asarray(pil, dtype=np.float32) / 255.0
            lo[i] = np.asarray(pil.resize((48, 48), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        elif kind == 4:
            # Analytic shallow-angle diagonal bars
            bg = rng.uniform(0.08, 0.24, size=3).astype(np.float32)
            fg = rng.uniform(0.62, 0.88, size=3).astype(np.float32)
            ang = rng.uniform(0.12, 1.40)
            freq = rng.uniform(2.0, 5.5)

            def fn_diag(uu, vv):
                proj = (uu * np.cos(ang) + vv * np.sin(ang)) * freq
                s = np.clip(np.sin(proj * 2.0 * np.pi) * 1.8 + 0.5, 0.0, 1.0)[..., None]
                return bg * (1.0 - s) + fg * s

            lo[i] = _eval_analytic_2x2_ssaa(fn_diag, 48)
            hi[i] = _eval_analytic_2x2_ssaa(fn_diag, 72)

        else:
            # Flat colors & smooth gradients (drift anchor)
            yy, xx = np.mgrid[0:72, 0:72].astype(np.float32) / 72.0
            if i % 12 == 5:
                col = rng.uniform(0.0, 1.0, size=3).astype(np.float32)
                hi[i][:] = col
                lo[i][:] = col
            else:
                c1 = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
                c2 = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
                t_hi = ((xx + yy) * 0.5)[..., None]
                hi[i] = c1 * (1.0 - t_hi) + c2 * t_hi
                y2, x2 = np.mgrid[0:48, 0:48].astype(np.float32) / 48.0
                t_lo = ((x2 + y2) * 0.5)[..., None]
                lo[i] = c1 * (1.0 - t_lo) + c2 * t_lo

    return lo, hi


def sobel_and_laplacian_psnr(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    diff = pred - gt
    gx = diff[:, :, 1:, :] - diff[:, :, :-1, :]
    gy = diff[:, 1:, :, :] - diff[:, :-1, :, :]
    g_mse = max(1e-10, float(0.5 * (np.mean(gx * gx) + np.mean(gy * gy))))
    lap = (diff[:, 1:-1, 1:-1, :] * 4.0 - diff[:, :-2, 1:-1, :] - diff[:, 2:, 1:-1, :]
           - diff[:, 1:-1, :-2, :] - diff[:, 1:-1, 2:, :])
    l_mse = max(1e-10, float(np.mean(lap * lap)))
    return float(10.0 * np.log10(1.0 / g_mse)), float(10.0 * np.log10(1.0 / l_mse))


def compute_ssim_val(a: np.ndarray, b: np.ndarray) -> float:
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    vals = []
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        mu1 = gaussian_filter(x, 1.5, truncate=3.5)
        mu2 = gaussian_filter(y, 1.5, truncate=3.5)
        s1 = np.maximum(0.0, gaussian_filter(x * x, 1.5, truncate=3.5) - mu1 * mu1)
        s2 = np.maximum(0.0, gaussian_filter(y * y, 1.5, truncate=3.5) - mu2 * mu2)
        s12 = gaussian_filter(x * y, 1.5, truncate=3.5) - mu1 * mu2
        m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
        vals.append(float(np.mean(m)))
    return float(np.mean(vals))


def train_model(steps: int, batch_size: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    print("Generating analytic 2x2-SSAA game/UI dataset...", flush=True)
    lo_all, hi_all = generate_dataset(1800, seed=seed)
    lo_train, hi_train = lo_all[:1620], hi_all[:1620]
    lo_val, hi_val = lo_all[1620:], hi_all[1620:]

    print("Computing exact Lanczos2 & EASU 1.5x baselines...", flush=True)
    base_train, min4_train, max4_train = lanczos2_1_5x_with_bounds(lo_train)
    base_val, min4_val, max4_val = lanczos2_1_5x_with_bounds(lo_val)
    easu_val, _, _ = easu_1_5x_with_bounds(lo_val)
    fast_val, _, _ = rcas_forward(easu_val, 0.35)
    base_rcas_train, _, _ = rcas_forward(base_train, 0.35)
    base_rcas_val, _, _ = rcas_forward(base_val, 0.35)

    # Balance gradient weight across high-PSNR game detail (foliage/3D) vs lower-PSNR text/bars
    patch_rms = np.sqrt(np.mean((base_rcas_train - hi_train) ** 2, axis=(1, 2, 3)))
    patch_w = (1.0 / (patch_rms + 0.015)).astype(np.float32)
    patch_w = (patch_w / np.mean(patch_w))[:, None, None, None]

    by, fy_q = build_bilinear_and_submask(48, 72)
    bx, fx_q = build_bilinear_and_submask(48, 72)
    sub_mask = (2.0 * fy_q[:, None] + 2.0 * fx_q[None, :])[None, :, :, None].astype(np.float32)

    params = {
        "w1": (rng.normal(0.0, np.sqrt(2.0 / 27.0), size=(27, 4))).astype(np.float32),
        "b1": np.zeros(4, dtype=np.float32),
        "w2": (rng.normal(0.0, np.sqrt(2.0 / 36.0), size=(36, 4))).astype(np.float32),
        "b2": np.zeros(4, dtype=np.float32),
        "w3": (rng.normal(0.0, np.sqrt(2.0 / 36.0), size=(36, 4))).astype(np.float32),
        "b3": np.zeros(4, dtype=np.float32),
        "w4": (rng.normal(0.0, 0.001, size=(8, 3))).astype(np.float32),
        "b4": np.zeros(3, dtype=np.float32),
    }

    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}

    def forward(x_lo: np.ndarray, base_hi: np.ndarray, mn4: np.ndarray, mx4: np.ndarray, p: dict, quantize_fp16: bool = False):
        if quantize_fp16:
            p = {k: v.astype(np.float16).astype(np.float32) for k, v in p.items()}

        b, h, w, _ = x_lo.shape
        c1 = im2col_3x3(x_lo)
        z1 = (c1 @ p["w1"]).reshape(b, h, w, 4) + p["b1"]
        a1 = np.where(z1 > 0.0, z1, 0.1 * z1)

        c2 = im2col_3x3(a1)
        z2 = (c2 @ p["w2"]).reshape(b, h, w, 4) + p["b2"]
        a2 = np.where(z2 > 0.0, z2, 0.1 * z2)

        c3 = im2col_3x3(a2)
        z3 = (c3 @ p["w3"]).reshape(b, h, w, 4) + p["b3"]
        a3 = np.where(z3 > 0.0, z3, 0.1 * z3) + a1

        u_bi = apply_2d_lift(by, bx, a3)
        u_sub = u_bi * sub_mask
        feat_hi = np.concatenate([u_bi, u_sub], axis=-1)

        _, dh, dw, _ = feat_hi.shape
        feat_flat = feat_hi.reshape(b * dh * dw, 8)
        raw_res = (feat_flat @ p["w4"]).reshape(b, dh, dw, 3)
        lrange = np.max(mx4 - mn4, axis=-1, keepdims=True)
        text_guard = (1.0 - 0.70 * np.clip((lrange - 0.55) * 4.0, 0.0, 1.0)).astype(np.float32)
        res = raw_res * text_guard

        lo_c = np.maximum(0.0, mn4)
        hi_c = np.minimum(1.0, mx4)
        raw_sum = base_hi + res
        cnn_hi = np.clip(raw_sum, lo_c, hi_c)
        cnn_mask = ((raw_sum >= lo_c) & (raw_sum <= hi_c)).astype(np.float32)

        pred, rcas_w, rcas_mask = rcas_forward(cnn_hi, 0.35)
        cache = (c1, z1, a1, c2, z2, c3, z3, a3, feat_flat, raw_res, text_guard, cnn_mask, rcas_w, rcas_mask)
        return pred, cache

    t_start = time.time()
    n_train = lo_train.shape[0]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    psnr_fast = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((fast_val - hi_val) ** 2))))
    gp_fast, lp_fast = sobel_and_laplacian_psnr(fast_val, hi_val)
    ssim_fast_approx = float(np.mean([compute_ssim_val(fast_val[i], hi_val[i]) for i in range(0, len(hi_val), 6)]))

    psnr_l2 = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((base_rcas_val - hi_val) ** 2))))
    gp_l2, lp_l2 = sobel_and_laplacian_psnr(base_rcas_val, hi_val)
    ssim_l2_approx = float(np.mean([compute_ssim_val(base_rcas_val[i], hi_val[i]) for i in range(0, len(hi_val), 6)]))
    best_score = -1e9
    best_params = None

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_train, size=batch_size)
        xb = lo_train[idx]
        bb = base_train[idx]
        mn4b = min4_train[idx]
        mx4b = max4_train[idx]
        pwb = patch_w[idx]
        yb = hi_train[idx]

        pred, cache = forward(xb, bb, mn4b, mx4b, params, quantize_fp16=False)
        c1, z1, a1, c2, z2, c3, z3, a3, feat_flat, raw_res, text_guard, cnn_mask, rcas_w, rcas_mask = cache

        # Per-patch normalized inverse-RMS balanced loss: MSE + L1 + Sobel + Laplacian + MSE(res)
        diff = pred - yb
        n_elem = float(pred.size)
        d_pred = (0.40 * np.sign(diff) + 4.0 * diff) / n_elem

        gx_d = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (yb[:, :, 1:, :] - yb[:, :, :-1, :])
        gy_d = (pred[:, 1:, :, :] - pred[:, :-1, :, :]) - (yb[:, 1:, :, :] - yb[:, :-1, :, :])
        sgx = 0.15 * np.sign(gx_d) / float(gx_d.size)
        sgy = 0.15 * np.sign(gy_d) / float(gy_d.size)
        d_pred[:, :, 1:, :] += sgx
        d_pred[:, :, :-1, :] -= sgx
        d_pred[:, 1:, :, :] += sgy
        d_pred[:, :-1, :, :] -= sgy

        lp_pred = (pred[:, 1:-1, 1:-1, :] * 4.0 - pred[:, :-2, 1:-1, :] - pred[:, 2:, 1:-1, :]
                   - pred[:, 1:-1, :-2, :] - pred[:, 1:-1, 2:, :])
        lp_gt = (yb[:, 1:-1, 1:-1, :] * 4.0 - yb[:, :-2, 1:-1, :] - yb[:, 2:, 1:-1, :]
                 - yb[:, 1:-1, :-2, :] - yb[:, 1:-1, 2:, :])
        slp = 0.10 * np.sign(lp_pred - lp_gt) / float(lp_pred.size)
        d_pred[:, 1:-1, 1:-1, :] += 4.0 * slp
        d_pred[:, :-2, 1:-1, :] -= slp
        d_pred[:, 2:, 1:-1, :] -= slp
        d_pred[:, 1:-1, :-2, :] -= slp
        d_pred[:, 1:-1, 2:, :] -= slp
        d_pred *= pwb

        # Backprop through RCAS -> strict [min4, max4] clamp -> text guard + 0.30*MSE(res)
        d_cnn = rcas_backward(d_pred, rcas_w, rcas_mask) * cnn_mask
        d_raw_res = d_cnn * text_guard

        b, dh, dw, _ = pred.shape
        d_res_flat = d_raw_res.reshape(b * dh * dw, 3) + (0.60 / float(raw_res.size)) * raw_res.reshape(b * dh * dw, 3)
        dw4 = feat_flat.T @ d_res_flat + 1e-5 * params["w4"]
        db4 = np.zeros_like(params["b4"])  # pinned 0.0
        d_feat = (d_res_flat @ params["w4"].T).reshape(b, dh, dw, 8)

        du_bi = d_feat[..., 0:4] + d_feat[..., 4:8] * sub_mask
        da3 = apply_2d_lift(by.T, bx.T, du_bi)

        da1_skip = da3
        dz3 = da3 * np.where(z3 > 0.0, 1.0, 0.1).astype(np.float32)
        _, lh, lw, _ = a3.shape
        dz3_flat = dz3.reshape(b * lh * lw, 4)
        dw3 = c3.T @ dz3_flat + 1e-5 * params["w3"]
        db3 = np.sum(dz3_flat, axis=0)
        da2 = col2im_3x3(dz3_flat @ params["w3"].T, b, lh, lw, 4)

        dz2 = da2 * np.where(z2 > 0.0, 1.0, 0.1).astype(np.float32)
        dz2_flat = dz2.reshape(b * lh * lw, 4)
        dw2 = c2.T @ dz2_flat + 1e-5 * params["w2"]
        db2 = np.sum(dz2_flat, axis=0)
        da1 = col2im_3x3(dz2_flat @ params["w2"].T, b, lh, lw, 4) + da1_skip

        dz1 = da1 * np.where(z1 > 0.0, 1.0, 0.1).astype(np.float32)
        dz1_flat = dz1.reshape(b * lh * lw, 4)
        dw1 = c1.T @ dz1_flat + 1e-5 * params["w1"]
        db1 = np.sum(dz1_flat, axis=0)

        grads = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3, "w4": dw4, "b4": db4}
        lr = 3.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / float(steps))))

        for k in params:
            g = np.clip(grads[k], -1.0, 1.0)
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g * g)
            m_hat = m_adam[k] / (1.0 - beta1 ** step)
            v_hat = v_adam[k] / (1.0 - beta2 ** step)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % 40 == 0 or step == steps:
            val_pred, _ = forward(lo_val, base_val, min4_val, max4_val, params, quantize_fp16=True)
            psnr_cnn = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((val_pred - hi_val) ** 2))))
            gp_cnn, lp_cnn = sobel_and_laplacian_psnr(val_pred, hi_val)
            ssim_cur = float(np.mean([compute_ssim_val(val_pred[i], hi_val[i]) for i in range(0, len(hi_val), 6)]))
            d_psnr_f = psnr_cnn - psnr_fast
            d_gp_f = gp_cnn - gp_fast
            d_lp_f = lp_cnn - lp_fast
            d_ssim_f = ssim_cur - ssim_fast_approx
            d_psnr_l2 = psnr_cnn - psnr_l2
            d_gp_l2 = gp_cnn - gp_l2
            d_lp_l2 = lp_cnn - lp_l2
            d_ssim_l2 = ssim_cur - ssim_l2_approx
            score = d_psnr_l2 + d_gp_l2 + d_lp_l2 + 150.0 * d_ssim_l2
            if score > best_score:
                best_score = score
                best_params = {k: v.copy() for k, v in params.items()}
            print(
                f"Step {step:3d}/{steps}: vs Fast=({d_psnr_f:+.3f}, {d_gp_f:+.3f}, {d_lp_f:+.3f}, SSIM {d_ssim_f:+.5f}) | "
                f"vs L2=({d_psnr_l2:+.3f}, {d_gp_l2:+.3f}, {d_lp_l2:+.3f}, SSIM {d_ssim_l2:+.5f})",
                flush=True,
            )

    final_p = best_params if best_params is not None else params
    val_pred, _ = forward(lo_val, base_val, min4_val, max4_val, final_p, quantize_fp16=True)
    ssim_base = float(np.mean([compute_ssim_val(fast_val[i], hi_val[i]) for i in range(0, len(hi_val), 3)]))
    ssim_l2 = float(np.mean([compute_ssim_val(base_rcas_val[i], hi_val[i]) for i in range(0, len(hi_val), 3)]))
    ssim_cnn = float(np.mean([compute_ssim_val(val_pred[i], hi_val[i]) for i in range(0, len(hi_val), 3)]))

    kind_names = ["foliage", "bld/fence/wire", "3d_sphere", "text", "diag_bars", "flat"]
    for k, knm in enumerate(kind_names):
        sl = slice(k, len(hi_val), 6)
        p_f = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((fast_val[sl] - hi_val[sl]) ** 2))))
        p_l = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((base_rcas_val[sl] - hi_val[sl]) ** 2))))
        p_c = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((val_pred[sl] - hi_val[sl]) ** 2))))
        gf, lf = sobel_and_laplacian_psnr(fast_val[sl], hi_val[sl])
        gl, ll = sobel_and_laplacian_psnr(base_rcas_val[sl], hi_val[sl])
        gc, lc = sobel_and_laplacian_psnr(val_pred[sl], hi_val[sl])
        print(
            f"  {knm:14s}: vs Fast=({p_c - p_f:+.3f}, {gc - gf:+.3f}, {lc - lf:+.3f}) | "
            f"vs L2=({p_c - p_l:+.3f}, {gc - gl:+.3f}, {lc - ll:+.3f})",
            flush=True,
        )

    flat_lo = np.stack([np.full((48, 48, 3), v, dtype=np.float32) for v in (0.0, 0.5, 1.0)], axis=0)
    flat_b, flat_mn, flat_mx = lanczos2_1_5x_with_bounds(flat_lo)
    flat_fast, _, _ = rcas_forward(flat_b, 0.35)
    flat_pred, _ = forward(flat_lo, flat_b, flat_mn, flat_mx, final_p, quantize_fp16=True)
    flat_err = float(np.max(np.abs(flat_pred - flat_fast)))

    print(f"Validation SSIM: Fast={ssim_base:.5f} | L2+RCAS={ssim_l2:.5f} -> CNN+RCAS(FP16)={ssim_cnn:.5f} (vs Fast {ssim_cnn - ssim_base:+.5f}, vs L2 {ssim_cnn - ssim_l2:+.5f})", flush=True)
    print(f"Flat input max residual drift (FP16): {flat_err:.6f} ({flat_err * 255:.3f}/255)", flush=True)
    print(f"Training completed in {time.time() - t_start:.1f}s", flush=True)

    return {k: v.astype(np.float16).astype(np.float32) for k, v in final_p.items()}


def export_header(params: dict, out_path: Path) -> None:
    def format_f4_array(arr: list[tuple[float, float, float, float]]) -> str:
        lines = []
        for idx, (a, b, c, d) in enumerate(arr):
            lines.append(f"    {{{a:.8e}f, {b:.8e}f, {c:.8e}f, {d:.8e}f}}" + ("," if idx + 1 < len(arr) else ""))
        return "\n".join(lines)

    w1_list = []
    w1 = params["w1"].reshape(9, 3, 4)
    for tap in range(9):
        for cin in range(3):
            v = w1[tap, cin, :]
            w1_list.append((float(v[0]), float(v[1]), float(v[2]), float(v[3])))
    b1 = params["b1"]
    b1_list = [(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]))]

    def pack_4to4(w_raw: np.ndarray, b_raw: np.ndarray):
        w = w_raw.reshape(9, 4, 4)
        wl = []
        for tap in range(9):
            for ic in range(4):
                v = w[tap, ic, :]
                wl.append((float(v[0]), float(v[1]), float(v[2]), float(v[3])))
        bl = [(float(b_raw[0]), float(b_raw[1]), float(b_raw[2]), float(b_raw[3]))]
        return wl, bl

    w2_list, b2_list = pack_4to4(params["w2"], params["b2"])
    w3_list, b3_list = pack_4to4(params["w3"], params["b3"])

    w4_list = []
    w4 = params["w4"].reshape(8, 3)
    for idx in range(8):
        v = w4[idx, :]
        w4_list.append((float(v[0]), float(v[1]), float(v[2]), 0.0))
    b4 = params["b4"]
    b4_list = [(float(b4[0]), float(b4[1]), float(b4[2]), 0.0)]
    pad_list = [(0.0, 0.0, 0.0, 0.0)] * 17

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""#pragma once
// Auto-generated by src/tools/train_cnn.py (FP16-quantized weights for C^0 EASU-residual CNN + RCAS)
#include <cstdint>

namespace xeniphs {{

struct alignas(16) CnnFloat4 {{
    float x, y, z, w;
}};

struct alignas(256) CnnWeightsCB {{
    CnnFloat4 w1[27];
    CnnFloat4 b1[1];
    CnnFloat4 w2[36];
    CnnFloat4 b2[1];
    CnnFloat4 w3[36];
    CnnFloat4 b3[1];
    CnnFloat4 w4[8];
    CnnFloat4 b4[1];
    CnnFloat4 _pad[17];
}};

static_assert(sizeof(CnnWeightsCB) == 2048, "CnnWeightsCB must be 2048 bytes");

inline constexpr CnnWeightsCB kGameDetailCnnWeights = {{
  {{
{format_f4_array(w1_list)}
  }},
  {{
{format_f4_array(b1_list)}
  }},
  {{
{format_f4_array(w2_list)}
  }},
  {{
{format_f4_array(b2_list)}
  }},
  {{
{format_f4_array(w3_list)}
  }},
  {{
{format_f4_array(b3_list)}
  }},
  {{
{format_f4_array(w4_list)}
  }},
  {{
{format_f4_array(b4_list)}
  }},
  {{
{format_f4_array(pad_list)}
  }}
}};

}} // namespace xeniphs
"""
    out_path.write_text(header, encoding="utf-8")
    print(f"Wrote {out_path} ({len(header)} bytes, 2048 CB bytes)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="src/upscaler/cnn_weights.h")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    params = train_model(args.steps, args.batch_size, args.seed)
    export_header(params, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
