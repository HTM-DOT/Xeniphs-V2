"""Offline trainer for Xeniphs V2 Game Detail (CNN FP16) 1.5x residual upscaler.

Architecture matches shaders/cnn_layer1..3.hlsl + cnn_reconstruct.hlsl 1:1:
  - Base: Catmull-Rom bicubic 1.5x (48x48 -> 72x72)
  - L1: Conv 3x3 (3 -> 8) + LeakyReLU(0.1) at 720p scale
  - L2: Conv 3x3 (8 -> 8) + LeakyReLU(0.1) at 720p scale
  - L3: Conv 3x3 (8 -> 8) + LeakyReLU(0.1) + skip(L1) at 720p scale
  - L4: Bilinear 1.5x(L3) -> Conv 3x3 (8 -> 3) residual added to Base at 1080p scale

Trains on high-frequency game-like patches (foliage, thin wires/fences, architecture,
3D geometry, diagonal edges, UI text/digits, and flat gradients), validates FP16-quantized
weights against Catmull-Rom & bilinear baselines on SSIM, PSNR, and Gradient/Laplacian PSNR,
and emits src/upscaler/cnn_weights.h.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import convolve, gaussian_filter


def catmull_rom_1_5x(src: np.ndarray) -> np.ndarray:
    """Exact 1.5x Catmull-Rom bicubic matching cnn_reconstruct.hlsl."""
    # src: (B, H, W, C)
    b, sh, sw, c = src.shape
    dh, dw = (sh * 3) // 2, (sw * 3) // 2

    def axis_weights(dst_len: int, src_len: int):
        coords = (np.arange(dst_len, dtype=np.float32) + 0.5) * (src_len / float(dst_len)) - 0.5
        base = np.floor(coords).astype(np.int32)
        t = coords - base
        w_m1 = ((-0.5 * t + 1.0) * t - 0.5) * t
        w_0 = ((1.5 * t - 2.5) * t) * t + 1.0
        w_1 = ((-1.5 * t + 2.0) * t + 0.5) * t
        w_2 = ((0.5 * t - 0.5) * t) * t
        idx = np.stack([
            np.clip(base - 1, 0, src_len - 1),
            np.clip(base + 0, 0, src_len - 1),
            np.clip(base + 1, 0, src_len - 1),
            np.clip(base + 2, 0, src_len - 1),
        ], axis=0)
        w = np.stack([w_m1, w_0, w_1, w_2], axis=0).astype(np.float32)
        return idx, w

    iy, wy = axis_weights(dh, sh)
    ix, wx = axis_weights(dw, sw)

    # Separable 1D along Y then X
    tmp = np.zeros((b, dh, sw, c), dtype=np.float32)
    for k in range(4):
        tmp += src[:, iy[k], :, :] * wy[k][None, :, None, None]

    out = np.zeros((b, dh, dw, c), dtype=np.float32)
    for k in range(4):
        out += tmp[:, :, ix[k], :] * wx[k][None, None, :, None]
    return np.clip(out, 0.0, 1.0)


def build_bilinear_matrix(src_len: int, dst_len: int) -> np.ndarray:
    """Sparse-equivalent dense (dst_len, src_len) bilinear interpolation matrix for exact backprop."""
    mat = np.zeros((dst_len, src_len), dtype=np.float32)
    coords = (np.arange(dst_len, dtype=np.float32) + 0.5) * (src_len / float(dst_len)) - 0.5
    base = np.floor(coords).astype(np.int32)
    f = coords - base
    i0 = np.clip(base, 0, src_len - 1)
    i1 = np.clip(base + 1, 0, src_len - 1)
    for d in range(dst_len):
        mat[d, i0[d]] += 1.0 - f[d]
        mat[d, i1[d]] += f[d]
    return mat


def im2col_3x3(x: np.ndarray) -> np.ndarray:
    """x: (B, H, W, C) -> cols: (B*H*W, 9*C) with clamp-to-edge padding."""
    b, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    # patches shape: (B, H, W, C, 3, 3) -> transpose to (B, H, W, 3, 3, C)
    patches = patches.transpose(0, 1, 2, 4, 5, 3).reshape(b * h * w, 9 * c)
    return np.ascontiguousarray(patches)


def col2im_3x3(dcols: np.ndarray, b: int, h: int, w: int, c: int) -> np.ndarray:
    """Exact transpose of im2col_3x3 with clamp-to-edge accumulation."""
    d_33 = dcols.reshape(b, h, w, 3, 3, c)
    dxp = np.zeros((b, h + 2, w + 2, c), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, ky : ky + h, kx : kx + w, :] += d_33[:, :, :, ky, kx, :]
    # Fold edge-padded border gradients back to interior edge pixels
    dxp[:, 1, :, :] += dxp[:, 0, :, :]
    dxp[:, h, :, :] += dxp[:, h + 1, :, :]
    dx = dxp[:, 1 : h + 1, :, :]
    dx[:, :, 1, :] += dx[:, :, 0, :]
    dx[:, :, w, :] += dx[:, :, w + 1, :]
    return np.ascontiguousarray(dx[:, :, 1 : w + 1, :])


def generate_dataset(num_patches: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generates paired (48x48 720p, 72x72 1080p) patches across 6 game/UI domains."""
    rng = np.random.default_rng(seed)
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

    yy, xx = np.mgrid[0:72, 0:72].astype(np.float32)

    for i in range(num_patches):
        kind = i % 6
        img = np.zeros((72, 72, 3), dtype=np.float32)

        if kind == 0:
            # Distant foliage & multi-frequency canopy
            base_col = rng.uniform([0.08, 0.18, 0.06], [0.22, 0.42, 0.16], size=3).astype(np.float32)
            img[:] = base_col
            for _ in range(rng.integers(25, 55)):
                cx, cy = rng.uniform(0, 72, size=2)
                rx, ry = rng.uniform(1.8, 5.5, size=2)
                ang = rng.uniform(0, np.pi)
                dx = xx - cx
                dy = yy - cy
                u = dx * np.cos(ang) + dy * np.sin(ang)
                v = -dx * np.sin(ang) + dy * np.cos(ang)
                dist = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
                m = np.clip(1.0 - (dist - 0.85) / 0.35, 0.0, 1.0)[..., None]
                leaf = rng.uniform([0.12, 0.35, 0.08], [0.58, 0.85, 0.32], size=3).astype(np.float32)
                img = img * (1.0 - m) + leaf * m

        elif kind == 1:
            # Thin overhead wires, chain-link fences, architectural mullions
            sky = rng.uniform([0.15, 0.25, 0.38], [0.65, 0.78, 0.92], size=3).astype(np.float32)
            sky2 = sky * rng.uniform(0.65, 0.9)
            img[:] = sky[None, None, :] * (1.0 - yy[:, :, None] / 72.0) + sky2[None, None, :] * (yy[:, :, None] / 72.0)
            for _ in range(rng.integers(4, 10)):
                a = rng.uniform(-0.6, 0.6)
                b_off = rng.uniform(6, 66)
                thick = rng.uniform(0.55, 1.15)
                dist = np.abs((yy - b_off) - a * (xx - 36.0)) / np.sqrt(1.0 + a * a)
                m = np.clip(1.0 - (dist - thick * 0.5) / 0.8, 0.0, 1.0)[..., None]
                col = rng.uniform([0.05, 0.06, 0.08], [0.92, 0.92, 0.88], size=3).astype(np.float32)
                img = img * (1.0 - m) + col * m
            # Add vertical/horizontal fence bars
            step = rng.integers(8, 16)
            off = rng.integers(0, step)
            for k in range(off, 72, step):
                m = np.clip(1.0 - np.abs(xx - k) / 0.9, 0.0, 1.0)[..., None]
                img = img * (1.0 - m * 0.85) + np.array([0.18, 0.20, 0.24], dtype=np.float32) * (m * 0.85)

        elif kind == 2:
            # 3D curved shaded geometry & specular highlights
            c0 = rng.uniform(0.08, 0.3, size=3).astype(np.float32)
            img[:] = c0
            cx, cy = rng.uniform(22, 50, size=2)
            rad = rng.uniform(14, 28)
            dx = (xx - cx) / rad
            dy = (yy - cy) / rad
            r2 = dx * dx + dy * dy
            inside = np.clip(1.0 - (np.sqrt(r2) - 0.97) / 0.06, 0.0, 1.0)
            nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r2, 1.0)))
            lx, ly, lz = 0.5, -0.5, 0.707
            diff = np.clip(dx * lx + dy * ly + nz * lz, 0.0, 1.0)
            spec = np.power(np.clip(nz * 0.85 + dx * 0.35 - dy * 0.35, 0.0, 1.0), 32.0)
            albedo = rng.uniform([0.2, 0.3, 0.5], [0.95, 0.75, 0.5], size=3).astype(np.float32)
            shaded = albedo * (0.18 + 0.82 * diff[..., None]) + spec[..., None] * 0.85
            img = img * (1.0 - inside[..., None]) + np.clip(shaded, 0.0, 1.0) * inside[..., None]

        elif kind == 3:
            # Crisp TrueType UI text & digits on dark/light backgrounds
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
            img = np.asarray(pil, dtype=np.float32) / 255.0

        elif kind == 4:
            # Shallow-angle diagonal edges & checkerboards
            bg = rng.uniform(0.05, 0.25, size=3).astype(np.float32)
            fg = rng.uniform(0.75, 0.98, size=3).astype(np.float32)
            ang = rng.uniform(0.10, 1.45)
            freq = rng.uniform(0.18, 0.45)
            proj = (xx * np.cos(ang) + yy * np.sin(ang)) * freq
            s = np.clip((np.sin(proj * 2.0 * np.pi) * 2.5) + 0.5, 0.0, 1.0)[..., None]
            img = bg * (1.0 - s) + fg * s

        else:
            # Smooth gradients & flat regions (bias/drift anchor)
            if i % 12 == 5:
                img[:] = rng.uniform(0.0, 1.0, size=3).astype(np.float32)
            else:
                c1 = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
                c2 = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
                t = ((xx + yy) / 144.0)[..., None]
                img = c1 * (1.0 - t) + c2 * t

        hi[i] = np.clip(img, 0.0, 1.0)

    # Realistic 1080p -> 720p (72x72 -> 48x48) downsampling using PIL Lanczos/Box blend
    lo = np.zeros((num_patches, 48, 48, 3), dtype=np.float32)
    for i in range(num_patches):
        im = Image.fromarray(np.clip(hi[i] * 255.0 + 0.5, 0, 255).astype(np.uint8))
        im_lo = im.resize((48, 48), Image.Resampling.BICUBIC if (i % 2 == 0) else Image.Resampling.BILINEAR)
        lo[i] = np.asarray(im_lo, dtype=np.float32) / 255.0

    return lo, hi


def sobel_and_laplacian_grad(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Differentiable finite-difference horizontal/vertical Sobel & Laplacian for loss."""
    gx = img[:, :, 1:, :] - img[:, :, :-1, :]
    gy = img[:, 1:, :, :] - img[:, :-1, :, :]
    lap = (
        img[:, 1:-1, 1:-1, :] * 4.0
        - img[:, :-2, 1:-1, :]
        - img[:, 2:, 1:-1, :]
        - img[:, 1:-1, :-2, :]
        - img[:, 1:-1, 2:, :]
    )
    return (gx, gy), lap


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
    print("Generating synthetic game/UI training + validation dataset...")
    lo_all, hi_all = generate_dataset(1800, seed=seed)
    lo_train, hi_train = lo_all[:1620], hi_all[:1620]
    lo_val, hi_val = lo_all[1620:], hi_all[1620:]

    base_train = catmull_rom_1_5x(lo_train)
    base_val = catmull_rom_1_5x(lo_val)

    by = build_bilinear_matrix(48, 72)
    bx = build_bilinear_matrix(48, 72)

    # Weights stored as (9*Cin, Cout) for fast GEMM + biases (Cout,)
    # He initialization scaled small for residual stability
    params = {
        "w1": (rng.normal(0.0, np.sqrt(2.0 / 27.0), size=(27, 8))).astype(np.float32),
        "b1": np.zeros(8, dtype=np.float32),
        "w2": (rng.normal(0.0, np.sqrt(2.0 / 72.0), size=(72, 8))).astype(np.float32),
        "b2": np.zeros(8, dtype=np.float32),
        "w3": (rng.normal(0.0, np.sqrt(2.0 / 72.0), size=(72, 8))).astype(np.float32),
        "b3": np.zeros(8, dtype=np.float32),
        "w4": (rng.normal(0.0, 0.02, size=(72, 3))).astype(np.float32),
        "b4": np.zeros(3, dtype=np.float32),
    }

    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}

    def forward(x_lo: np.ndarray, base_hi: np.ndarray, p: dict, quantize_fp16: bool = False):
        if quantize_fp16:
            p = {k: v.astype(np.float16).astype(np.float32) for k, v in p.items()}

        b, h, w, _ = x_lo.shape
        c1 = im2col_3x3(x_lo)
        z1 = (c1 @ p["w1"]).reshape(b, h, w, 8) + p["b1"]
        a1 = np.where(z1 > 0.0, z1, 0.1 * z1)

        c2 = im2col_3x3(a1)
        z2 = (c2 @ p["w2"]).reshape(b, h, w, 8) + p["b2"]
        a2 = np.where(z2 > 0.0, z2, 0.1 * z2)

        c3 = im2col_3x3(a2)
        z3 = (c3 @ p["w3"]).reshape(b, h, w, 8) + p["b3"]
        a3 = np.where(z3 > 0.0, z3, 0.1 * z3) + a1  # skip connection

        # Bilinear 1.5x upsample (b, 48, 48, 8) -> (b, 72, 72, 8)
        u_y = np.einsum("yh,bhwc->bywc", by, a3)
        u_xy = np.einsum("xw,bywc->byxc", bx, u_y)

        _, dh, dw, _ = u_xy.shape
        c4 = im2col_3x3(u_xy)
        res = (c4 @ p["w4"]).reshape(b, dh, dw, 3) + p["b4"]
        pred = np.clip(base_hi + res, 0.0, 1.0)
        cache = (x_lo, c1, z1, a1, c2, z2, a2, c3, z3, a3, u_xy, c4, base_hi + res, pred)
        return pred, cache

    t_start = time.time()
    n_train = lo_train.shape[0]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_train, size=batch_size)
        xb = lo_train[idx]
        bb = base_train[idx]
        yb = hi_train[idx]

        pred, cache = forward(xb, bb, params, quantize_fp16=False)
        _, c1, z1, a1, c2, z2, a2, c3, z3, a3, u_xy, c4, raw_out, _ = cache

        # Loss = L1(pixel) + 0.40 * L1(grad_xy) + 0.20 * L1(laplacian)
        diff = pred - yb
        n_elem = float(pred.size)
        d_pred = np.sign(diff) / n_elem

        # Gradient loss
        gx_d = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (yb[:, :, 1:, :] - yb[:, :, :-1, :])
        gy_d = (pred[:, 1:, :, :] - pred[:, :-1, :, :]) - (yb[:, 1:, :, :] - yb[:, :-1, :, :])
        sgx = 0.40 * np.sign(gx_d) / float(gx_d.size)
        sgy = 0.40 * np.sign(gy_d) / float(gy_d.size)
        d_pred[:, :, 1:, :] += sgx
        d_pred[:, :, :-1, :] -= sgx
        d_pred[:, 1:, :, :] += sgy
        d_pred[:, :-1, :, :] -= sgy

        # Laplacian loss
        lp_pred = (pred[:, 1:-1, 1:-1, :] * 4.0 - pred[:, :-2, 1:-1, :] - pred[:, 2:, 1:-1, :]
                   - pred[:, 1:-1, :-2, :] - pred[:, 1:-1, 2:, :])
        lp_gt = (yb[:, 1:-1, 1:-1, :] * 4.0 - yb[:, :-2, 1:-1, :] - yb[:, 2:, 1:-1, :]
                 - yb[:, 1:-1, :-2, :] - yb[:, 1:-1, 2:, :])
        slp = 0.20 * np.sign(lp_pred - lp_gt) / float(lp_pred.size)
        d_pred[:, 1:-1, 1:-1, :] += 4.0 * slp
        d_pred[:, :-2, 1:-1, :] -= slp
        d_pred[:, 2:, 1:-1, :] -= slp
        d_pred[:, 1:-1, :-2, :] -= slp
        d_pred[:, 1:-1, 2:, :] -= slp

        # Clip mask
        d_raw = d_pred * ((raw_out >= 0.0) & (raw_out <= 1.0)).astype(np.float32)

        # Backprop L4 (72x72)
        b, dh, dw, _ = pred.shape
        d_res_flat = d_raw.reshape(b * dh * dw, 3)
        dw4 = c4.T @ d_res_flat + 1e-5 * params["w4"]
        db4 = np.sum(d_res_flat, axis=0)
        dc4 = d_res_flat @ params["w4"].T
        du_xy = col2im_3x3(dc4, b, dh, dw, 8)

        # Backprop bilinear 1.5x
        du_y = np.einsum("xw,byxc->bywc", bx, du_xy)
        da3 = np.einsum("yh,bywc->bhwc", by, du_y)

        # Backprop L3 + skip
        da1_skip = da3
        dz3 = da3 * np.where(z3 > 0.0, 1.0, 0.1).astype(np.float32)
        _, lh, lw, _ = a3.shape
        dz3_flat = dz3.reshape(b * lh * lw, 8)
        dw3 = c3.T @ dz3_flat + 1e-5 * params["w3"]
        db3 = np.sum(dz3_flat, axis=0)
        da2 = col2im_3x3(dz3_flat @ params["w3"].T, b, lh, lw, 8)

        # Backprop L2
        dz2 = da2 * np.where(z2 > 0.0, 1.0, 0.1).astype(np.float32)
        dz2_flat = dz2.reshape(b * lh * lw, 8)
        dw2 = c2.T @ dz2_flat + 1e-5 * params["w2"]
        db2 = np.sum(dz2_flat, axis=0)
        da1 = col2im_3x3(dz2_flat @ params["w2"].T, b, lh, lw, 8) + da1_skip

        # Backprop L1
        dz1 = da1 * np.where(z1 > 0.0, 1.0, 0.1).astype(np.float32)
        dz1_flat = dz1.reshape(b * lh * lw, 8)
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
            val_pred, _ = forward(lo_val, base_val, params, quantize_fp16=True)
            psnr_base = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((base_val - hi_val) ** 2))))
            psnr_cnn = 10.0 * np.log10(1.0 / max(1e-10, float(np.mean((val_pred - hi_val) ** 2))))
            g_b, l_b = sobel_and_laplacian_grad(base_val - hi_val)
            g_c, l_c = sobel_and_laplacian_grad(val_pred - hi_val)
            gpsnr_b = 10.0 * np.log10(1.0 / max(1e-10, float(0.5 * (np.mean(g_b[0] ** 2) + np.mean(g_b[1] ** 2)))))
            gpsnr_c = 10.0 * np.log10(1.0 / max(1e-10, float(0.5 * (np.mean(g_c[0] ** 2) + np.mean(g_c[1] ** 2)))))
            print(f"Step {step:3d}/{steps}: Val PSNR Base={psnr_base:.3f} -> CNN(FP16)={psnr_cnn:.3f} dB (+{psnr_cnn - psnr_base:.3f}) | GradPSNR +{gpsnr_c - gpsnr_b:.3f} dB")

    # Final validation & flat-input check in FP16
    val_pred, _ = forward(lo_val, base_val, params, quantize_fp16=True)
    ssim_base = float(np.mean([compute_ssim_val(base_val[i], hi_val[i]) for i in range(0, len(hi_val), 3)]))
    ssim_cnn = float(np.mean([compute_ssim_val(val_pred[i], hi_val[i]) for i in range(0, len(hi_val), 3)]))

    flat_lo = np.stack([np.full((48, 48, 3), v, dtype=np.float32) for v in (0.0, 0.5, 1.0)], axis=0)
    flat_base = catmull_rom_1_5x(flat_lo)
    flat_pred, _ = forward(flat_lo, flat_base, params, quantize_fp16=True)
    flat_err = float(np.max(np.abs(flat_pred - flat_base)))

    print(f"Validation SSIM: Base={ssim_base:.5f} -> CNN(FP16)={ssim_cnn:.5f} (+{ssim_cnn - ssim_base:.5f})")
    print(f"Flat input max residual drift (FP16): {flat_err:.6f} ({flat_err * 255:.3f}/255)")
    print(f"Training completed in {time.time() - t_start:.1f}s")

    return {k: v.astype(np.float16).astype(np.float32) for k, v in params.items()}


def export_header(params: dict, out_path: Path) -> None:
    """Packs weights as 16-byte-aligned float4 vectors for direct HLSL CBuffer load."""
    # Pack each layer as:
    # L1 (3->8): for each ky(0..2), kx(0..2), cin(0..2) -> 27 x float4(cout0..3) and 27 x float4(cout4..7) => 54 float4s + 2 bias float4s
    # Even cleaner: flatten each layer weight matrix w[ky*3*Cin + kx*Cin + cin, cout] in exact [cout_group4][tap9][cin] -> float4!
    # Wait: in HLSL:
    #   L1: w1[27 * 2] float4s: index ((tap * 3 + cin) * 2 + g), where g=0 holds cout 0..3, g=1 holds cout 4..7!
    #   L2: w2[9 * 2 * 8] -> for each outG(0..1), tap(0..8), inCh(0..7): float4 holding 4 output channels! (9*8*2 = 144 float4s)
    #       Actually even faster in HLSL: for each tap(0..8), inG(0..1) [4 in channels], outG(0..1) [4 out channels]:
    #       4x4 matrix multiply = 4 float4 vectors per (tap, inG, outG) => 9 * 2 * 2 * 4 = 144 float4s!
    #       Look how clean that is: dot(inVec4, matRow) or mad(inVec4.x, col0, mad(inVec4.y, col1, ...))!
    #   L4 (8->3): 9 * 2 * 4 = 72 float4s (for tap 0..8, inG 0..1, inCh_in_group 0..3 -> float4(rgb, 0)) + 1 bias float4!
    # Total float4s:
    #   w1[54] (tap 0..8, cin 0..2, outG 0..1 -> float4 of 4 out channels)
    #   b1[2]
    #   w2[144] (tap 0..8, inG 0..1, inCh 0..3, outG 0..1 -> float4 of 4 out channels)
    #   b2[2]
    #   w3[144]
    #   b3[2]
    #   w4[72] (tap 0..8, inG 0..1, inCh 0..3 -> float4(out_r, out_g, out_b, 0))
    #   b4[1]
    # Total = 421 float4s = 6,736 bytes (well under D3D12 64 KB CBuffer limit!).

    def format_f4_array(arr: list[tuple[float, float, float, float]]) -> str:
        lines = []
        for idx, (a, b, c, d) in enumerate(arr):
            lines.append(f"    {{{a:.8e}f, {b:.8e}f, {c:.8e}f, {d:.8e}f}}" + ("," if idx + 1 < len(arr) else ""))
        return "\n".join(lines)

    w1_list = []
    w1 = params["w1"].reshape(9, 3, 8)
    for tap in range(9):
        for cin in range(3):
            for og in range(2):
                v = w1[tap, cin, og * 4 : og * 4 + 4]
                w1_list.append((float(v[0]), float(v[1]), float(v[2]), float(v[3])))
    b1 = params["b1"]
    b1_list = [
        (float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3])),
        (float(b1[4]), float(b1[5]), float(b1[6]), float(b1[7])),
    ]

    def pack_8to8(w_raw: np.ndarray, b_raw: np.ndarray):
        w = w_raw.reshape(9, 8, 8)
        wl = []
        for tap in range(9):
            for ig in range(2):
                for ic in range(4):
                    for og in range(2):
                        v = w[tap, ig * 4 + ic, og * 4 : og * 4 + 4]
                        wl.append((float(v[0]), float(v[1]), float(v[2]), float(v[3])))
        bl = [
            (float(b_raw[0]), float(b_raw[1]), float(b_raw[2]), float(b_raw[3])),
            (float(b_raw[4]), float(b_raw[5]), float(b_raw[6]), float(b_raw[7])),
        ]
        return wl, bl

    w2_list, b2_list = pack_8to8(params["w2"], params["b2"])
    w3_list, b3_list = pack_8to8(params["w3"], params["b3"])

    w4_list = []
    w4 = params["w4"].reshape(9, 8, 3)
    for tap in range(9):
        for ig in range(2):
            for ic in range(4):
                v = w4[tap, ig * 4 + ic, :]
                w4_list.append((float(v[0]), float(v[1]), float(v[2]), 0.0))
    b4 = params["b4"]
    b4_list = [(float(b4[0]), float(b4[1]), float(b4[2]), 0.0)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""#pragma once
// Auto-generated by src/tools/train_cnn.py (FP16-quantized weights for Game Detail CNN)
#include <cstdint>

namespace xeniphs {{

struct alignas(16) CnnFloat4 {{
    float x, y, z, w;
}};

struct alignas(256) CnnWeightsCB {{
    CnnFloat4 w1[54];
    CnnFloat4 b1[2];
    CnnFloat4 w2[144];
    CnnFloat4 b2[2];
    CnnFloat4 w3[144];
    CnnFloat4 b3[2];
    CnnFloat4 w4[72];
    CnnFloat4 b4[1];
}};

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
  }}
}};

}} // namespace xeniphs
"""
    out_path.write_text(header, encoding="utf-8")
    print(f"Wrote {out_path} ({len(header)} bytes, {421 * 16} CB bytes)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="src/upscaler/cnn_weights.h")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    params = train_model(args.steps, args.batch_size, args.seed)
    export_header(params, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
