import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def compute_ssim_channel(img1: np.ndarray, img2: np.ndarray) -> tuple[float, float]:
    """Wang et al. 2004 SSIM (11x11 Gaussian sigma=1.5, L=255) returning (ssim_mean, cs_mean)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = gaussian_filter(img1, sigma=1.5, truncate=3.5)
    mu2 = gaussian_filter(img2, sigma=1.5, truncate=3.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, gaussian_filter(img1 * img1, sigma=1.5, truncate=3.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, gaussian_filter(img2 * img2, sigma=1.5, truncate=3.5) - mu2_sq)
    sigma12 = gaussian_filter(img1 * img2, sigma=1.5, truncate=3.5) - mu1_mu2

    l_map = (2.0 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)
    cs_map = (2.0 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = l_map * cs_map
    return float(np.mean(ssim_map)), float(np.mean(cs_map))


def compute_ssim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    vals = [compute_ssim_channel(a[:, :, c], b[:, :, c])[0] for c in range(3)]
    return float(np.mean(vals))


def compute_msssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    ya = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
    yb = 0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]

    mcs = []
    last_ssim = 0.0
    for i, w in enumerate(weights):
        ssim_val, cs_val = compute_ssim_channel(ya, yb)
        mcs.append(max(1e-6, cs_val))
        last_ssim = max(1e-6, ssim_val)
        if i < len(weights) - 1:
            h, wd = ya.shape
            h2, w2 = (h // 2) * 2, (wd // 2) * 2
            ya = 0.25 * (ya[:h2:2, :w2:2] + ya[1:h2:2, :w2:2] + ya[:h2:2, 1:w2:2] + ya[1:h2:2, 1:w2:2])
            yb = 0.25 * (yb[:h2:2, :w2:2] + yb[1:h2:2, :w2:2] + yb[:h2:2, 1:w2:2] + yb[1:h2:2, 1:w2:2])

    prod = 1.0
    for i in range(len(weights) - 1):
        prod *= mcs[i] ** weights[i]
    prod *= last_ssim ** weights[-1]
    return float(prod)


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def make_critic_comparison(
    native_path: Path,
    upscaled_path: Path,
    out_path: Path,
    title: str,
    crop_box: tuple[int, int, int, int],
) -> None:
    """Builds a 1920x1080 side-by-side + 3x nearest-neighbor zoom comparison frame."""
    nat = Image.open(native_path).convert("RGB")
    ups = Image.open(upscaled_path).convert("RGB")

    canvas = Image.new("RGB", (1920, 1080), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Top half: left = Native 1080p (940x528), right = Upscaled 720p->1080p (940x528)
    nat_small = nat.resize((940, 528), Image.Resampling.LANCZOS)
    ups_small = ups.resize((940, 528), Image.Resampling.LANCZOS)
    canvas.paste(nat_small, (14, 46))
    canvas.paste(ups_small, (966, 46))

    # Bottom half: 3x nearest-neighbor zoom of critical detail region (cx, cy, cw, ch)
    cx, cy, cw, ch = crop_box
    cx = max(0, min(1920 - cw, cx))
    cy = max(0, min(1080 - ch, cy))
    nat_crop = nat.crop((cx, cy, cx + cw, cy + ch))
    ups_crop = ups.crop((cx, cy, cx + cw, cy + ch))

    zw, zh = min(940, cw * 3), min(450, ch * 3)
    nat_zoom = nat_crop.resize((zw, zh), Image.Resampling.NEAREST)
    ups_zoom = ups_crop.resize((zw, zh), Image.Resampling.NEAREST)
    canvas.paste(nat_zoom, (14 + (940 - zw) // 2, 610))
    canvas.paste(ups_zoom, (966 + (940 - zw) // 2, 610))

    # Highlight crop region on top previews
    sx, sy = 940.0 / 1920.0, 528.0 / 1080.0
    rx0, ry0, rx1, ry1 = int(cx * sx), int(cy * sy), int((cx + cw) * sx), int((cy + ch) * sy)
    draw.rectangle([14 + rx0, 46 + ry0, 14 + rx1, 46 + ry1], outline=(56, 189, 248), width=2)
    draw.rectangle([966 + rx0, 46 + ry0, 966 + rx1, 46 + ry1], outline=(74, 222, 128), width=2)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22)
    except Exception:
        font = ImageFont.load_default()

    draw.text((16, 12), f"{title}  |  LEFT: Native 1920x1080", fill=(226, 232, 240), font=font)
    draw.text((968, 12), "RIGHT: Upscaled 720p -> 1080p (Intel Iris Xe)", fill=(74, 222, 128), font=font)
    draw.text((16, 580), f"3x Nearest Zoom (Native) - ROI [{cx},{cy},{cw}x{ch}]", fill=(56, 189, 248), font=font)
    draw.text((968, 580), f"3x Nearest Zoom (Upscaled Iris Xe) - ROI [{cx},{cy},{cw}x{ch}]", fill=(74, 222, 128), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def encode_critic_clip(bench_dir: Path, clip_frames: list[int], ffmpeg_exe: str, out_mp4: Path) -> bool:
    tmp_dir = bench_dir / "critic" / "clip_sbs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    for idx, f in enumerate(clip_frames):
        nat_p = bench_dir / "native" / "clip" / f"clip_{f:04d}.png"
        ups_p = bench_dir / "igpu" / "clip" / f"clip_{f:04d}.png"
        if not nat_p.exists() or not ups_p.exists():
            continue
        nat = Image.open(nat_p).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        ups = Image.open(ups_p).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        frame_img = Image.new("RGB", (1920, 600), (14, 17, 23))
        frame_img.paste(nat, (0, 60))
        frame_img.paste(ups, (960, 60))
        d = ImageDraw.Draw(frame_img)
        d.text((16, 16), f"Native 1080p  (Frame {f:04d})", fill=(226, 232, 240), font=font)
        d.text((976, 16), "Upscaled 720p->1080p Iris Xe  (60 Hz)", fill=(74, 222, 128), font=font)
        frame_img.save(tmp_dir / f"sbs_{idx:04d}.png")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-framerate", "60",
        "-i", str(tmp_dir / "sbs_%04d.png"),
        "-c:v", "libx264",
        "-crf", "14",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0


def run_ocr(ocr_exe: str, manifest: Path, images_dir: Path, out_json: Path) -> dict:
    cmd = [ocr_exe, "--manifest", str(manifest), "--images-dir", str(images_dir), "--out", str(out_json)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OCR failed ({res.returncode}): {res.stderr}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--ocr-exe", required=True)
    ap.add_argument("--ffmpeg", required=True)
    args = ap.parse_args()

    bench_dir = Path(args.bench_dir)
    gt = json.loads((bench_dir / "bench_gt.json").read_text(encoding="utf-8"))
    eval_meta = gt["eval_metadata"]
    hero_frames = gt["hero_frames"]
    clip_frames = gt["clip_frames"]

    categories = ["Motion", "3D_Shapes", "Letters", "Numbers"]
    metrics = {}

    for gpu_tag in ["igpu", "dgpu"]:
        per_cat = {c: {"ssim": [], "msssim": [], "psnr": []} for c in categories}
        for item in eval_meta:
            f = item["frame"]
            sc = item["scenario"]
            nat = load_rgb(bench_dir / "native" / f"frame_{f:04d}.png")
            ups = load_rgb(bench_dir / gpu_tag / f"frame_{f:04d}.png")
            per_cat[sc]["ssim"].append(compute_ssim_rgb(nat, ups))
            per_cat[sc]["msssim"].append(compute_msssim_luma(nat, ups))
            per_cat[sc]["psnr"].append(compute_psnr(nat, ups))

        cat_summary = {}
        all_ssim, all_ms, all_psnr = [], [], []
        for c in categories:
            cat_summary[c] = {
                "ssim": round(float(np.mean(per_cat[c]["ssim"])), 5),
                "ms_ssim": round(float(np.mean(per_cat[c]["msssim"])), 5),
                "psnr_db": round(float(np.mean(per_cat[c]["psnr"])), 3),
            }
            all_ssim.extend(per_cat[c]["ssim"])
            all_ms.extend(per_cat[c]["msssim"])
            all_psnr.extend(per_cat[c]["psnr"])

        metrics[gpu_tag] = {
            "overall": {
                "ssim": round(float(np.mean(all_ssim)), 5),
                "ms_ssim": round(float(np.mean(all_ms)), 5),
                "psnr_db": round(float(np.mean(all_psnr)), 3),
            },
            "per_category": cat_summary,
        }

    # Iris Xe FP16 vs GTX 1650 FP16 equivalence
    eq_ssim, eq_psnr, eq_mad = [], [], []
    for item in eval_meta:
        f = item["frame"]
        a = load_rgb(bench_dir / "igpu" / f"frame_{f:04d}.png")
        b = load_rgb(bench_dir / "dgpu" / f"frame_{f:04d}.png")
        eq_ssim.append(compute_ssim_rgb(a, b))
        eq_psnr.append(compute_psnr(a, b))
        eq_mad.append(float(np.mean(np.abs(a - b))))

    equivalence = {
        "ssim": round(float(np.mean(eq_ssim)), 6),
        "psnr_db": round(float(np.mean(eq_psnr)), 3),
        "mean_abs_delta_255": round(float(np.mean(eq_mad)), 5),
    }

    # OCR evaluation on Native, Iris Xe, GTX 1650
    ocr_native = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "native", bench_dir / "ocr_native.json")
    ocr_igpu = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "igpu", bench_dir / "ocr_igpu.json")
    ocr_dgpu = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "dgpu", bench_dir / "ocr_dgpu.json")

    # 6 Hero comparison frames for blind Visual Critic
    hero_specs = [
        ("critic_01_motion_pan.png",    "Scenario 1: Motion (Pan & High-Contrast Bars)",     (220, 560, 300, 145)),
        ("critic_02_motion_star.png",   "Scenario 1: Motion (Rotating Siemens Star)",        (1140, 380, 300, 145)),
        ("critic_03_3d_shapes.png",     "Scenario 2: 3D Shapes (Sphere, Bevel Cube, Torus)", (780, 380, 310, 145)),
        ("critic_04_letters_dark.png",  "Scenario 3: Letters (Dark UI 10-36px & Scroll)",    (56, 120, 310, 145)),
        ("critic_05_letters_light.png", "Scenario 3: Letters (Light UI Anti-Ringing Check)",  (56, 620, 310, 145)),
        ("critic_06_numbers_hud.png",   "Scenario 4: Numbers (60Hz HUD, Grid & Dials)",     (70, 56, 310, 145)),
    ]
    for idx, (fname, title, roi) in enumerate(hero_specs):
        if idx < len(hero_frames):
            f = hero_frames[idx]
            make_critic_comparison(
                bench_dir / "native" / f"hero_{f:04d}.png",
                bench_dir / "igpu" / f"hero_{f:04d}.png",
                bench_dir / "critic" / fname,
                title,
                roi,
            )

    clip_ok = encode_critic_clip(bench_dir, clip_frames, args.ffmpeg, bench_dir / "critic" / "clip_60hz.mp4")

    report = {
        "accuracy": metrics,
        "igpu_vs_dgpu_equivalence": equivalence,
        "ocr": {
            "native": ocr_native["summary"],
            "igpu": ocr_igpu["summary"],
            "dgpu": ocr_dgpu["summary"],
        },
        "critic_clip_encoded": clip_ok,
    }

    (bench_dir / "accuracy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    # Gate checks
    passed = True
    for gpu_tag in ["igpu", "dgpu"]:
        if metrics[gpu_tag]["overall"]["ssim"] < 0.90:
            print(f"FAIL: {gpu_tag} overall SSIM < 0.90", file=sys.stderr)
            passed = False
        for c in categories:
            if metrics[gpu_tag]["per_category"][c]["ssim"] < 0.90:
                print(f"FAIL: {gpu_tag} {c} SSIM < 0.90", file=sys.stderr)
                passed = False
    for tag, ocr_res in [("igpu", ocr_igpu), ("dgpu", ocr_dgpu)]:
        s = ocr_res["summary"]
        if s["letters_accuracy"] < 0.90 or s["numbers_accuracy"] < 0.90:
            print(f"FAIL: {tag} OCR < 90% (letters={s['letters_accuracy']}, numbers={s['numbers_accuracy']})", file=sys.stderr)
            passed = False
    if not clip_ok:
        print("FAIL: ffmpeg critic clip encoding failed", file=sys.stderr)
        passed = False

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
