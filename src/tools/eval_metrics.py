import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import convolve, gaussian_filter

SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64) / 4.0
SOBEL_Y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64) / 4.0
LAPLACIAN_K = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64) / 4.0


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
    for i, _ in enumerate(weights):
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


def compute_edge_psnrs(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Returns (Sobel Gradient PSNR dB, 4-neighbor Laplacian PSNR dB) on luminance diff."""
    ya = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
    yb = 0.2126 * b[:, :, 0] + 0.7152 * b[:, :, 1] + 0.0722 * b[:, :, 2]
    diff = ya - yb

    gx = convolve(diff, SOBEL_X, mode="nearest")
    gy = convolve(diff, SOBEL_Y, mode="nearest")
    grad_mse = float(0.5 * (np.mean(gx * gx) + np.mean(gy * gy)))
    grad_psnr = 99.0 if grad_mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / grad_mse))

    lap = convolve(diff, LAPLACIAN_K, mode="nearest")
    lap_mse = float(np.mean(lap * lap))
    lap_psnr = 99.0 if lap_mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / lap_mse))
    return grad_psnr, lap_psnr


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def make_three_way_critic_comparison(
    native_path: Path,
    fast_path: Path,
    cnn_path: Path,
    out_path: Path,
    title: str,
    crop_box: tuple[int, int, int, int],
) -> None:
    """Builds a 1920x1080 3-way (Native | Fast | SMAA+CNN) + 3x nearest zoom comparison frame."""
    nat = Image.open(native_path).convert("RGB")
    fst = Image.open(fast_path).convert("RGB")
    cnn = Image.open(cnn_path).convert("RGB")

    canvas = Image.new("RGB", (1920, 1080), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    panel_w, panel_h = 620, 348
    xs = [14, 650, 1286]

    nat_s = nat.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    fst_s = fst.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    cnn_s = cnn.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    for x, im in zip(xs, [nat_s, fst_s, cnn_s]):
        canvas.paste(im, (x, 62))

    cx, cy, cw, ch = crop_box
    cx = max(0, min(1920 - cw, cx))
    cy = max(0, min(1080 - ch, cy))

    zw, zh = min(panel_w, cw * 3), min(580, ch * 3)
    for x, src_im, box_col in zip(
        xs,
        [nat, fst, cnn],
        [(56, 189, 248), (251, 191, 36), (74, 222, 128)],
    ):
        crop = src_im.crop((cx, cy, cx + cw, cy + ch))
        zoom = crop.resize((zw, zh), Image.Resampling.NEAREST)
        canvas.paste(zoom, (x + (panel_w - zw) // 2, 474))
        sx, sy = panel_w / 1920.0, panel_h / 1080.0
        rx0, ry0, rx1, ry1 = int(cx * sx), int(cy * sy), int((cx + cw) * sx), int((cy + ch) * sy)
        draw.rectangle([x + rx0, 62 + ry0, x + rx1, 62 + ry1], outline=box_col, width=2)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 20)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    draw.text((14, 6), title, fill=(241, 245, 249), font=font)
    draw.text((14, 34), "1) Native 1920x1080", fill=(56, 189, 248), font=font_sm)
    draw.text((650, 34), "2) Fast (EASU + RCAS)", fill=(251, 191, 36), font=font_sm)
    draw.text((1286, 34), "3) Game Detail (SMAA 1x + CNN FP16)", fill=(74, 222, 128), font=font_sm)

    draw.text((14, 434), f"3x Zoom (Native) [{cx},{cy},{cw}x{ch}]", fill=(56, 189, 248), font=font_sm)
    draw.text((650, 434), f"3x Zoom (Fast) [{cx},{cy},{cw}x{ch}]", fill=(251, 191, 36), font=font_sm)
    draw.text((1286, 434), f"3x Zoom (SMAA+CNN) [{cx},{cy},{cw}x{ch}]", fill=(74, 222, 128), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def encode_three_way_critic_clip(
    bench_dir: Path,
    clip_frames: list[int],
    ffmpeg_exe: str,
    out_mp4: Path,
) -> bool:
    tmp_dir = bench_dir / "critic" / "clip_3way"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    has_fast = (bench_dir / "fast" / "clip").exists()
    written = 0
    for idx, f in enumerate(clip_frames):
        nat_p = bench_dir / "native" / "clip" / f"clip_{f:04d}.png"
        fst_p = bench_dir / "fast" / "clip" / f"clip_{f:04d}.png"
        cnn_p = bench_dir / "igpu" / "clip" / f"clip_{f:04d}.png"
        if not nat_p.exists() or not cnn_p.exists() or (has_fast and not fst_p.exists()):
            continue

        nat = Image.open(nat_p).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        cnn = Image.open(cnn_p).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        fst = (
            Image.open(fst_p).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
            if has_fast
            else nat
        )

        frame_img = Image.new("RGB", (1920, 420), (14, 17, 23))
        frame_img.paste(nat, (0, 52))
        frame_img.paste(fst, (640, 52))
        frame_img.paste(cnn, (1280, 52))
        d = ImageDraw.Draw(frame_img)
        d.text((12, 14), f"1) Native 1080p  (F{f:04d})", fill=(56, 189, 248), font=font)
        d.text((652, 14), "2) Fast (EASU+RCAS)", fill=(251, 191, 36), font=font)
        d.text((1292, 14), "3) Game Detail (SMAA+CNN) @ 60Hz", fill=(74, 222, 128), font=font)
        frame_img.save(tmp_dir / f"sbs_{written:04d}.png")
        written += 1

    if written == 0:
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-framerate", "60",
        "-i", str(tmp_dir / "sbs_%04d.png"),
        "-c:v", "libx264",
        "-crf", "16",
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

    categories = ["Motion", "3D_Shapes", "Letters", "Numbers", "Distant_Detail", "Aliasing_Stress"]
    has_fast = (bench_dir / "fast").exists()
    eval_tags = (["fast"] if has_fast else []) + ["igpu", "dgpu"]
    metrics = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for tag in eval_tags:
            per_cat = {c: {"ssim": [], "msssim": [], "psnr": [], "grad_psnr": [], "lap_psnr": []} for c in categories}
            items = [m for m in eval_meta if m["scenario"] in per_cat]

            def eval_one(item, t=tag):
                f = item["frame"]
                nat = load_rgb(bench_dir / "native" / f"frame_{f:04d}.png")
                ups = load_rgb(bench_dir / t / f"frame_{f:04d}.png")
                gpsnr, lpsnr = compute_edge_psnrs(nat, ups)
                return (
                    item["scenario"],
                    compute_ssim_rgb(nat, ups),
                    compute_msssim_luma(nat, ups),
                    compute_psnr(nat, ups),
                    gpsnr,
                    lpsnr,
                )

            for sc, ssim_v, ms_v, p_v, gp_v, lp_v in pool.map(eval_one, items):
                per_cat[sc]["ssim"].append(ssim_v)
                per_cat[sc]["msssim"].append(ms_v)
                per_cat[sc]["psnr"].append(p_v)
                per_cat[sc]["grad_psnr"].append(gp_v)
                per_cat[sc]["lap_psnr"].append(lp_v)

            cat_summary = {}
            all_ssim, all_ms, all_psnr, all_gp, all_lp = [], [], [], [], []
            for c in categories:
                cat_summary[c] = {
                    "ssim": round(float(np.mean(per_cat[c]["ssim"])), 5),
                    "ms_ssim": round(float(np.mean(per_cat[c]["msssim"])), 5),
                    "psnr_db": round(float(np.mean(per_cat[c]["psnr"])), 3),
                    "grad_psnr_db": round(float(np.mean(per_cat[c]["grad_psnr"])), 3),
                    "laplacian_psnr_db": round(float(np.mean(per_cat[c]["lap_psnr"])), 3),
                }
                all_ssim.extend(per_cat[c]["ssim"])
                all_ms.extend(per_cat[c]["msssim"])
                all_psnr.extend(per_cat[c]["psnr"])
                all_gp.extend(per_cat[c]["grad_psnr"])
                all_lp.extend(per_cat[c]["lap_psnr"])

            metrics[tag] = {
                "overall": {
                    "ssim": round(float(np.mean(all_ssim)), 5),
                    "ms_ssim": round(float(np.mean(all_ms)), 5),
                    "psnr_db": round(float(np.mean(all_psnr)), 3),
                    "grad_psnr_db": round(float(np.mean(all_gp)), 3),
                    "laplacian_psnr_db": round(float(np.mean(all_lp)), 3),
                },
                "per_category": cat_summary,
            }

    # Before-vs-after delta table (SMAA+CNN vs Fast)
    deltas_vs_fast = {}
    if has_fast:
        for tag in ["igpu", "dgpu"]:
            d_cat = {}
            for c in categories:
                d_cat[c] = {
                    "ssim_delta": round(metrics[tag]["per_category"][c]["ssim"] - metrics["fast"]["per_category"][c]["ssim"], 5),
                    "grad_psnr_delta_db": round(metrics[tag]["per_category"][c]["grad_psnr_db"] - metrics["fast"]["per_category"][c]["grad_psnr_db"], 3),
                    "laplacian_psnr_delta_db": round(metrics[tag]["per_category"][c]["laplacian_psnr_db"] - metrics["fast"]["per_category"][c]["laplacian_psnr_db"], 3),
                }
            deltas_vs_fast[tag] = {
                "overall": {
                    "ssim_delta": round(metrics[tag]["overall"]["ssim"] - metrics["fast"]["overall"]["ssim"], 5),
                    "grad_psnr_delta_db": round(metrics[tag]["overall"]["grad_psnr_db"] - metrics["fast"]["overall"]["grad_psnr_db"], 3),
                    "laplacian_psnr_delta_db": round(metrics[tag]["overall"]["laplacian_psnr_db"] - metrics["fast"]["overall"]["laplacian_psnr_db"], 3),
                },
                "per_category": d_cat,
            }

    # Iris Xe FP16 vs GTX 1650 FP16 equivalence
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        def eval_eq(item):
            f = item["frame"]
            a = load_rgb(bench_dir / "igpu" / f"frame_{f:04d}.png")
            b = load_rgb(bench_dir / "dgpu" / f"frame_{f:04d}.png")
            return compute_ssim_rgb(a, b), compute_psnr(a, b), float(np.mean(np.abs(a - b)))
        eq_res = list(pool.map(eval_eq, eval_meta))
    eq_ssim = [r[0] for r in eq_res]
    eq_psnr = [r[1] for r in eq_res]
    eq_mad = [r[2] for r in eq_res]

    equivalence = {
        "ssim": round(float(np.mean(eq_ssim)), 6),
        "psnr_db": round(float(np.mean(eq_psnr)), 3),
        "mean_abs_delta_255": round(float(np.mean(eq_mad)), 5),
    }

    # OCR evaluation
    ocr_native = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "native", bench_dir / "ocr_native.json")
    ocr_igpu = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "igpu", bench_dir / "ocr_igpu.json")
    ocr_dgpu = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "dgpu", bench_dir / "ocr_dgpu.json")
    ocr_out = {
        "native": ocr_native["summary"],
        "igpu": ocr_igpu["summary"],
        "dgpu": ocr_dgpu["summary"],
    }
    if has_fast:
        ocr_fast = run_ocr(args.ocr_exe, bench_dir / "bench_gt.json", bench_dir / "fast", bench_dir / "ocr_fast.json")
        ocr_out["fast"] = ocr_fast["summary"]

    # 6 Hero 3-way comparison frames for Blind Visual Critic
    hero_specs = [
        ("compare_0_Motion.png",          "Scenario 0: Motion (Pan, Bars & Siemens Star)",         (1140, 380, 206, 160)),
        ("compare_1_3D_Shapes.png",       "Scenario 1: 3D Shapes (Sphere, Bevel Cube, Torus)",      (780, 380, 206, 160)),
        ("compare_2_Letters.png",         "Scenario 2: Letters (UI 12-36px & Scrolling Text)",      (56, 120, 206, 160)),
        ("compare_3_Numbers.png",         "Scenario 3: Numbers (60Hz HUD, Grid & Dials)",          (70, 56, 206, 160)),
        ("compare_4_Distant_Detail.png",  "Scenario 4: Distant Detail (Wires, Buildings, Fence, Foliage)", (540, 220, 206, 160)),
        ("compare_5_Aliasing_Stress.png", "Scenario 5: Aliasing Stress (3D Wireframe & Shallow Diagonals)", (1180, 290, 206, 160)),
    ]
    for idx, (fname, title, roi) in enumerate(hero_specs):
        if idx < len(hero_frames):
            f = hero_frames[idx]
            nat_h = bench_dir / "native" / f"hero_{f:04d}.png"
            cnn_h = bench_dir / "igpu" / f"hero_{f:04d}.png"
            fst_h = (bench_dir / "fast" / f"hero_{f:04d}.png") if has_fast else nat_h
            make_three_way_critic_comparison(
                nat_h,
                fst_h,
                cnn_h,
                bench_dir / "critic" / fname,
                title,
                roi,
            )

    clip_ok = encode_three_way_critic_clip(
        bench_dir,
        clip_frames,
        args.ffmpeg,
        bench_dir / "critic" / "clip_60hz.mp4",
    )

    report = {
        "accuracy": metrics,
        "deltas_vs_fast": deltas_vs_fast,
        "igpu_vs_dgpu_equivalence": equivalence,
        "ocr": ocr_out,
        "critic_clip_encoded": clip_ok,
    }

    (bench_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
        if has_fast:
            for c in ["Distant_Detail", "Aliasing_Stress"]:
                d = deltas_vs_fast[gpu_tag]["per_category"][c]
                if d["ssim_delta"] <= 0.0 or d["grad_psnr_delta_db"] <= 0.0 or d["laplacian_psnr_delta_db"] <= 0.0:
                    print(f"FAIL: {gpu_tag} did not beat Fast on {c}: {d}", file=sys.stderr)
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
