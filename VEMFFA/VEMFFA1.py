import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import numpy as np
from PIL import Image


#DEFAULT_DIR = Path(__file__).resolve().parent / "example2"
DEFAULT_DIR = Path(r"D:\Linjy\LatexEssay\VEM\BIPA-master (1)\BIPA-master\example\example2")
def read_image(path):
    """Decode RGB intensities on the original 0–255 scale."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float64)


def to_uint8(x):
    """Quantize for PNG export only."""
    return np.floor(np.clip(x, 0, 255) + 0.5).astype(np.uint8)


def fuse(frames, tau=1.0):
    """Fuse consecutive frames in their original intensity units."""
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative.")
    it = iter(frames)
    try:
        left = np.asarray(next(it), dtype=np.float64)
    except StopIteration:
        raise ValueError("At least two frames are required.") from None

    total = left.copy()
    sums = np.zeros_like(left)
    counts = np.zeros(left.shape, dtype=np.uint32)
    n = 1
    for right in it:
        right = np.asarray(right, dtype=np.float64)
        if right.shape != left.shape:
            raise ValueError(f"Frame {n + 1} has shape {right.shape}, expected {left.shape}.")
        joint = np.sqrt(left * right)
        e_minus = left + right - 2.0 * joint
        keep = (joint > 0.0) & (e_minus <= 2.0 * tau)
        np.add(sums, joint, out=sums, where=keep)
        counts += keep
        total += right
        left = right
        n += 1
    if n < 2:
        raise ValueError("At least two frames are required.")

    average = total / n
    selected_mean = average.copy()
    np.divide(sums, counts, out=selected_mean, where=counts > 0)
    residual = selected_mean - average
    fused = selected_mean + residual
    return fused, residual, average, selected_mean, counts


def gaussian_valid(a):
    """Separable 11 x 11 Gaussian window, sigma 1.5, no padding."""
    x = np.arange(-5, 6, dtype=np.float64)
    w = np.exp(-(x * x) / (2 * 1.5**2))
    w /= w.sum()
    h, width = a.shape
    tmp = sum(k * a[:, i:i + width - 10] for i, k in enumerate(w))
    return sum(k * tmp[i:i + h - 10, :] for i, k in enumerate(w))


def ssim(a, b, data_range=1.0):
    """Single-channel SSIM with population variances and covariance."""
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 11:
        raise ValueError("SSIM requires matching 2D channels of at least 11 x 11 pixels.")
    mu, mv = gaussian_valid(a), gaussian_valid(b)
    va = np.maximum(0, gaussian_valid(a * a) - mu * mu)
    vb = np.maximum(0, gaussian_valid(b * b) - mv * mv)
    cov = gaussian_valid(a * b) - mu * mv
    c1, c2 = (0.01 * data_range)**2, (0.03 * data_range)**2
    numerator = (2 * mu * mv + c1) * (2 * cov + c2)
    denominator = (mu * mu + mv * mv + c1) * (va + vb + c2)
    return float(np.mean(numerator / denominator))


def unit_range(image):
    """Use a common physical scale and keep fractional intensities."""
    return np.clip(np.asarray(image, dtype=np.float64), 0.0, 255.0) / 255.0


def evaluate(gt, methods, out):
    """Score the floating-point predictions directly, before PNG export."""
    reference = unit_range(gt)
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "SSIM_R", "SSIM_G", "SSIM_B", "SSIM_mean"])
        for name, raw in methods:
            pred = unit_range(raw)
            channels = [ssim(reference[..., k], pred[..., k], data_range=1.0)
                        for k in range(3)]
            mean = float(np.mean(channels))
            writer.writerow([name, *channels, mean])
            rgb = ", ".join(f"{s:.6f}" for s in channels)
            print(f"{name:12s} SSIM = {mean:.6f}  (R, G, B) = ({rgb})")


def frame_paths(folder, n):
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}. Place example2 next to VEMFFA.py or specify a folder.")
    if n is None:
        indices = sorted(int(p.stem) for p in folder.glob("*.jpg")
                         if p.is_file() and p.stem.isdecimal() and not p.stem.startswith("0"))
        if len(indices) < 2:
            raise ValueError(f"Expected at least 1.jpg and 2.jpg in {folder}.")
        for expected, index in enumerate(indices, 1):
            if index != expected:
                raise FileNotFoundError(f"Missing {expected}.jpg in {folder}.")
        n = len(indices)
    if n < 2:
        raise ValueError("At least two frames are required.")
    paths = [folder / f"{i}.jpg" for i in range(1, n + 1)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing frame: {path}")
    return paths


def run(folder=DEFAULT_DIR, n=None, tau=1.0, save_raw=False, diagnostics=False):
    folder = Path(folder)
    paths = frame_paths(folder, n)
    n = len(paths)
    fused, residual, average, selected_mean, counts = fuse(map(read_image, paths), tau)
    out = folder / "VEMFFA_results"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        out = out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir()

    reference = folder / "OriginalPic.png"
    if not reference.is_file():
        print("SSIM skipped: no OriginalPic.png in the input folder.")
    else:
        gt = read_image(reference)
        if gt.shape != fused.shape:
            print("SSIM skipped: OriginalPic.png and the input frames have different sizes.")
        elif min(gt.shape[:2]) < 11:
            print("SSIM skipped: the images must be at least 11 x 11 pixels.")
        else:
            evaluate(gt, [("VEMFFA", fused), ("average", average),
                          ("first_frame", read_image(paths[0]))], out)

    def save(name, image):
        Image.fromarray(to_uint8(image)).save(out / f"{name}.png")

    save("VEMFFA", fused)
    save("average", average)
    if diagnostics:
        save("selected_mean", selected_mean)
        save("valid_fraction", counts.astype(float) * 255 / (n - 1))
        peak = float(np.abs(residual).max())
        save("residual", 128 + 127 * residual / (peak if peak else 1.0))
        stats = [
            f"frames={n}", f"pairs={n - 1}", f"tau={tau:g}",
            f"retained_fraction={counts.mean() / (n - 1):.9f}",
            f"fallback_fraction={np.mean(counts == 0):.9f}",
            f"positive_residual_fraction={np.mean(residual > 0):.9f}",
            f"negative_residual_fraction={np.mean(residual < 0):.9f}",
            f"max_abs_residual={peak:.9f}",
            f"clipped_fraction={np.mean((fused < 0) | (fused > 255)):.9f}",
        ]
        (out / "summary.txt").write_text("\n".join(stats) + "\n", encoding="utf-8")
    if save_raw:
        np.savez_compressed(out / "raw.npz", fused=fused, residual=residual,
                            average=average, selected_mean=selected_mean,
                            valid_count=counts, tau=tau, frames=n)
    print(f"Results: {out}")
    return out


def self_test():
    test = np.array([[4, 25, 36, 49], [0, 255, 0, 255], [0, 0, 0, 0],
                     [8, 18, 8, 18], [64] * 4], dtype=float)
    y, residual, avg, selected_mean, counts = fuse(test.T)
    np.testing.assert_allclose(y, [43.5, 127.5, 0, 11, 64])
    np.testing.assert_array_equal(counts, [2, 0, 0, 3, 3])
    np.testing.assert_allclose(selected_mean + residual, 2 * selected_mean - avg)
    np.testing.assert_allclose(unit_range([-1, 127.5, 256]), [0, 0.5, 1])
    a = unit_range(np.full((11, 11), 20.0))
    b = unit_range(np.full((11, 11), 20.25))
    np.testing.assert_allclose(ssim(a, a), 1.0)
    assert ssim(a, b) < 1.0
    print("Self-test passed. Four-frame output = 43.5")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VEMFFA image-domain fusion and RGB SSIM")
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT_DIR,
                        help="Input directory (default: example2 next to this script)")
    parser.add_argument("--frames", type=int, help="Read only the first N numbered JPEGs")
    parser.add_argument("--tau", type=float, default=1.0, help="Pair selection threshold (default: 1)")
    parser.add_argument("--raw", action="store_true", help="Save unclipped arrays to raw.npz")
    parser.add_argument("--diagnostics", action="store_true", help="Save intermediate maps and statistics")
    parser.add_argument("--self-test", action="store_true", help="Test fusion and SSIM without images")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            run(args.folder, args.frames, args.tau, args.raw, args.diagnostics)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
