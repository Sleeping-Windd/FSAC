# VEMFFA

[VEMFFA.py](VEMFFA.py) implements the visual energy-guided multi-frame fusion algorithm used in the simulation experiments in *Visual energy-guided subband fusion for multi-frame atmospheric turbulence restoration*. It fuses a sequence of turbulence-degraded images on the CPU. No training or model weights are required.

## Run example2

From the `VEMFFA/` directory, run the following commands with Python 3.

```bash
python -m pip install numpy Pillow
python VEMFFA.py
```

The script looks for [example2/](example2/) beside `VEMFFA.py` and reads all consecutive frames from `1.jpg` through `N.jpg`. For 40 frames, it evaluates 39 overlapping pairs, starting with frames 1 and 2 and ending with frames 39 and 40.

Open `example2/VEMFFA_results/VEMFFA.png` to view the first result. Compare it with `average.png`, the arithmetic mean of all input frames. Each subsequent run saves its results in a timestamped subfolder. The terminal prints the output path.

## SSIM evaluation

Place a matching reference image named `OriginalPic.png` in the input folder to enable evaluation. It must have the same dimensions as the frames and be at least 11 × 11 pixels. Without a suitable reference, the script still saves the fused image and the temporal mean.

The terminal and `metrics.csv` report SSIM for three images.

| Method | Image |
| --- | --- |
| `VEMFFA` | Fused result |
| `average` | Temporal mean |
| `first_frame` | First input frame |

**SSIM is computed on floating-point images in [0, 1] before PNG export.** The script clips each prediction and the reference to [0, 255], then divides by 255. It preserves fractional values throughout evaluation. Only the exported PNGs are rounded to 8-bit values.

Each RGB channel is evaluated separately with `data_range=1.0`, an 11 × 11 Gaussian window (σ = 1.5), no padding, population covariance, and constants K₁ = 0.01 and K₂ = 0.03. `SSIM_mean` is the arithmetic mean of `SSIM_R`, `SSIM_G`, and `SSIM_B`. Recomputing SSIM from the saved PNGs can give slightly different scores because of rounding.

## Use your own sequence

Place at least two equally sized, spatially aligned frames in one folder. Use consecutive filenames in temporal order, starting with `1.jpg` and without leading zeros. For example, to fuse the first 15 frames in a folder named `my_sequence`, run

```bash
python VEMFFA.py my_sequence --frames 15 --tau 1
```

| Option | Behavior |
| --- | --- |
| `--frames N` | Read the first N frames. Omit this option to read the complete sequence. |
| `--tau T` | Set the pair selection threshold on the original 0–255 intensity scale. The default is 1. |
| `--diagnostics` | Save intermediate maps and selection statistics. |
| `--raw` | Save unclipped arrays, counts, frame count, and threshold in `raw.npz`. |
| `--self-test` | Check fusion and SSIM without loading images. |

## How fusion works

Fusion uses the original 0–255 intensity scale so that the selection threshold retains its meaning. At each pixel and color channel, the algorithm computes the geometric mean $g=\sqrt{ab}$ of two consecutive intensities $a$ and $b$. It keeps the estimate when

$$
g > 0 \quad \text{and} \quad (\sqrt{a}-\sqrt{b})^2 \leq 2\tau.
$$

Let $M$ be the temporal mean of all frames and $S$ the mean of the retained estimates (`selected_mean`). If no pair qualifies, $S=M$. The algorithm adds the signed residual $S-M$ to $S$.

$$
I_{\mathrm{fused}}=S+(S-M)=2S-M.
$$

For example, with intensities `[4, 25, 36, 49]` and $\tau=1$, the first pair is rejected. The two retained estimates are 30 and 42, so $S=36$ and $M=28.5$. The fused intensity is **43.5** before rounding.

## Optional diagnostics

```bash
python VEMFFA.py --diagnostics --raw
```

- `selected_mean.png` shows $S$ before the residual is added.
- `residual.png` visualizes $S-M$, with zero mapped to 128.
- `valid_fraction.png` shows the fraction of adjacent pairs retained at each pixel and channel, scaled to 0–255.
- `summary.txt` records the frame count, pair count, threshold, retained fraction, fallback fraction, residual sign fractions, maximum absolute residual, and fraction of fused values outside [0, 255]. Fractions count individual channel values. The retained fraction also averages over adjacent pairs.
- `raw.npz` stores `fused`, `residual`, `average`, `selected_mean`, `valid_count`, `tau`, and `frames` in the original fusion units.
