# pansharp-bench

**中文简介** — 把七种经典全色锐化（pansharpening）方法放在同一协议下比较：先用合成真值场景，再按 Wald 协议退化出低分辨率多光谱与全色图，最后逐像素对照真值算 PSNR / SSIM / SAM / ERGAS。结论不是“都很好”，而是谁赢、谁输、输多少。

**English** — Seven classical pansharpening methods under one protocol. A synthetic scene is generated first, degraded into low-resolution multispectral and panchromatic inputs (Wald protocol), and every fused result is scored against the high-resolution truth with PSNR, SSIM, SAM, and ERGAS.

```console
$ python -m pansharp run
  PCA       PSNR  39.28  SSIM 0.9549  SAM  1.22  ERGAS  0.65
  IHS       PSNR  38.82  SSIM 0.9537  SAM  1.22  ERGAS  0.68
  HPM       PSNR  35.94  SSIM 0.9450  SAM  1.28  ERGAS  0.99
  HPF       PSNR  35.73  SSIM 0.9422  SAM  1.26  ERGAS  1.01
  ATW       PSNR  35.54  SSIM  0.9336  SAM  1.27  ERGAS  1.03
  Bilinear  PSNR  34.92  SSIM  0.9194  SAM  1.28  ERGAS  1.12
  MRAIM     PSNR  32.59  SSIM  0.9529  SAM  1.35  ERGAS  1.46
  Brovey    PSNR  32.31  SSIM  0.9507  SAM  1.28  ERGAS  1.40
```

## Results

256×256×4 scene, three seeds, mean values:

| Rank | Method | PSNR (dB) | SSIM | SAM (°) | ERGAS |
| --- | --- | --- | --- | --- | --- |
| 1 | PCA | 39.28 ± 0.02 | 0.9549 | 1.22 | 0.65 |
| 2 | IHS | 38.82 ± 0.02 | 0.9537 | 1.22 | 0.68 |
| 3 | HPM | 35.94 ± 0.03 | 0.9450 | 1.28 | 0.99 |
| 4 | HPF | 35.73 ± 0.02 | 0.9422 | 1.26 | 1.01 |
| 5 | ATW | 35.54 ± 0.01 | 0.9336 | 1.27 | 1.03 |
| — | *Bilinear baseline* | *34.92* | *0.9194* | *1.28* | *1.12* |
| 6 | MRAIM | 32.59 ± 0.03 | 0.9529 | 1.35 | 1.46 |
| 7 | Brovey | 32.31 ± 0.01 | 0.9507 | 1.28 | 1.40 |

**Two methods lose to doing nothing.** Brovey and MRAIM fall 2.6 and 2.3 dB below a
plain bilinear upsample. A showcase repository would quietly leave them out; the
point of a benchmark is to publish the number, not the picture.

## How the protocol works

1. Generate a 4-band scene from a shared spatial field plus per-band perturbations.
2. Panchromatic band = fixed weighted sum of the four bands — no detail that the MS
   bands do not contain, otherwise the problem is ill-posed and every method loses
   to bilinear.
3. Degrade: Gaussian blur (σ = 1.6) then 4× decimation for MS; keep PAN at full size.
4. Fuse, then score against the *undegraded* scene.

## Metric self-checks

Metrics are code too, so they are tested against hand-derivable cases:

| Check | Expected | Measured |
| --- | --- | --- |
| Identity SSIM | 1.0 | 1.000000 |
| Identity SAM | 0° | 0.0001° |
| Identity ERGAS | 0 | 0.0 |
| 1% amplitude scaling | 46.02 dB | 46.02 dB |

## A bug worth recording

The first PCA implementation scored 18.7 dB, far below the baseline. The cause was
not the reconstruction: SVD's sign is arbitrary, PC1 came out **anti-correlated**
with the pan band (r = −0.967), and substituting it without flipping the sign
inverted the dominant component. Aligning the sign moved PCA from 18.7 to 39.3 dB.

## Quick start

```bash
pip install numpy scipy pillow
python -m pansharp run --size 256 --seeds 1 2 3
```

Outputs: `report.md`, `results.json`, `gallery.html` (opens beside `media/`), and
one PNG per method.

## Limits

- **Synthetic scenes.** Smooth fields and three objects, not real satellite
  imagery; rankings can shift with texture statistics.
- **Pan = weighted sum.** Real PAN has a different spectral response and noise
  floor; the identity assumption flatters methods that assume a linear model.
- **Three seeds.** Enough to show stability (±0.03 dB), not enough for confidence
  intervals.
- **Classical methods only.** No deep-learning pansharpening.

## Repository layout

```
python/src/pansharp/scene.py    synthetic scene and Wald degradation
python/src/pansharp/fuse.py     seven methods + bilinear baseline
python/src/pansharp/metrics.py  PSNR, SSIM, SAM, ERGAS, self-tests
python/src/pansharp/harness.py  three seeds, ranking, report
src/report.ts                   HTML gallery with the metric table
```

## Development

```bash
PYTHONPATH=python/src python -m unittest discover -s python/tests -t python/tests -v
cd python && pip install -e ".[dev]" && ruff check . && mypy
```

## License

MIT. See [LICENSE](LICENSE).
