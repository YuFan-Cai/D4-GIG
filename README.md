# D4-GIG

Estimate a **backscatter distribution at each pixel** from one SAR intensity image. The posterior mean gives a despeckled image. With two aligned acquisitions, you can also measure how much the predicted intensity distribution changes.

[Preprint with supplement](https://yufan-cai.github.io/papers/D4-GIG.pdf) · [Training](docs/training.md) · [Example data and licenses](examples/README.md)

## Quick start

The repository includes two pretrained models and two example images. Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform, then run the following from the repository root. Both examples work on CPU or CUDA.

```bash
python -m pip install -r requirements.txt
python apply.py examples/urbansar_hebei_vv.tif outputs/hebei.tif --preset urbansar --parameters outputs/hebei.npz
python apply.py examples/air_shanghai_vv.tif outputs/shanghai.tif --preset air --seed 8013224995552351765
```

Open either output GeoTIFF to view the posterior mean in **linear intensity**. It retains the input grid and marks invalid pixels as NaN. The optional NPZ stores the fitted distributions.

## Use your own image

Choose a preset by look count. Both use the augmented backbone selected through epoch 30 and a learned ten-split aggregation head.

| Preset | Training data | Looks | Head checkpoint |
| --- | --- | ---: | ---: |
| `urbansar` | UrbanSARFloods | 4 | [8,800 updates](weights/urbansar/head.pth) |
| `air` | AIR-PolSAR-Seg-2.0 | 1 | [10,700 updates](weights/air/head.pth) |

The default input is one band of linear power. For power in dB use `--input-unit db`, for complex samples use `--input-unit slc`, and for consecutive real I and Q bands use `--input-unit iq`. Band numbers start at 1. Keep AIR data on the original power scale. The preset applies its calibration internally.

```bash
python apply.py scene.tif outputs/vv.tif --preset urbansar --input-unit db --band 8
```

Use `--device cpu` to force CPU inference. For large scenes, use crops that fit in memory. Crop boundaries can affect normalization and local context. For custom weights, supply a matched `--checkpoint` and `--head`.

## Python

```python
import torch
from apply import read_intensity
from d4gig import D4GIG, mmse, predictive_kl

torch.set_num_threads(4)
model = D4GIG("urbansar", device="auto")
image, valid, _ = read_intensity("examples/urbansar_hebei_vv.tif")
result = model.predict(image, valid)
restored = result["mmse"]
posterior = result["post"]
```

The model pools ten generalized inverse Gaussian (GIG) distributions, adjusts the pooled scale, updates once with the shared held-out observation, and applies a spatial correction.

- `prior` and `post` contain GIG parameters before the shared update and after the final correction, respectively. Both have shape `(3, H, W)` in $(\alpha,\gamma,\lambda)$ order, with $p(x) \propto x^{\alpha-1} \exp[-(\lambda x+\gamma/x)/2]$ for $x>0$.
- `valid` is the pixel mask. The NPZ also records the look count in `looks`.
- `result["mmse"]` uses the inference pipeline’s numerical limits. For the unclipped mean, call `mmse(posterior, device=model.device)`.

For change analysis, pass two coregistered linear intensity images to the same model. The function below returns the KL divergence in nats from the post-event predictive distribution to the pre-event one, with NaN outside the common valid region.

```python
def change_map(before_path, after_path):
    def posterior(path):
        image, valid, _ = read_intensity(path)
        return model.predict(image, valid)["post"]

    return predictive_kl(posterior(after_path), posterior(before_path),
                         looks=model.looks, device=model.device)
```

## Reproducibility

Tested with Python 3.10 and PyTorch 2.6 on CPU and CUDA 12.4. CUDA uses NVRTC. Random splits may differ across devices and PyTorch versions. Run `python -m unittest discover -s tests -v` to check the model files and API.

This release covers **D4-GIG-AUG-LH** and predictive KL. The downstream segmentation networks are separate experiments.

## Citation

YuFan Cai, JingYuan Wang, YuCheng Huang, Nur Mohammad Farda, Josaphat Tetuko Sri Sumantyo, and Projo Danoedoro. *[Gamma-Split Learning of the General 𝒢 Model for SAR Intensity Fields](https://yufan-cai.github.io/papers/D4-GIG.pdf)*. Author preprint, 2026.
