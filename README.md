# D4-GIG

Estimate a **backscatter distribution at each pixel** from one SAR intensity image. The posterior mean gives a despeckled image. With two aligned acquisitions, you can also measure how much the predicted intensity distribution changes.

[Preprint with supplement](https://yufan-cai.github.io/papers/D4-GIG.pdf) · [Training](docs/training.md) · [Example data and licenses](examples/README.md)

## Reproduction only · 仅限论文复现

> [!IMPORTANT]
> **Public access and noncommercial verification of this paper only. No general research, commercial or operational use is authorized. All other rights are reserved.**
>
> **允许公开查阅，仅限非商业地复现和核验本论文。未授权其他研究、商业开发或实际业务使用。保留其他所有权利。**

### Limited permission

This notice covers the original D4-GIG code, pretrained weights and accompanying documentation only to the extent of the rights held by the respective rights holders. Anyone may read these materials. Solely to reproduce or verify the experiments in the [paper and supplement](https://yufan-cai.github.io/papers/D4-GIG.pdf) for noncommercial purposes, you may download a local copy, make necessary local compatibility changes, run inference, repeat the stated training and evaluation procedures and report your own findings, including negative results. You may describe the procedure and publish your own metrics. Please cite the paper and identify the revision you tested.

Any other use requires **prior written permission** from the relevant rights holders. This includes unrelated research, development of new methods or models, fine-tuning or distillation outside the reported experiments, redistribution of original or modified code or weights, sublicensing, operational deployment, hosted services, consulting and commercial R&D, even if unpaid or internal. Citation, public availability and publication of the paper grant no further rights.

This notice does not restrict rights under applicable law, the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) (including viewing and forking on GitHub), or an existing valid license. Third-party materials, including the [two example images](examples/README.md), retain their own terms. To request additional rights, [contact the authors](https://yufan-cai.github.io/#contact) with the revision, materials and proposed use.

### 有限许可

本声明适用于各权利人有权授权的 D4-GIG 原创代码、预训练权重及配套文档。任何人均可查阅。仅为非商业地复现或核验[论文及补充材料](https://yufan-cai.github.io/papers/D4-GIG.pdf)所述实验，允许下载本地副本、作必要的本地兼容性修改、运行推理、按论文流程重训和评测，并独立报告核验方法与测得的指标，包括未能复现的结果。请引用论文并注明所核验的仓库版本。

其他用途均须**事先取得相应权利人的书面许可**，包括用于其他研究、开发新方法或新模型、论文实验范围外的微调与蒸馏、再分发原版或修改后的代码及权重、转授权、实际业务部署、提供在线服务、咨询及商业研发。内部使用或尚未收费也不例外。引用论文、仓库公开或论文正式发表均不扩大授权范围。

本声明不限制适用法律、[GitHub 服务条款](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service)（包括在 GitHub 站内查看和分叉）或既有有效许可已允许的行为。[两张示例图](examples/README.md)等第三方材料仍适用各自条款。申请其他授权时，请通过[作者主页](https://yufan-cai.github.io/#contact)说明版本、所需材料和用途。

## Paper experiments

Use the commands below only within the limited permission above or under a separate authorization. Obtain the necessary data permissions independently.

| Paper | Scope | Guide |
| --- | --- | --- |
| Table II | Four synthetic fields, three model variants | [Synthetic scores](experiments/table_ii/README.md) |
| Table III | Predictive histograms and measured-image diagnostics | [Distribution tests](experiments/table_iii/README.md) |
| Table IV | Ten scenes, 344 texture windows and five metrics | [Despeckling](experiments/table_iv/README.md) |
| Tables V and VI | Urban flood and AIR land-cover segmentation, selection and evaluation | [Downstream tasks](experiments/segmentation/README.md) |
| Fig. 3 and Supplementary Fig. S5 | Observation and D4-GIG panels, including display settings | [Figure guide](examples/README.md) |

[Experiment setup, random draws and ablations](experiments/README.md) describes which assets must be obtained separately. Recompute the scores from inputs. There are no precomputed result tables or training states in the release.

## Quick start

The quick start uses two paired distribution models and two example images. The original [non-augmented E30 backbone](weights/urbansar/base_e30.pth) is included for Tables II and III. Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform, then run the following from the repository root. Both examples work on CPU or CUDA.

```bash
python -m pip install -r requirements.txt
python -m experiments.verify_weights
python apply.py examples/urbansar_hebei_vv.tif outputs/hebei.tif --preset urbansar --parameters outputs/hebei.npz
python apply.py examples/air_shanghai_vv.tif outputs/shanghai.tif --preset air --seed 8013224995552351765
```

Open either output GeoTIFF to view the posterior mean in **linear intensity**. It retains the input grid and marks invalid pixels as NaN. The optional NPZ stores the fitted distributions.

## Input settings for authorized experiments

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

The repository contains five distribution model files. Download the [eight author-trained segmentation classifiers](https://github.com/YuFan-Cai/D4-GIG/releases/tag/reproduction-v1) separately for Tables V and VI. Check the [filenames, input variants and evaluation commands](experiments/segmentation/README.md) before use.

## Citation

Please cite the following paper when referring to the method or reporting an authorized evaluation. Citation does not grant permission.

YuFan Cai, JingYuan Wang, YuCheng Huang, Nur Mohammad Farda, Josaphat Tetuko Sri Sumantyo, and Projo Danoedoro. *[Gamma-Split Learning of the General 𝒢 Model for SAR Intensity Fields](https://yufan-cai.github.io/papers/D4-GIG.pdf)*. Author preprint, 2026.
