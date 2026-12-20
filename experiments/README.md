# Reproducing the paper

The [limited permission](../README.md#reproduction-only--仅限论文复现) covers noncommercial reproduction and verification of the [paper and supplement](https://yufan-cai.github.io/papers/D4-GIG.pdf). It does not replace dataset licenses. Use the project root as the working directory and keep local inputs and outputs outside version control.

## Model variants

| Paper row | UrbanSARFloods weights | Inference |
| --- | --- | --- |
| D4-GIG | [E30 without augmentation](../weights/urbansar/base_e30.pth) | One 2+2 split |
| D4-GIG-AUG | [E30 with augmentation](../weights/urbansar/backbone.pth) | One 2+2 split without the learned head |
| D4-GIG-AUG-LH | Same augmented backbone and [head at step 8,800](../weights/urbansar/head.pth) | A 3+1 split, ten 2+1 splits of the visible field, learned aggregation and correction |

For single-look AIR, use the paired [backbone](../weights/air/backbone.pth) and [head at step 10,700](../weights/air/head.pth). E30 denotes selection through a 30-epoch budget. Never interchange heads or backbones. The [training guide](../docs/training.md) covers the two augmented models. The original non-augmented backbone is supplied for evaluation. Repeating the old non-augmented training recipe is outside these training commands.

## Checks before evaluation

Use a supported, patched PyTorch build in the main environment. The verification run used Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4 and an RTX 2080 Super. Verify files against [the repository checksums](../weights/SHA256SUMS) and the eight [classifier checksums](segmentation/SHA256SUMS) before loading. Use trusted sources only. A checksum verifies a file against the manifest and does not authenticate a replacement manifest.

```bash
python -m experiments.verify_weights
python -m unittest discover -s tests -v
```

## Random draws

Different GPU and library versions can produce different Gamma samples from the same seed. The commands without saved ratios test the current runtime. For reproduction at the precision printed in Tables II–IV, first generate the FP64 split ratios with the sizes, seeds and SHA-256 checks in each table guide. The reference stream came from PyTorch 1.7.1, CUDA 10.1 on an RTX 2080 Super. Use an isolated legacy environment **only for** [draws.py](draws.py), which takes numbers as inputs. Do not load models or untrusted files there. All network inference and scoring run in the main environment. No measured images or model outputs are embedded in the draws.

## Scope of the checks

| Experiment | Reproduction path | What was checked |
| --- | --- | --- |
| [Table II](table_ii/README.md) | Synthetic fixtures and all three backbones or head configurations | All four metrics for each of the three D4-GIG rows |
| [Table III](table_iii/README.md) | Measured fields, two polarizations and the fixed sampling plan | All eight metrics for each of the three D4-GIG rows, including the special single-split seed in Weihui |
| [Table IV](table_iv/README.md) | Ten measured fields and 344 texture windows | All five metrics for D4-GIG-AUG-LH. RGPI requires external software and MATLAB. |
| [Tables V and VI](segmentation/README.md) | Original selected classifiers, labels and full raw scenes, or archived confusion counts | Published scores were independently re-aggregated from retained counts. All eight classifiers passed weight and forward checks. The intensity-only Attention U-Net in each table was also run on the complete evaluation split. This does not establish full retraining equivalence. |
| [Fig. 3 and Fig. S5](../examples/README.md) | Two sample scenes and paper display transforms | Observation and restoration panels only |

The synthetic and measured commands cover the main D4-GIG variants. The supplementary KS versus JS regularizer experiment used separate learned heads. Its UrbanSARFloods JS coefficient was 1.114353 (rounded), selected at step 10,300. AIR used 0.399841 (rounded), selected at step 10,700. The default KS coefficient is 0.01. These JS heads and third-party baseline weights are outside the release. The two segmentation tasks have separate model-selection protocols. See the [evaluation notes](segmentation/README.md) before interpreting geographic generalization.
