# Downstream segmentation (Tables V and VI)

These are paired experiments with and without frozen D4-GIG-AUG-LH features. Run the commands from the repository root with a new output directory for each run. Replace uppercase paths with legally obtained inputs. Download the [eight author-trained classifier weights](https://github.com/YuFan-Cai/D4-GIG/releases/tag/reproduction-v1) separately. The [paper reproduction terms](../../README.md#reproduction-only) also apply to these files. Third-party implementations, raw scenes, label images, training states and result tables are not bundled.

## Evaluate the released weights

Download all eight files into a local folder such as `outputs/classifiers`. Verify them with `python -m experiments.verify_weights --classifiers outputs/classifiers` or compare individual files with [SHA256SUMS](SHA256SUMS). The published files contain model tensors only. Each epoch is encoded in the filename. No training or resume files are needed. The D4-GIG feature arm also needs the corresponding bundled distribution model.

| Table | Model option | Intensity file | Additional features file |
| --- | --- | --- | --- |
| V | `--model attention` | `urban-attention-intensity-e025.pth` | `urban-attention-gig-e047.pth` |
| VI | `--model segformer` | `air-segformer-intensity-e010.pth` | `air-segformer-gig-e031.pth` |
| VI | `--model danet` | `air-danet-intensity-e001.pth` | `air-danet-gig-e016.pth` |
| VI | `--model attention` | `air-attention-intensity-e017.pth` | `air-attention-gig-e003.pth` |

Use `--gig` only with the additional features column. Obtain the scenes and aligned labels described below before evaluation. The following examples run one classifier from each table.

```bash
python -m experiments.segmentation.run urban --data URBAN_RAW --output runs/check-urban --gig --weights outputs/classifiers/urban-attention-gig-e047.pth
python -m experiments.segmentation.run air --data AIR_RAW --output runs/check-air --model danet --weights outputs/classifiers/air-danet-intensity-e001.pth
```

All eight classifiers were checked with strict loading and evaluated over their full evaluation splits. The [verification environment](../../docs/environment.md) describes the separate SegFormer check. The [archive check](#recompute-scores-independently) uses the original confusion counts. Neither procedure retrains the models.

## Refit and evaluate

Install the root requirements. For SegFormer-B0 only, the original environment specification used `transformers==4.46.3` and a PyTorch-compatible torchvision. Model construction uses a random initialization without downloading weights.

```bash
python -m experiments.segmentation.run urban --data URBAN_RAW --output runs/flood
python -m experiments.segmentation.run urban --data URBAN_RAW --output runs/flood-kl --gig
python -m experiments.segmentation.run air --data AIR_RAW --output runs/air
python -m experiments.segmentation.run air --data AIR_RAW --output runs/air-gig --gig
```

The default classifier is Attention U-Net. Repeat the two AIR commands with `--model danet` or `--model segformer` and distinct output paths for the other pairs. To score a trusted classifier instead of fitting it, add `--weights WEIGHT_FILE` and keep its dataset, architecture and feature flags. Normalization is recomputed from training images. The default device is CUDA. For a small CPU integration check add `--device cpu --smoke` (four tiles per split, batch size one, one epoch). AIR still checks the full grid first. Smoke scores have no scientific interpretation.

Only the best classifier state dictionary is saved as `best.pth`. The program prints one JSON record per epoch, with pooled counts and the best epoch. It never resumes a prior run. Intermediate inputs are stored temporarily in the run directory. Allow about 10 GB for a full AIR posterior run. Use PyTorch 2.6 or a newer patched version and load only trusted weights. For constrained systems use `--workers 0`. Worker settings, device, library versions and floating point order can change the trained result.

Both protocols use seed 42, batch size 4, AdamW (initial learning rate 0.001, weight decay 0.0005), cosine decay over 100 epochs and independent axis flips with probability 0.5. The first maximum wins ties. Both protocols **select the checkpoint on the reported evaluation set**. Their scores describe these specific selection protocols. A claim about unseen regions requires a separate test set excluded from fitting, adaptation and model selection.

## Table V · UrbanSARFloods

Use the [UrbanSARFloods](https://github.com/aliecen/UrbanSARFloods_Dataset) data by Zhao, Xiong and Zhu (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the 512-pixel source tiles described in [training](../../docs/training.md). The supplied [window plan](urban_windows.json) lists relative file names and zero-based x, y offsets for 128 × 128 crops. Each group contains 1,000 crops across 8 training or 3 evaluation regions, with 250 non-flood, 500 open and 250 urban flood crops. Use band 9 directly when it contains 0 for background, 1 for open flood and 2 for urban flood. The original local tiles matched the archived PNGs pixel for pixel in all 2,000 crops. For a version with only binary labels, add `--labels ALIGNED_LABELS` and provide the corresponding three-class PNGs. Each filename is the first 24 hex characters of the SHA-256 digest of UTF-8 `relative/path:x,y,128,128`, plus `.png`. Use `urban_key` in [data.py](data.py). Binary band 9 alone cannot identify subclasses. The program validates each binary footprint and the full subclass totals.

The paired three-level group-normalized Attention U-Nets share initial weights. Each stem takes VV and VH. Inputs are post-event dB, post-minus-pre dB and optionally log(1 + predictive KL). Both dates share a training-only normalization per polarization. The KL arm draws all four bands jointly with a crop-key seed and computes the post-to-pre divergence with the four-look E30 backbone and step-8,800 head. Unlabeled head fitting overlaps 232 evaluation windows. The loss is binary cross-entropy plus 0.4 times soft Dice loss. Classify logits strictly above zero as flooded. Select on pooled flood IoU across 100 epochs. Measure recall separately over urban and open flood pixels.

The two classifiers matched all six printed values on the 1,000 evaluation crops. The epoch-47 KL model differed from the original A100 run by one false-positive pixel. Both runs round to 0.69967 flood IoU. The weights do not store the per-crop KL features. A new evaluation regenerates them, and identical seeds do not guarantee identical draws across devices and library versions. Record the software and device alongside scores. Use the original 128-pixel split without extra postprocessing.

## Table VI · AIR-PolSAR-Seg-2.0

Follow the [AIR-PolSAR-Seg-2.0](https://doi.org/10.57760/sciencedb.radars.00041) preparation and [source terms](../../examples/README.md). The shared manifest builder selects 256 × 256 native single-look tiles with at least 98% valid support. An ordered ID digest checks the exact partition. Beijing provides 750 supervised training tiles. Guangzhou (378) and Shanghai (414) contribute 51,798,040 labeled pixels together. All three cities contributed unlabeled intensity data to D4-GIG.

The intensity arm uses log power in HH, HV, VH, VV order. The augmented arm adds log posterior means, interleaved alpha and log kappa for each polarization, and a constant look-count channel. Here log kappa = (log gamma + log lambda) / 2. The frozen AIR pair uses E30 and step 10,700. Standardize the nonconstant channels on Beijing. Train with unweighted cross-entropy ignoring label 255. Pool pixel confusion matrices before scoring. Average IoU and F1 equally over water, vegetation, bare land, road and building. Mountain has no evaluation truth. Stop after 20 epochs without mIoU improvement or 100 epochs. The historical SegFormer + GIG archive retains a 52-epoch snapshot with full-budget mode enabled and a best epoch of 31. The runner follows the paper's patience rule, which would end that trajectory at 51.

The three intensity-only models matched the six printed metrics. For the three augmented models, the check regenerated posterior features for all evaluation tiles and reused the original Beijing training normalization, identical across the three saved protocols. The public runner estimates normalization again from the training images. All six augmented metrics differed at five decimal places. The largest absolute difference was 0.00080 for DANet macro F1. All three models retained improvements over their intensity-only counterparts. The cause of the differences has not been isolated.

## Checkpoint identities

Use these epochs to identify the archived weights. When retraining, apply the selection rules above to the new run.

| Task and classifier | Intensity only | With D4-GIG-AUG-LH |
| --- | ---: | ---: |
| Flood · Attention U-Net | 25 | 47 |
| AIR · SegFormer-B0 | 10 | 31 |
| AIR · DANet | 1 | 16 |
| AIR · Attention U-Net | 17 | 3 |

The other neural comparators use Siam-DWENet epoch 55, CFB-Net epoch 75, FC-Siam-diff epoch 60 and SSL4EO-S12 with decoder epoch 2. In particular, the intensity-only AIR classifiers use the later pooled-city selection, not earlier Guangzhou-only checkpoint files.

## Recompute scores independently

[metrics.py](metrics.py) accepts predictions from any method. For Table V, sum `confusion(labels, binary_predictions, 3, 2)` over all evaluation crops and pass the matrix to `flood`. For Table VI, sum `confusion(labels, predictions, 6)` for both cities and call `land`. Pass the epoch scores to `winner`. Standalone training covers the four neural pairs above. Other comparator implementations and weights are external.

For authorized holders of the original experiment archive only, the following check reads JSON records without loading model files or executing archive code.

```bash
python -m experiments.segmentation.audit ARCHIVE_ROOT
```

It recomputes all seven Table V rows and eight Table VI rows, checks the available selection histories and uses the pooled-city intensity runs. The Siam-DWENet record only supplies the selected score. The AIR posterior Attention U-Net history stores pooled mIoU per epoch and the winning confusion matrix. The archive check cannot validate image inference or restore missing epoch records. The original archive's `02_Urban/README.md` and `03_AIR/README.md` document additional baseline replay and dependencies. For optional separate labels use its `Data/UrbanSARFloods/Crop128_OriginalLabels` directory.
