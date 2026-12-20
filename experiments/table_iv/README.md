# Table IV · Despeckling on ten UrbanSARFloods scenes

Run the commands from the repository root after [installation](../../README.md#quick-start).
The default estimator is D4-GIG-AUG-LH with the supplied UrbanSARFloods backbone
and the head selected at step 8,800. The commands print scores to the terminal.

## Inputs

Obtain the [UrbanSARFloods data](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/tree/main)
from Jie Zhao, Zhitong Xiong and Xiao Xiang Zhu (2024).
See the [dataset description and CC BY 4.0 license](https://github.com/aliecen/UrbanSARFloods_Dataset#license).
Only the SAR bands are needed. Labels, elevation, water maps and training images
are unnecessary for evaluation.

1. Extract the validation tiles below from `urban_sar_floods.tar.gz`.
   Keep the paths relative to `RAW` as shown. The validation list is
   `urban_sar_floods/Valid_dataset.txt`.
2. For the one test tile, place the [original Nova Kakhovka scene](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/tree/main/testing_case_orig/20230609_NovaKakhovka)
   at `RAW/testset/Temp/20230609_NovaKakhovka_SAR.tif`. The reader takes
   rows `5120:5632` and columns `4096:4608`, zero-based with exclusive stops.
   If the 512 × 512 test tile listed below already exists, the reader uses it
   directly. The published 256 × 256 chips have different footprints.

| Scene ID | TIFF path relative to RAW | Post-event band |
| --- | --- | --- |
| Iran_post_vv | `urban_sar_floods/01_NF/SAR/20190329_Iran_ID_16_10_SAR.tif` | 8 |
| Japan_post_vv | `urban_sar_floods/01_NF/SAR/20191012_Japan_ID_17_29_SAR.tif` | 8 |
| Lumberton_post_vv | `urban_sar_floods/01_NF/SAR/20161011_Lumberton_ID_8_11_SAR.tif` | 8 |
| Niger_post_vv | `urban_sar_floods/01_NF/SAR/20221013_Niger_ID_7_3_SAR.tif` | 8 |
| NovaKakhovka_post_vv | `testset/SAR/20230609_NovaKakhovka_ID_10_8_SAR.tif` | 8 |
| Sydney_post_vh | `urban_sar_floods/02_FO/SAR/20220705_Sydney_ID_10_28_SAR.tif` | 7 |
| Coraki_post_vh | `urban_sar_floods/01_NF/SAR/20220302_Coraki_Australia_ID_12_6_SAR.tif` | 7 |
| PortMacquarie_post_vh | `urban_sar_floods/02_FO/SAR/20210319_PortMacquarie_ID_15_9_SAR.tif` | 7 |
| Canada_post_vh | `urban_sar_floods/01_NF/SAR/20190502_Canada_ID_10_29_SAR.tif` | 7 |
| Beira_post_vh | `urban_sar_floods/01_NF/SAR/20190320_Beira_ID_9_5_SAR.tif` | 7 |

Band numbers start at 1. Band 8 is VV and band 7 is VH. The [reader](scenes.py)
verifies each selected dB band using a SHA-256 digest of its pixels in row-major
little-endian float32 order. It converts dB to linear intensity with
`10 ** (dB / 10)` in float64, then casts to float32. The ten inputs have full
512 × 512 support. To verify the inputs and list each selected window's
zero-based upper-left pixel on the full tile, run

```sh
python -m experiments.table_iv --raw RAW --check-inputs --show-windows
```

## Run D4-GIG-AUG-LH

**For the paper's random draws**, first generate the split fields in an
isolated PyTorch 1.7.1 CUDA environment with NumPy. The [generator](../draws.py)
only uses random numbers. It does not need the images or model weights.

```sh
python experiments/draws.py --size 512 --seed 16042 --output outputs/iv.npy
```

The generator prints the SHA-256 of the little-endian float64 values without
the NPY header. The fields used to verify this replay had digest
`a2242da73371fd4f21be895ca0bf0610dcb44f349eccf0bc649b2277f822de4e`.

Switch back to the current repository environment for all model loading and
inference. Use the same file for all ten tiles. It contains eleven 512 × 512
float64 fields, one 3+1 split and ten 2+1 splits. Run the following for KS,
mean absolute RIS, CV-MAE and checkerboard energy.

```sh
python -m experiments.table_iv --raw RAW --device cuda:0 --ratios outputs/iv.npy
```

Omit `--ratios` to run directly in the current environment. A fixed seed alone
does not guarantee the same Gamma draws across PyTorch versions and devices.
Differences in these draws change the scores.

For all five metrics, also install MATLAB and separately obtain
[Ma, Hu and Wu's RGPI implementation](https://github.com/ZX-HUB561/SAR_RGPI)
from the authors of [reference 24](https://doi.org/10.3390/rs14040856).
Extract the multipart archive and point `--rgpi-dir` to the directory
containing `RGPI.p` and `pro.p`. The [MATLAB bridge](rgpi.py) checks both
file hashes against the version used in the paper. Use `--matlab` to specify
the executable if it is outside PATH. Without `--rgpi-dir`, RGPI is shown as N/A.

```sh
python -m experiments.table_iv --raw RAW --device cuda:0 --ratios outputs/iv.npy --rgpi-dir PATH_TO_RGPI
```

Prediction uses seed 16042 reset for every full tile, learned aggregation of
the ten draws, checkerboard correction and the posterior mean clipped to
`[4e-5, 1000]`. TF32 is disabled. The default device is automatic.
CPU runs and different GPU or library versions may give different scores.

## Scoring protocol

Crop both the observed intensity Z and the estimated intensity X to
`[16:496, 16:496]` **after** filtering. Every retained pixel must be finite
and positive. Use the float32 ratio Z/X for the first two metrics. See
[metrics.py](metrics.py) for the calculations.

| Metric | Computation |
| --- | --- |
| KS | Two-sided empirical CDF distance to the four-look unit-mean Gamma law with shape 4 and rate 4. |
| Mean absolute RIS (%) | Quantize each ratio image into eight equal-width levels between its extrema. Pool horizontal and vertical adjacent pairs and symmetrize. Compare homogeneity with the product of the marginals using weight `1 / (1 + (i - j)²)`. Take the absolute percentage change for each image before averaging. |
| RGPI | Call `RGPI(double(Z), double(X), 4, 9)` on the two central intensity crops and retain the signed value. |
| CV-MAE | Mean of `abs(CV(X) - target) / target` over all 344 selected windows. The result is a dimensionless fraction. |
| Checker (%) | Split log X into non-overlapping 32 × 32 blocks. Subtract the block means and project onto alternating ±1 parity. Divide the sum of squared mean projections by the sum of block mean square energies and multiply by 100. |

For CV-MAE, tile each observed crop into 8 × 8 non-overlapping 60 × 60 windows.
Use population moments throughout. For each window with mean μ, compute
`target² = (var(Z) / μ² - 0.25) / 1.25`. Retain it if the following tests all pass.

- The squared target lies in `[0.15², 0.80²]`.
- The range of the four 30 × 30 quadrant means is at most 20% of μ.
- The range of the four quadrant CVs is at most 30% of their mean.

The selection uses only observed intensities. Each selected window has equal
weight across the entire dataset. The other four metrics give each scene equal weight.

The Python metrics are printed before the optional MATLAB step. The MATLAB batch also prints the mean RGPI. On Windows, exiting MATLAB can take longer than scoring. A nonzero process exit is an incomplete run even if the intermediate scores were printed.

## Score another method

Supply ten locally generated one-band linear-intensity GeoTIFFs of size 512 × 512
on the original grids, named by the scene IDs above, for example
`ESTIMATES/Iran_post_vv.tif`. The evaluator checks their grid alignment.
Use `--filename result.tif` for the alternative layout
`ESTIMATES/Iran_post_vv/result.tif`. The same optional RGPI arguments apply.

```sh
python -m experiments.table_iv --raw RAW --estimates ESTIMATES
```

The external-estimate mode scores outputs supplied by the reader. It does
not train comparison methods or include their models, images or software.
