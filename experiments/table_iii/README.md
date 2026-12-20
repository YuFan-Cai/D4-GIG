# Table III · Density fits and reconstruction diagnostics

Run the commands from the repository root. Obtain the [UrbanSARFloods data](../../docs/training.md#four-looks--urbansarfloods) separately. The raw directory must contain the original 512 × 512 multiband tiles under `urban_sar_floods` and `testset`. The 256 × 256 test chips cover different areas. [data.py](data.py) lists all nine relative filenames. Each tile supplies post-event VV (band 8) and VH (band 7).

## Run with the current random number generator

```bash
python -m experiments.table_iii --data-root PATH_TO_URBANSAR_RAW --device cuda:0
python -m experiments.table_iii --data-root PATH_TO_URBANSAR_RAW --device cuda:0 --single
```

The first command uses D4-GIG-AUG-LH. The second runs D4-GIG-AUG with the same backbone and a single 2+2 split. Add `--section density` or `--section diagnostics` to run either half alone. Scores go to the terminal. The two example TIFFs in the repository cannot replace these inputs.

## Match the original random splits

The same seed can give different Gamma draws across PyTorch versions and devices. This affects the density scores in particular. The original run used PyTorch 1.7.1 on CUDA. If an isolated matching environment is available, use it **only to generate the image-independent split ratios**. The generator reads no images or checkpoints. Each output path must be new.

```bash
python experiments/draws.py --size 512 --seed 317091 --output outputs/ratios_512_317091_11.npy
python experiments/draws.py --size 512 --seed 16042 --single --output outputs/ratios_512_16042_1.npy
python experiments/draws.py --size 512 --seed 3000042 --single --output outputs/ratios_512_3000042_1.npy
```

For each split the generator draws two independent FP64 Gamma fields and divides the first by their sum. Aggregation uses a 3+1 split with seed 317091, then ten 2+1 splits with seeds `317091 + j * 1000003` for `j = 1, ..., 10`. These fields are reused on each image. Single-split inference uses seed 16042 except for the two Weihui histogram windows. Both single-split rows retain the original Weihui seed 3000042 for VV and VH.

The generator prints the SHA-256 digest of the little-endian FP64 values in C order, excluding the file header. The CUDA reference digests are listed below.

| Split | SHA-256 |
| --- | --- |
| 3+1 and ten 2+1 | `fdf3519697caabaf4bed98a0dc247af689852306dda5c12cb18b94d30500227e` |
| 2+2 | `4918334042e3ac15b62a6778d1eaea158480d5c72e3658ab2417c4218e8b7ef4` |
| 2+2, Weihui only | `9490f17b0a2ba564642a9066cc95bb53c5eb51d051087f62e662924e75f6e34e` |

Return to the current project environment for model loading and evaluation. The following runs were checked with PyTorch 2.6 on CUDA. Small floating-point differences are possible on other systems.

```bash
python -m experiments.table_iii --data-root PATH_TO_URBANSAR_RAW --ratios outputs/ratios_512_317091_11.npy
python -m experiments.table_iii --data-root PATH_TO_URBANSAR_RAW --single --ratios outputs/ratios_512_16042_1.npy --weihui-ratios outputs/ratios_512_3000042_1.npy
```

For `--section diagnostics` omit `--weihui-ratios`. To evaluate the unaugmented D4-GIG row, add `--checkpoint weights/urbansar/base_e30.pth` to the **second** command. Use the single split and no learned head with this backbone. The script covers the D4-GIG variants only.

## Density RMSE

The six tiles are Houston, Sydney and Lumberton for single cover, then Nova Kakhovka, Houston Clear Lake and Weihui for mixed cover. Both polarizations yield 12 windows. The conversion is `Y = 10**(dB/10)`. To preserve the original preprocessing, use FP64 for all VH windows and Weihui VV, FP32 for the other VV windows, and store all intensities in FP32.

1. Draw 4,096 valid flat indices without replacement using NumPy `default_rng(20261031)` independently for each full tile. Sort, then remove the five-pixel border. Each tile retains the same 3,939 centers. The empirical histogram uses **all** central 502 × 502 pixels.
2. Use the pre-update GIG field. For the 2+2 split, evaluate `P(Y ≤ y | A) = P(B ≤ 2y − A | A)`. For 3+1, evaluate `P(Y ≤ y | D) = P(C ≤ 4y − 3D | D)`. [density.py](density.py) integrates the conditional Gamma survival function over each GIG analytically. Thresholds at or below zero give zero CDF.
3. Use 200 equal bins spanning the full tile's intensity range mapped to [0, 1000]. Average the 3,939 CDFs at each edge and difference adjacent values. Keep the tails outside the range. Divide both predicted and observed masses by five, calculate RMSE, and multiply by 1,000 for the table units. Average the three window scores equally per polarization and cover type.

## Reconstruction diagnostics

Use Houston, Somalia (Beledweyne) and Hebei in both polarizations. Convert dB to linear in FP64, store as FP32, then score the central 480 × 480 pixels of each image. [diagnostics.py](diagnostics.py) uses the posterior after the held-out update and, for learned aggregation, spatial correction.

- **JS** compares the spatial mixture of posteriors of speckle `Y/X` to Gamma(4, rate 4) in 128 equiprobable bins. Integrate in log speckle with six-node Gauss–Legendre quadrature on subintervals split at 256-bin quantiles. Merge adjacent bins and use natural logs.
- **|ρ|** averages absolute lag-one Pearson correlations of the log intensity-to-reconstruction ratio horizontally, vertically and along the main diagonal.
- **Checker (%)** measures the fraction of demeaned log-reconstruction energy explained by alternating parity in non-overlapping 32 × 32 blocks.
- **CV-MAE** uses the 125 qualifying 60 × 60 patches selected from observed intensities alone. Estimate texture CV squared as `(CV_Y² − 0.25) / 1.25`. Require texture CV between 0.15 and 0.8. The ranges of the four quadrant means and CVs must be at most 20% of the patch mean and 30% of the mean quadrant CV, respectively. Average absolute relative CV errors equally across patches. The other three metrics average the six images equally.
