# Table II · Four-look synthetic experiments

Run from the repository root after [installation](../../README.md#quick-start). This uses the three D4-GIG variants in the paper. No training images, stored predictions or score tables are needed.

```bash
python -m experiments.table_ii --variant base
python -m experiments.table_ii --variant aug
python -m experiments.table_ii --variant lh
```

The default is CUDA if available. Use `--device cpu` for a CPU check. Each output line contains a mean and its fixture count. Use `--section 1.2`, for example, to evaluate only the step field. Run all four sections for a complete row.

## Original random splits

Use [draws.py](../draws.py) in the isolated historical CUDA environment described in the [experiment guide](../README.md) to write the four image-independent fields. These files contain random draws only. Choose a new folder for each generator environment.

```bash
python experiments/draws.py --size 144 --seed 16042 --single --output outputs/ratios_144_16042_1.npy
python experiments/draws.py --size 320 --seed 16042 --single --output outputs/ratios_320_16042_1.npy
python experiments/draws.py --size 144 --seed 16042 --output outputs/ratios_144_16042_11.npy
python experiments/draws.py --size 320 --seed 16042 --output outputs/ratios_320_16042_11.npy
```

| Side | Split count | SHA-256 of little-endian FP64 draws in C order |
| --- | ---: | --- |
| 144 | 1 | `debf1a440f7cec37195b741a5bcef6fcf30d41511ee8fc09964bb5f7f37ce288` |
| 320 | 1 | `fd6fd47c68eac3afe4b8fbb99e7f908f2d84710112a22d3a3f4824b249712922` |
| 144 | 11 | `860c63c6066e2cde88a87aa5e8a0a8005ec6485f961299b2b37cbf08e8a21536` |
| 320 | 11 | `da57bcf7a2c07cb977a20fcfad8099ead4b554e8c4b284e4f767e44664a51df5` |

Return to the main environment for the networks and scoring.

```bash
python -m experiments.table_ii --variant base --ratios-dir outputs
python -m experiments.table_ii --variant aug --ratios-dir outputs
python -m experiments.table_ii --variant lh --ratios-dir outputs
```

## Scoring

The [fixture generator](fixtures.py) preserves the original NumPy draw order, including unused increments. Positions below are zero based and slices omit the upper bound. Each section averages its fixture scores.

| Section | Fixtures | Metric |
| --- | ---: | --- |
| 1.1 · constant | 12 | Four levels × three noise realizations. Relative RMSE on the central 64 × 64 pixels of each 144 × 144 field. Rotations and flips were separate supplementary diagnostics. |
| 1.2 · step | 8 | Two orientations × four realizations. On rows and columns `64:256` of a 320 × 320 field, average the absolute error of each signed jump divided by 0.9. |
| 1.3 · three laws | 48 | GIG, Gamma and inverse Gamma × four truth fields × four noises. Average posterior Jensen–Shannon divergence to the analytic posterior on the central 64 × 64 pixels. |
| 1.4 · varying CV | 4 | Score the 16 × 16 grid at indices 12, 20, …, 132 on each axis. Give equal weight to the two outer regions and the transition region. |

The last two columns use continuous posterior distributions, natural logarithms and adaptive quadrature in log intensity. A failed tail or normalization check raises an error. These commands evaluate Table II, without attempting the additional columns of Supplementary Tables S5–S8.
