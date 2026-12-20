# Example data

Both files are single-band float32 GeoTIFFs in linear intensity. The following licenses apply to the respective example images.

## Hebei · four looks

[urbansar_hebei_vv.tif](urbansar_hebei_vv.tif) is the 512 × 512 post-event VV band (band 8) of `20230805_Hebei_1_ID_5_17_SAR.tif` from [UrbanSARFloods](https://github.com/aliecen/UrbanSARFloods_Dataset). The original band was converted from dB to linear power. This is the scene used in Fig. 3.

Jie Zhao, Zhitong Xiong and Xiao Xiang Zhu (2024). [UrbanSARFloods](https://doi.org/10.1109/CVPRW63382.2024.00047). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus Sentinel data 2023.

## Shanghai · single look

[air_shanghai_vv.tif](air_shanghai_vv.tif) is a 256 × 256 crop from the Shanghai VV scene in [AIR-PolSAR-Seg-2.0](https://doi.org/10.57760/sciencedb.radars.00041), starting at zero-based row and column 1792. The I and Q components were converted to squared magnitude. The 54 zero-power pixels are masked. This is the scene used in Supplementary Fig. S5.

Zhirui Wang, Liangjin Zhao, Yuelei Wang, Xuan Zeng, Jian Kang, Jian Yang and Xian Sun (2025). *AIR-PolSAR-Seg-2.0*, Science Data Bank. The source data and this crop are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Paper display settings

After the two [quick-start commands](../README.md#quick-start), run the following from the repository root. Use new output folders.

```bash
python -m experiments.panels 3 outputs/hebei.tif outputs/fig3
python -m experiments.panels s5 outputs/shanghai.tif outputs/figS5
```

Each folder receives `observation.png` and `d4gig.png`. These are display panels only, without the other methods, labels or page layout. Compute metrics on linear intensities before display processing. A different random stream can change the restored pixels.

- **Fig. 3** uses seed 16042 and separate 1st–99th percentile stretches in dB. The [renderer](../experiments/panels.py) uses the actual paper limits for the two panels and samples a registered 1053 × 892 display from the 512 × 512 grid by nearest neighbor. The approximate source column and row ranges are 1–432 and 145–510 (zero based).
- **Fig. S5** uses seed 8013224995552351765. Both panels share the 1st–99th percentiles of valid observed dB values. For display alone, fill missing values with the valid 3 × 3 neighborhood mean in linear power, falling back to the median of valid pixels. Keep all 54 masked values excluded from evaluation.
