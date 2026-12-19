# Example data

Both files are single-band float32 GeoTIFFs in linear intensity. The following licenses apply to the respective example images.

## Hebei · four looks

[urbansar_hebei_vv.tif](urbansar_hebei_vv.tif) is the 512 × 512 post-event VV band (band 8) of `20230805_Hebei_1_ID_5_17_SAR.tif` from [UrbanSARFloods](https://github.com/aliecen/UrbanSARFloods_Dataset). The original band was converted from dB to linear power. This is the scene used in Fig. 3.

Jie Zhao, Zhitong Xiong and Xiao Xiang Zhu (2024). [UrbanSARFloods](https://doi.org/10.1109/CVPRW63382.2024.00047). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus Sentinel data 2023.

## Shanghai · single look

[air_shanghai_vv.tif](air_shanghai_vv.tif) is a 256 × 256 crop from the Shanghai VV scene in [AIR-PolSAR-Seg-2.0](https://doi.org/10.57760/sciencedb.radars.00041), starting at zero-based row and column 1792. The I and Q components were converted to squared magnitude. The 54 zero-power pixels are masked. This is the scene used in Supplementary Fig. S5.

Zhirui Wang, Liangjin Zhao, Yuelei Wang, Xuan Zeng, Jian Kang, Jian Yang and Xian Sun (2025). *AIR-PolSAR-Seg-2.0*, Science Data Bank. The source data and this crop are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

For display, convert positive values to dB and use the same limits for the input and output, for example the 1st and 99th percentiles of the input.
