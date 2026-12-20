# Train D4-GIG-AUG-LH

These instructions are for [paper reproduction](../README.md#reproduction-only). Start with the [installation steps](../README.md#quick-start). Run the commands from the repository root on a CUDA device, replacing the two data paths with your own. Choose one of the two datasets below.

1. Train the backbone for 30 epochs. Each batch contains six measured SAR crops, one grayscale optical reference, and one synthetic field.
2. Freeze the selected backbone and train its aggregation head for 12,000 updates. The default loss uses the KS regularizer.

The paper uses [NWPU-RESISC45](https://gcheng-nwpu.github.io/#datasets) for optical augmentation. Set `--virtual-clean` to the image directory. The loader needs at least four usable 256 × 256 crops with at least 98% positive pixels. It accepts JPEG, PNG and TIFF files.

Both augmented backbones used this optical dataset. Its authors specify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and request citation of G. Cheng, J. Han and X. Lu, *Remote Sensing Image Scene Classification: Benchmark and State of the Art*, Proceedings of the IEEE 105(10), 1865–1883 (2017). Acquire the optical images from the authors. They are not bundled. The [two SAR sources](../examples/README.md) have different terms. This repository does not grant additional rights to any of these datasets.

## Four looks · UrbanSARFloods

See the [dataset description](https://github.com/aliecen/UrbanSARFloods_Dataset), [data files](https://huggingface.co/datasets/S1Floodbenchmark/UrbanSARFloods_v1/tree/main) and [dataset paper](https://openaccess.thecvf.com/content/CVPR2024W/EarthVision/html/Zhao_UrbanSARFloods_Sentinel-1_SLC-Based_Benchmark_Dataset_for_Urban_and_Open-Area_Flood_Mapping_CVPRW_2024_paper.html). Prepare the 512 × 512 multiband crops and three lists below. Use the original test scenes for the 512 × 512 tiling. The supplied 256 × 256 test chips have a different footprint.

```text
Raw/
  urban_sar_floods/Train_dataset.txt
  urban_sar_floods/Valid_dataset.txt
  testset/Test_dataset.txt
```

Each list contains one TIFF path per line, relative to its own directory. Bands 5–8 contain pre-event VH, pre-event VV, post-event VH and post-event VV in dB. All three lists feed unlabeled adaptation and internal monitoring. The geographic split described for supervised flood segmentation applies to that downstream experiment.

```bash
python train_urban_backbone.py --data-root PATH_TO_URBANSAR_RAW --virtual-clean PATH_TO_NWPU_IMAGES --output runs/urban_backbone --epochs 30 --device cuda:0
python train_urban_head.py --data-root PATH_TO_URBANSAR_RAW --checkpoint runs/urban_backbone/Weight/PCNet-best-through-E030.pth --output runs/urban_head --device cuda:0
```

## Single look · AIR-PolSAR-Seg-2.0

Obtain the [native scenes](https://doi.org/10.57760/sciencedb.radars.00041) described in the [dataset paper](https://doi.org/10.12000/JR24237). Point `--data-root` to the parent directory of the three extracted city folders. Each city supplies HH, HV, VH and VV I/Q rasters and one refined label raster. The Beijing, Guangzhou and Shanghai label files are `2_gt_modify.tiff`, `1_gt_modify.tiff` and `3_gt_modify.tiff`, respectively. The label rasters define tile coverage. The distribution model trains on intensities across all three cities. Reuse the backbone's 256 × 256 crop manifest when training the head.

```bash
python train_air_backbone.py --data-root PATH_TO_AIR_RAW --virtual-clean PATH_TO_NWPU_IMAGES --output runs/air_backbone --epochs 30 --device cuda:0
python train_air_head.py --data-root PATH_TO_AIR_RAW --backbone runs/air_backbone/Weight/PCNet-best-through-E030.pth --split runs/air_backbone/air_split.json --output runs/air_head --device cuda:0
```

## Checkpoints

Use a fresh `--output` directory for each run. All four commands refuse to overwrite recognized training outputs by default. Add `--check-config` to either backbone command to inspect its configuration without writing training files.

To continue an interrupted run, repeat the original command with the same inputs, configuration and output directory and append **`--resume`**. Use only your own trusted local training state. Both backbones read `Weight/PCNet-last.pth` under the run directory. The UrbanSAR head reads `head_resume.pth` and the AIR head reads `state.pth`. Missing or incompatible states stop the run. UrbanSAR backbone recovery also checks the training source hash, so older revisions may require their original code.

Keep full training states private. Backbone recovery reads Python and NumPy random number generator state with unrestricted deserialization, which can execute code. Never use downloaded files for recovery. The released inference weights cannot resume a run.

UrbanSAR writes the selected head to `head_best_through_step12000.pth`. AIR writes it to `head_best.pth`. Keep each head with the exact backbone used to train it.
