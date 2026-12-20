# Verification environment

The [quick start](../README.md#quick-start) uses the minimum requirements. Use a supported, patched PyTorch build for routine work. For a numerical comparison with the verification run, [requirements-verified.txt](../requirements-verified.txt) records the six direct dependencies we tested. It leaves transitive dependencies and the platform-specific PyTorch build to your environment.

The main run used 64-bit Windows 10 (build 19045), Python 3.10.0, PyTorch 2.6.0+cu124 and a GeForce RTX 2080 Super. CUDA inference uses NVRTC. In a clean environment with the appropriate [PyTorch build](https://pytorch.org/get-started/previous-versions/) installed, run these commands from the project root.

```bash
python -m pip install -r requirements.txt -c requirements-verified.txt
python -m pip check
python -m experiments.verify_weights
python -m unittest discover -s tests -v
```

For Tables V and VI, [download and verify the classifiers](../experiments/segmentation/README.md#evaluate-the-released-weights) separately. The following parts of the comparison used additional software.

- **Tables II–IV.** The reference split ratios came from [draws.py](../experiments/draws.py) on PyTorch 1.7.1 with CUDA 10.1. Only the image-independent random draws used that isolated environment. Run model loading and scoring in the main environment. Compare the draw hashes in the [table guides](../experiments/README.md#scope-of-the-checks) before comparing scores. The [Table IV guide](../experiments/table_iv/README.md) describes the external RGPI software.
- **Table VI.** The original SegFormer-B0 configuration specified Transformers 4.46.3 and compatible torchvision. The independent CPU check used Python 3.8.12, PyTorch 2.1.0+cpu, NumPy 1.24.4 and Transformers 4.21.1 offline. Only numeric arrays were transferred after restricted weight loading in the main environment. Do not open checkpoints in a legacy environment.

Record the code revision, package versions, device and random draws with each comparison. See the [verification notes](../experiments/README.md#scope-of-the-checks) for differences observed with the released models.
