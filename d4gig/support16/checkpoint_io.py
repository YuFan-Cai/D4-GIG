"""Read checkpoints across NumPy 1/2 internal package-name differences."""
from inspect import signature
import pickle
import types
import torch


_LOAD_OPTIONS = {'weights_only': False} if 'weights_only' in signature(torch.load).parameters else {}


def load_weights(path, map_location="cpu"):
    """Load model weights and basic metadata without a general pickle fallback."""
    return torch.load(str(path), map_location=map_location, weights_only=True)


class _NumpyCompatibilityUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def load_checkpoint_file(path, map_location="cpu"):
    """Read a trusted local training state, including NumPy RNG state.

    Corrupt archives and unrelated import/format errors are not hidden. This
    function does not change NumPy, source files or the checkpoint on disk.
    """
    try:
        return torch.load(str(path), map_location=map_location, **_LOAD_OPTIONS)
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("numpy._core"):
            raise
        compatible = types.ModuleType("numpy_compatible_checkpoint_pickle")
        compatible.Unpickler = _NumpyCompatibilityUnpickler
        for key in ("load", "loads", "dump", "dumps"):
            setattr(compatible, key, getattr(pickle, key))
        return torch.load(str(path), map_location=map_location,
                          pickle_module=compatible, **_LOAD_OPTIONS)
