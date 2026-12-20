"""Optional bridge to the authors' MATLAB distribution of RGPI."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat


FILES = {
    "RGPI.p": "60dd6bd29274e6ad0b97ce45524600d4b44533f1d0b148ad0ab1f86af72f4883",
    "pro.p": "c4be2d9aaf78cf3b669ccbc7d2eaec938d2083133fd2bc9c12560a879b68385c",
}


def run_rgpi(author_dir, matlab, pairs):
    """Use a fresh MATLAB working directory, passing raster pairs through a MAT file."""
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for filename, digest in FILES.items():
            payload = (author_dir / filename).read_bytes()
            if sha256(payload).hexdigest() != digest:
                raise ValueError(f"{filename} differs from the RGPI release used in Table IV")
            (work / filename).write_bytes(payload)
        shutil.copyfile(Path(__file__).with_name("run_table_iv.m"), work / "run_table_iv.m")
        observed, estimated = zip(*pairs)
        savemat(work / "inputs.mat", {"observed": np.stack(observed, axis=2),
                                     "estimated": np.stack(estimated, axis=2)})
        wait = ["-wait"] if sys.platform == "win32" else []
        subprocess.run([matlab, *wait, "-sd", str(work), "-batch", "run_table_iv"], check=True)
        values = loadmat(work / "scores.mat")["scores"].ravel()
        if values.size != len(pairs) or not np.isfinite(values).all() or np.iscomplexobj(values):
            raise ValueError("Expected a finite real RGPI for each scene")
        return values.tolist()
