"""Shared configuration. Run a script from the project root, or use the single notebook."""
import os
import sys
import platform
import json
import hashlib
import math
import time
import warnings
from pathlib import Path
from importlib.metadata import version
from contextlib import contextmanager

os.environ["CUDA_VISIBLE_DEVICES"] = ""
SEED = 42
THREADS = 4
for key, val in [("OMP_NUM_THREADS", THREADS), ("MKL_NUM_THREADS", 1),
                 ("OPENBLAS_NUM_THREADS", 1), ("NUMEXPR_NUM_THREADS", 2)]:
    os.environ[key] = str(val)
ROOT = Path.cwd().resolve()
DATA = Path(os.environ.get("ACOUSTICS_DATA", ROOT / "data")).resolve()
RAW = DATA / "acoustics_raw"
OUT, FIG, SUB, PAPER = (ROOT / x for x in ("outputs", "figures", "submissions", "submission_writeup"))
CACHE, MODELS = ROOT / "cache", ROOT / "models"
for d in (OUT, FIG, SUB, PAPER, CACHE, MODELS, ROOT / ".local/tmp", ROOT / ".local/mpl"):
    d.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(ROOT / ".local/mpl")
os.environ["MPLBACKEND"] = "Agg"
os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(ROOT / ".local/tmp")
os.environ["JOBLIB_TEMP_FOLDER"] = os.environ["TMP"]
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

np.random.seed(SEED)
SITES = (1, 2, 3, 4, 5, 6, 7, 9, 10, 13)
PORTS = (1, 2, 13)
COAST = (3, 4, 5)
SHORT = (3, 6)
FREQ = 10. ** (1.5 + .1 * np.arange(25))
BANDS = ["TOL_" + ("%0.1f" % f).removesuffix(".0") for f in FREQ]
SHIP = slice(2, 8)  # 50.1 to 158.5 Hz, six band centres
TARGETS = ["share_added_vessel", "score_added_vessel"]
NAMES = {1:"Richards Bay", 2:"Durban", 3:"Cape Recife", 4:"Bird Island", 5:"St Croix Island",
         6:"Riy Banks", 7:"St Francis", 9:"Fish Hoek", 10:"Sea Point", 13:"Saldanha Bay"}
EPS = 1e-20

def rng_for(*keys):
    """Independent, reproducible streams. No dependence on iteration order or Python hash."""
    return np.random.default_rng(np.random.SeedSequence([SEED, *map(int, keys)]))

def file_sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save_json(path, obj):
    def convert(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False,
                                     ensure_ascii=False) + "\n", encoding="utf8")

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def peak_mib():
    p = psutil.Process().memory_info()
    if hasattr(p, "peak_wset"):
        return p.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)

@contextmanager
def timed(stage):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    start = time.perf_counter()
    print(f"Starting {stage}", flush=True)
    with threadpool_limits(limits=1, user_api="blas"):
        yield
    log = {"seconds": round(time.perf_counter()-start, 3), "process_peak_MiB": round(peak_mib(), 1),
           "stage": stage, "n_threads": THREADS, "python": platform.python_version()}
    with open(OUT / "runtime.jsonl", "a", encoding="utf8") as f:
        f.write(json.dumps(log) + "\n")
    print(log, flush=True)

def energy(db):
    return np.power(10., np.asarray(db, dtype=np.float64) / 10.)

def levels(power):
    return 10. * np.log10(np.maximum(np.asarray(power, dtype=np.float64), EPS))

def format_id(site, rec_no, timestamp):
    return f"S{site:02d}.R{rec_no:02d}." + pd.Timestamp(timestamp).strftime("%Y%m%dT%H%M%S")

def read_windows():
    meta = pd.read_parquet(CACHE / "windows.parquet")
    first = np.load(CACHE / "observations.npy", mmap_mode="r")
    assert len(meta) == len(first) and meta.wid.is_unique
    assert np.array_equal(meta.index, np.arange(len(meta)))
    return meta, first
