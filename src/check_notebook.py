"""Execute the actual submission notebook in an empty project subdirectory using nbclient."""
import os
from pathlib import Path
import sys
import json
import time
import argparse
import warnings
import hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT_DIR = Path(__file__).resolve().parents[1]
base = ROOT_DIR/".local"
for var,tail in (("IPYTHONDIR","ipython"),("JUPYTER_RUNTIME_DIR","jupyter-runtime"),
                 ("JUPYTER_CONFIG_DIR","jupyter"),("JUPYTER_DATA_DIR","jupyter-data"),
                 ("XDG_CACHE_HOME","cache"),("PYTHONPYCACHEPREFIX","pycache"),
                 ("TMP","tmp"),("TEMP","tmp"),("TMPDIR","tmp")):
    target=base/tail
    target.mkdir(exist_ok=True,parents=True)
    os.environ[var]=str(target)
os.environ["JUPYTER_PLATFORM_DIRS"]="1"
os.environ["PYTHONUTF8"]="1"
os.environ["PYTHONHASHSEED"]="42"
os.environ["PYTHONNOUSERSITE"]="1"
os.environ["PYTHONPATH"]=""  # no project modules available in the kernel
os.environ["PYDEVD_DISABLE_FILE_VALIDATION"]="1"
os.environ["MPLBACKEND"]="Agg"
os.environ["NUMEXPR_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="4"
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
os.environ["TORCHDYNAMO_DISABLE"]="1"
os.environ["ACOUSTICS_DATA"]=str(ROOT_DIR/"data")
import nbformat
from nbclient import NotebookClient

NB_FILE = ROOT_DIR/"submission_writeup/underwater_vessel_noise_solution.ipynb"

def run_check(mode,slot):
    assert slot.isidentifier() and "/" not in slot and "\\" not in slot
    here = base/slot
    here.mkdir(exist_ok=True)
    assert here.resolve().is_relative_to(base.resolve()) and not any(here.iterdir()), "Use an empty execution directory."
    spec = Path(os.environ["JUPYTER_DATA_DIR"])/"kernels/acoustic-cpu"
    spec.mkdir(exist_ok=True,parents=True)
    kernel = dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}",
                         "--HistoryManager.hist_file=:memory:"],display_name="CPU reproduction",language="python",
                  env={"CUDA_VISIBLE_DEVICES":"","PYTHONHASHSEED":"42","MPLCONFIGDIR":str(here/"mpl")})
    (spec/"kernel.json").write_text(json.dumps(kernel),encoding="utf8")
    if mode=="probe":
        code = """import os,sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
print(sys.executable,Path.cwd(),Path(os.environ['ACOUSTICS_DATA']).is_dir())
import importlib.util
assert importlib.util.find_spec('mixture_sim') is None
import numpy, torch, lightgbm, scipy
print(torch.__version__,torch.version.cuda)"""
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)])
    else:
        nb = nbformat.read(NB_FILE,as_version=4)
        nbformat.validate(nb)
        if mode=="definitions":
            nb.cells = [c for c in nb.cells if c.cell_type=="code" and "definition" in c.metadata.get("tags",[])]
        elif mode=="preparation":
            stop=next(i for i,c in enumerate(nb.cells) if c.cell_type=="code" and 'with timed("fit_00")' in c.source)
            nb.cells = nb.cells[:stop]
        assert all(c.get("execution_count") is None and not c.get("outputs") for c in nb.cells)
    start = time.perf_counter()
    def before(cell,cell_index,**kwargs):
        if cell.cell_type=="code":
            print(f"{time.perf_counter()-start:7.1f} s   cell {cell_index:02d}  {cell.source.splitlines()[0][:90]}",flush=True)
    def after(cell,cell_index,**kwargs):
        for o in cell.get("outputs",[]):
            if o.output_type=="stream":
                print(o.text[-2000:],flush=True)
        nbformat.write(nb,here/"executed.ipynb")
    worker = NotebookClient(nb,timeout=None,startup_timeout=360,
        kernel_name="acoustic-cpu",resources={"metadata":{"path":str(here)}},allow_errors=False,
        on_cell_start=before,on_cell_executed=after,record_timing=True)
    try:
        worker.execute()
    finally:
        nbformat.write(nb,here/"executed.ipynb")
    duration = time.perf_counter()-start
    cells = [c for c in nb.cells if c.cell_type=="code"]
    failed = [o for c in cells for o in c.outputs if o.output_type=="error"]
    missing = [i for i,c in enumerate(cells) if c.execution_count is None]
    report = {"mode":mode,"code_cells":len(cells),"errors":len(failed),"missing_cells":missing,
              "seconds":round(duration,3),"kernel":sys.executable}
    if mode=="preparation":
        compared={}
        for name in ("observations.npy","fit_mix.npy","cal_mix.npy","late_mix.npy","bank.npy",
                     "fit_design.parquet","cal_design.parquet","late_design.parquet","windows.parquet",
                     "fit_features.parquet","cal_features.parquet","late_features.parquet",
                     "natural_features.parquet","real_traces.npy"):
            src=ROOT_DIR/"cache"/name
            with src.open("rb") as a,(here/"cache"/name).open("rb") as b:
                compared[name]=hashlib.file_digest(a,"sha256").digest()==hashlib.file_digest(b,"sha256").digest()
        report["byte_equal"]=compared
    if mode=="full":
        report.update(notebook_sha256=hashlib.sha256(NB_FILE.read_bytes()).hexdigest(),bytes=NB_FILE.stat().st_size)
        outputs = {}
        extra = []
        if json.loads((ROOT_DIR/"outputs/transfer_decision.json").read_text(encoding="utf8"))["qualifies"]:
            extra.append("submissions/sub2_transfer.csv")
        for f in ["submissions/sub1_v1.csv","outputs/benchmark.csv","outputs/pressure_by_site.csv",
                  "outputs/coverage.csv","outputs/matched_contrasts.csv","outputs/error_by_regime.csv",
                  "outputs/timing_controls.csv","outputs/ablations.csv","outputs/reference_stress.csv",
                  "outputs/transfer_benchmark.csv","outputs/natural_model_shift.csv","outputs/band_allocations.csv",
                  "outputs/synchrony_checks.csv","outputs/dose_curves.csv","outputs/dose_summary.csv",
                  "outputs/window_origin.csv","outputs/pressure_intervals.csv","outputs/support_summary.csv",
                  "outputs/upper_band_by_month.csv","outputs/field_ranks.csv","outputs/field_rank_differences.csv",
                  "outputs/late_field_context.csv","outputs/station_eda.csv","outputs/event_boundaries.csv",
                  "outputs/measurement_audit.md","outputs/field_weighting.csv",
                  "outputs/transfer_loso/benchmark.csv","outputs/transfer_loso/references.csv",
                  "outputs/transfer_loso/matched.csv","outputs/transfer_loso/station_response.csv",
                  "outputs/transfer_loso/interval.json","outputs/transfer_loso/selections.json",*extra,
                  *["figures/"+f.name for f in sorted((ROOT_DIR/"figures").glob("fig*.png"))]]:
            if not (here/f).is_file():
                raise FileNotFoundError(f)
            outputs[f] = hashlib.sha256((here/f).read_bytes()).hexdigest()==hashlib.sha256((ROOT_DIR/f).read_bytes()).hexdigest()
        report["byte_equal"] = outputs
    print(json.dumps(report,indent=2),flush=True)
    (here/"check.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    assert not failed and not missing
    if mode=="full":
        (ROOT_DIR/"outputs/notebook_check.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["probe","definitions","preparation","full"])
    parser.add_argument("slot")
    args=parser.parse_args()
    run_check(args.mode,args.slot)
