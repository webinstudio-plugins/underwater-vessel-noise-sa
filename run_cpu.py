"""Run the modular workflow with the current Python, keeping all writes inside this project."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import subprocess
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
STAGES = ("infer","training","transfer","analysis","transfer-loso","cross","notebook","replay","test","verify","all")

def runtime_environment():
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="",PYTHONHASHSEED="42",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",
        PYTHONNOUSERSITE="1",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="2",KMP_BLOCKTIME="0",OMP_WAIT_POLICY="PASSIVE",LOKY_MAX_CPU_COUNT="4",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",TORCHDYNAMO_DISABLE="1",MPLBACKEND="Agg")
    env["ACOUSTICS_DATA"]=str(ROOT/"data")
    for key,folder in {"PYTHONPYCACHEPREFIX":"pycache","PYTHONPATH":"startup","TEMP":"tmp",
            "TMP":"tmp","TMPDIR":"tmp","JOBLIB_TEMP_FOLDER":"tmp","MPLCONFIGDIR":"mpl",
            "XDG_CACHE_HOME":"cache","IPYTHONDIR":"ipython","TORCH_HOME":"torch",
            "TORCHINDUCTOR_CACHE_DIR":"torchinductor","JUPYTER_CONFIG_DIR":"jupyter",
            "JUPYTER_DATA_DIR":"jupyter-data","JUPYTER_RUNTIME_DIR":"jupyter-runtime"}.items():
        path=ROOT/".local"/folder
        path.mkdir(parents=True,exist_ok=True)
        env[key]=str(path)
    return env

def run_stage(stage,slot):
    env=runtime_environment()
    def call(module,*args):
        cmd=[sys.executable,"-B","-u",f"src/{module}.py",*args]
        print("Running",module,*args,flush=True)
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    if stage in ("all","training"):
        for name in ("eda_acoustics","mixture_sim","features","train_and_eval"):
            call(name)
    if stage in ("all","transfer"):
        call("reference_stress")
        call("transfer")
    if stage in ("all","infer") or (stage=="analysis" and not (ROOT/"outputs/submission_audit.json").exists()):
        call("test_io")
        call("infer")
    if stage in ("all","transfer"):
        call("infer","--transfer")
    if stage in ("all","analysis"):
        for name in ("validation","real_evidence","map_checks","measurement_audit",
                     "natural_transfer","field_contrasts","spectral_audit","support_stress","dose_response"):
            call(name)
    if stage in ("all","transfer-loso") or (stage=="analysis" and not (ROOT/"outputs/transfer_loso/matched.csv").exists()):
        call("transfer_loso","all")
    if stage in ("all","analysis","transfer-loso"):
        call("field_weighting")
    if stage in ("all","analysis"):
        for name in ("figures","paper","render_paper"):
            call(name)
    if stage in ("all","cross"):
        if not (ROOT/"outputs/observed_evidence.parquet").exists():
            call("real_evidence")
        for name in ("robust_training","robust_eval","cross_infer"):
            call(name)
    if stage in ("notebook","all"):
        call("build_notebook")
    if stage=="replay":
        if not slot.isidentifier():
            raise ValueError("Use a new directory name with only identifier characters.")
        call("check_notebook","full",slot)
    if stage in ("all","test","verify"):
        call("run_checks")
    if stage in ("all","verify"):
        call("audit_lineage")
    if stage=="verify":
        for name in ("reproduction_audit","report","package_review","verify_delivery"):
            call(name)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("--slot",default="fresh_check",help="Empty directory name under .local for a notebook replay")
    args=parser.parse_args()
    run_stage(args.stage,args.slot)
