"""Self-contained code-review archive. No raw challenge rows or held-out observations."""
from common import *
import zipfile
import subprocess
import tempfile

def package_review():
    dest=ROOT/"review"
    dest.mkdir(exist_ok=True)
    archive=dest/"cpu_solution_review.zip"
    version_note="""# CPU code review

This optional package is for the organizer's code review. Submit the separate PDF and notebook for research review. Do not post the archive publicly. It includes code and locally trained weights. It excludes input data, intermediate arrays, raw station results, IDs and challenge CSVs.

For primary inference, extract locally and place the official Test.csv and sample_submission.csv inside data/. Use Python 3.12.10 and the pinned packages. Only load these serialized estimators when their provenance and manifest hashes are trusted.

Run these commands at the extracted root.

~~~text
python -B src/infer.py
python -B src/infer.py --transfer
~~~

The second command runs only when the original exploratory model passed the SA validation criteria. The primary submission is submissions/sub1_v1.csv. See recorded_run.json for expected submission SHA-256 and hardware. Exact last-place floating values may change across math libraries, CPUs and versions.

To rebuild all estimators and figures, run the notebook in a new working directory with the official challenge files, including the extracted South African archive. The main README describes the modular implementation. Document printing dependencies are optional.
"""
    files=[ROOT/"README.md",ROOT/"requirements.txt",ROOT/"run_cpu.py",ROOT/"run_cpu.ps1",
           ROOT/".local/startup/sitecustomize.py",MODELS/"submission_cpu.joblib",MODELS/"transfer_cpu.joblib",
           OUT/"fold_00.json",OUT/"transfer_decision.json",OUT/"transfer_model.json",
           OUT/"environment.json",OUT/"benchmark.csv",OUT/"frozen_sources.json",
           OUT/"cross_design_locked.json",OUT/"cross_sources_locked.json",OUT/"numerical_correction.json",
           OUT/"cross_decision.json",OUT/"cross_benchmark.csv",OUT/"transfer_benchmark.csv",
           OUT/"transfer_sources_locked.json",PAPER/"underwater_vessel_noise_solution.ipynb",
           *sorted((ROOT/"src").glob("*.py")),*sorted((ROOT/"tests").glob("test_*.py"))]
    manifest = {"primary":read_json(OUT/"submission_audit.json"),"environment":read_json(OUT/"environment.json"),
            "primary_fit":read_json(OUT/"fold_00.json"),"transfer_fit":read_json(OUT/"transfer_model.json"),
            "cross_fit":read_json(OUT/"cross_model.json"),"seed":SEED}
    if read_json(OUT/"transfer_decision.json")["qualifies"]:
        manifest["secondary"]=read_json(OUT/"transfer_submission_audit.json")
    if read_json(OUT/"cross_decision.json")["qualifies"]:
        files += [MODELS/"cross_recorder_cpu.joblib",OUT/"cross_model.json"]
        manifest["cross"]=read_json(OUT/"cross_submission_audit.json")
        version_note += "\nFor the qualified additional candidate, run `python -B src/cross_infer.py`. This needs the three checkpoints. It reads all three and writes `submissions/sub3_cross.csv`.\n"
    version_note += """
Training used only the ten supplied acoustic stations, sorted within site and split in 60/15/25 proportions with a one-hour exclusion. The primary used 80,000 controlled fitting examples. It learned blending, score calibration and quantile models from the earlier portion of the middle block and uncertainty scaling from the later portion. The broader model used 80,000 earlier synthetic examples with augmented references and 10,000 middle-period calibration examples. No training used the final period. The standalone notebook gives the physics, preprocessing and held-station protocol.

For every delivered candidate, recorded_run.json reports the model hash, fit seconds, peak memory, checkpoint size, standalone inference wall time and output digest. Fit times are incremental and exclude common data preparation. Peak memory is the recorded process high water mark. The cross-recorder diagnostic uses the two earlier base models as well as its own fit. Its recorded change to a median-tie rule affected zero of 6,480,000 training and calibration features. No other input, code, or resource is needed for prediction beyond the standard dependencies and official challenge CSVs.

All training and calibration uses the supplied South African release only. The code checks archive digests and requires the original metadata. The prediction reader accepts the official lowercase sample filename or SampleSubmission.csv. No station name, timestamp, deployment coordinate or file name is a predictor. The held-station and time tests share each controlled mixture. The research notebook independently reproduces the paper, maps, both station comparisons and both submission files. The additional cross-recorder experiment is a separate diagnostic available in the modular code.
"""
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            destname=p.relative_to(ROOT).as_posix()
            assert not destname.startswith(("cache/","data/","submissions/"))
            z.write(p,destname)
        z.writestr("CODE_REVIEW.md",version_note)
        z.writestr("recorded_run.json",json.dumps(manifest,indent=2))
        z.writestr("CONTENTS.sha256","".join(f"{file_sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p in files:
            assert file_sha(p)==hashlib.sha256(z.read(p.relative_to(ROOT).as_posix())).hexdigest()
    replay = replay_archive(archive,manifest)
    save_json(OUT/"review_archive.json",{"bytes":archive.stat().st_size,"sha256":file_sha(archive),
                             "files":len(files)+3,"raw_challenge_files_included":False,"exact_csv_replay":replay})
    print(archive,archive.stat().st_size)
    return archive

def replay_archive(archive,manifest):
    """Extract the generated, locally trusted archive. Inference gets no project source path."""
    scratch=(ROOT/".local").resolve()
    here=Path(tempfile.mkdtemp(prefix="archive_check_",dir=scratch)).resolve()
    assert here.is_relative_to(scratch)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            assert (here/name).resolve().is_relative_to(here)
            assert not name.startswith(("data/","submissions/","cache/"))
        z.extractall(here)
    env=os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES":"","ACOUSTICS_DATA":str(DATA),
              "PYTHONPATH":str(here/".local/startup"),"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1"})
    scenarios=[("primary","sub1_v1.csv",["src/infer.py"])]
    if "secondary" in manifest:
        scenarios.append(("secondary","sub2_transfer.csv",["src/infer.py","--transfer"]))
    if "cross" in manifest:
        scenarios.append(("cross","sub3_cross.csv",["src/cross_infer.py"]))
    checks={}
    for role,outfile,args in scenarios:
        subprocess.run([sys.executable,"-B",*args],cwd=here,env=env,check=True)
        test=here/"submissions"/outfile
        assert test.read_bytes()==(SUB/outfile).read_bytes()
        checks[outfile]=file_sha(test)==manifest[role]["sha256"]
        assert checks[outfile]
    return checks

if __name__=="__main__":
    package_review()
