"""Inference only. Load the final checkpoint before opening any challenge CSV."""
from common import *
from test_io import read_challenge
from features import acoustic_features
from train_and_eval import load_bundle, model_path, predict_bundle
from transfer import transfer_predict

def validate_submission(path,ids):
    frame = pd.read_csv(path, dtype=str)
    # Parse the saved decimal strings with Python's correctly rounded float conversion.
    for col in TARGETS:
        frame[col] = frame[col].map(float)
    assert list(frame.columns)==["ID",*TARGETS]
    assert len(frame)==1500 and frame.ID.is_unique and frame.ID.notna().all()
    assert frame.ID.equals(ids.ID)
    vals = frame[TARGETS].to_numpy(dtype=float)
    assert np.isfinite(vals).all() and np.min(vals)>=0 and np.max(vals)<=1
    return frame

def infer_submission(path=None):
    start = time.perf_counter()
    path = path or SUB / "sub1_v1.csv"
    info = read_json(OUT / "fold_00.json")
    assert file_sha(model_path(0))==info["sha256"]
    frozen = load_bundle(model_path(0))
    assert frozen["held_site"]==0 and frozen["seed"]==SEED
    ids,x = read_challenge()
    predictors = acoustic_features(x)
    scores = predict_bundle(frozen,predictors,x)
    result = ids.copy()
    result[TARGETS] = scores[["pred","score"]].to_numpy()
    # Raw floating predictions, no rounding, global scaling, targeting or post hoc thresholds.
    result.to_csv(path,index=False,lineterminator="\n")
    submitted = validate_submission(path,ids)
    np.testing.assert_array_equal(result[TARGETS].to_numpy(),submitted[TARGETS].to_numpy())
    took = time.perf_counter()-start
    # These diagnostics are downstream of the saved file and never feed a model.
    pd.concat([ids,scores[["lo90","hi90"]]],axis=1).to_csv(OUT / "inference_intervals.csv",index=False)
    record = dict(rows=len(result),columns=result.columns.tolist(),finite=True,in_range=True,ids_in_sample_order=True,
                  sha256=file_sha(path),checkpoint_sha256=info["sha256"],size_bytes=path.stat().st_size,
                  cpu_seconds_wall=took,process_peak_MiB=peak_mib(),
                  stats={k:{"min":result[k].min(),"mean":result[k].mean(),"median":result[k].median(),
                         "sd":result[k].std(ddof=0),"max":result[k].max()} for k in TARGETS})
    save_json(OUT / "submission_audit.json",record)
    print("Validated",len(submitted),"rows.",record["sha256"],flush=True)
    return submitted

def infer_if_qualified():
    """An independent candidate, selected on paired SA time checks before opening the CSV."""
    decision = read_json(OUT/"transfer_decision.json")
    if not decision["qualifies"]:
        print("The exploratory model did not pass the SA-only transfer criteria.")
        return None
    start = time.perf_counter()
    info = read_json(OUT/"transfer_model.json")
    path = MODELS/"transfer_cpu.joblib"
    assert info["sha256"]==file_sha(path)
    model = load_bundle(path)
    ids,x = read_challenge()
    pred = transfer_predict(model,acoustic_features(x),x)
    frame = ids.copy()
    frame[TARGETS] = pred[["pred","score"]].to_numpy()
    out = SUB/"sub2_transfer.csv"
    frame.to_csv(out,index=False,lineterminator="\n")
    checked = validate_submission(out,ids)
    np.testing.assert_array_equal(frame[TARGETS].to_numpy(),checked[TARGETS].to_numpy())
    audit = dict(rows=len(checked),columns=checked.columns.tolist(),finite=True,in_range=True,
        ids_in_sample_order=True,sha256=file_sha(out),size_bytes=out.stat().st_size,
        checkpoint_sha256=info["sha256"],cpu_seconds_wall=time.perf_counter()-start,process_peak_MiB=peak_mib(),
        stats={k:{"min":checked[k].min(),"mean":checked[k].mean(),"median":checked[k].median(),
                  "sd":checked[k].std(ddof=0),"max":checked[k].max()} for k in TARGETS})
    save_json(OUT/"transfer_submission_audit.json",audit)
    print("Secondary candidate validated",audit["sha256"])
    return checked

if __name__=="__main__":
    if "--transfer" in sys.argv:
        with timed("transfer_inference"):
            infer_if_qualified()
    else:
        with timed("inference"):
            infer_submission()
