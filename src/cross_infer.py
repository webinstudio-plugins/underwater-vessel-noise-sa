"""Optional inference from the prequalified cross-recorder model and frozen parents."""
from common import *
from test_io import read_challenge
from infer import validate_submission
from train_and_eval import load_bundle
from robust_training import ROBUST_PATH, robust_predict, robust_features, ancestor_models

def cross_if_qualified():
    decision = read_json(OUT/"cross_decision.json")
    if not decision["qualifies"]:
        print("Cross-recorder model did not pass all three SA gates. No challenge rows read.")
        return None
    assert decision["fresh_gain"]>=.003 and decision["original_penalty"]<=.015
    assert decision["old_views_mse"]["Cross"]<decision["old_views_mse"]["Broader"]
    start = time.perf_counter()
    meta = read_json(OUT/"cross_model.json")
    assert file_sha(ROBUST_PATH)==meta["sha256"]
    checkpoint = load_bundle(ROBUST_PATH)
    parents = ancestor_models()
    ids,x = read_challenge()
    p = robust_predict(checkpoint,parents,robust_features(x),x)
    frame = ids.copy()
    frame[TARGETS] = p[["pred","score"]].to_numpy()
    target = SUB/"sub3_cross.csv"
    frame.to_csv(target,index=False,lineterminator="\n")
    checked = validate_submission(target,ids)
    np.testing.assert_array_equal(checked[TARGETS].to_numpy(),frame[TARGETS].to_numpy())
    record = dict(rows=len(checked),columns=checked.columns.tolist(),finite=True,in_range=True,
        ids_in_sample_order=True,sha256=file_sha(target),size_bytes=target.stat().st_size,
        checkpoint_sha256=meta["sha256"],cpu_seconds_wall=time.perf_counter()-start,process_peak_MiB=peak_mib(),
        stats={k:{"min":checked[k].min(),"mean":checked[k].mean(),"median":checked[k].median(),
                  "sd":checked[k].std(ddof=0),"max":checked[k].max()} for k in TARGETS})
    save_json(OUT/"cross_submission_audit.json",record)
    print("Validated additional candidate",record["sha256"])
    return checked

if __name__=="__main__":
    with timed("cross_inference"):
        cross_if_qualified()
