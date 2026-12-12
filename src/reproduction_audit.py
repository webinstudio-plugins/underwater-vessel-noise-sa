"""Compare a completed clean rebuild with modular results, including tree-storage padding."""
from common import *
import argparse
import re
import zlib
import joblib

def compare_models(a,b):
    """Identify any serialization-only difference without altering the original file."""
    report={"first":file_sha(a),"second":file_sha(b)}
    report["identical_bytes"]=report["first"]==report["second"]
    if report["identical_bytes"]:
        return report
    first,second=[bytearray(zlib.decompress(p.read_bytes())) for p in (a,b)]
    assert len(first)==len(second)
    # Pickles below are two locally generated files, verified against their run manifests.
    left,right=joblib.load(a),joblib.load(b)
    assert left.keys()==right.keys()
    for name in ["seed","held_site","columns","alpha","scale"]:
        assert left[name]==right[name]
    for name in ["gb","detector","q05","q95"]:
        assert left[name].booster_.model_to_string()==right[name].booster_.model_to_string()
    assert left["mask_weights"].keys()==right["mask_weights"].keys()
    for name,tensor in left["mask_weights"].items():
        np.testing.assert_array_equal(tensor,right["mask_weights"][name])
    for name in ["classes_","coef_","intercept_","n_iter_"]:
        np.testing.assert_array_equal(getattr(left["platt"],name),getattr(right["platt"],name))
    offsets=0
    count=0
    pad_changes=0
    for ta,tb in zip(left["et"].estimators_,right["et"].estimators_,strict=True):
        sa,sb=ta.tree_.__getstate__(),tb.tree_.__getstate__()
        assert sa.keys()==sb.keys()
        for name in sa:
            np.testing.assert_equal(sa[name],sb[name])
        nodes=sa["nodes"]
        typ=nodes.dtype
        used=np.zeros(typ.itemsize,bool)
        for form,pos in typ.fields.values():
            used[pos:pos+form.itemsize]=True
        # Only contiguous unused bytes at the end of a structured row may be ignored.
        width=int(used.sum())
        assert width>0 and used[:width].all() and not used[width:].any()
        start=first.find(nodes[0].tobytes()[:width],offsets)
        assert start>=offsets
        p,q=[np.frombuffer(blob,dtype="u1",offset=start,count=nodes.nbytes).reshape(-1,typ.itemsize)
                 for blob in (first,second)]
        np.testing.assert_array_equal(p[:,used],q[:,used])
        np.testing.assert_array_equal(p[:,used],nodes.view("u1").reshape(-1,typ.itemsize)[:,used])
        pad_changes+=int(np.count_nonzero(p[:,~used]!=q[:,~used]))
        p[:,~used]=0
        q[:,~used]=0
        count+=len(nodes)
        offsets=start+nodes.nbytes
    assert first==second
    report.update(padding_only=True,node_count=count,tree_count=len(left["et"].estimators_),
          differing_padding_bytes=pad_changes,canonical_sha256=hashlib.sha256(first).hexdigest(),
          learned_parameters_equal=True)
    return report

def validate_execution(here):
    import nbformat
    ref=PAPER/"underwater_vessel_noise_solution.ipynb"
    recorded=read_json(here/"check.json")
    assert recorded==read_json(OUT/"notebook_check.json")
    assert recorded["mode"]=="full" and recorded["notebook_sha256"]==file_sha(ref)
    n,b=[nbformat.read(p,as_version=4) for p in (ref,here/"executed.ipynb")]
    nbformat.validate(n)
    nbformat.validate(b)
    counts=[]
    for c,d in zip(n.cells,b.cells,strict=True):
        assert c.source==d.source and c.cell_type==d.cell_type and c.id==d.id
        if c.cell_type!="code":
            continue
        counts.append(d.execution_count)
        assert not any(out.output_type=="error" for out in d.outputs)
    assert counts==list(range(1,len(counts)+1))
    assert len(counts)==recorded["code_cells"]
    return {"cells":len(n.cells),"code_cells":len(counts),"run_in_order":True,
            "source_sha256":file_sha(ref),"seconds":recorded["seconds"]}

def compare_html(here):
    def render_text(p):
        doc=p.read_text(encoding="utf8")
        doc,n=re.subn(r"The all-site fit took [0-9.]+ min after preprocessing and used [0-9.]+ GiB peak memory",
                 "[measured fit time and memory]",doc)
        doc,m=re.subn(r"Loading and scoring 1,500 windows took [0-9.]+ s","[measured inference time]",doc)
        assert n==m==1
        return doc
    doc=Path("submission_writeup/research_writeup.html")
    assert render_text(ROOT/doc)==render_text(here/doc)

def audit_run(slot):
    if slot is None:
        current=read_json(OUT/"notebook_check.json")
        candidates=[p.parent.name for p in (ROOT/".local").glob("*/check.json")
                    if p.parent.name.isidentifier() and read_json(p)==current]
        assert len(candidates)==1,"Pass the directory name of the clean notebook run"
        slot=candidates[0]
    assert slot.isidentifier()
    here=(ROOT/".local"/slot).resolve()
    assert here.is_relative_to((ROOT/".local").resolve())
    execution=validate_execution(here)
    study={}
    for f in sorted((here/"models").glob("*.joblib")):
        name=f.name
        if name.startswith("loso_"):
            record=f"fold_{name[5:7]}.json"
        elif name=="submission_cpu.joblib":
            record="fold_00.json"
        else:
            assert name=="transfer_cpu.joblib"
            record="transfer_model.json"
        for root in (ROOT,here):
            assert read_json(root/"outputs"/record)["sha256"]==file_sha(root/"models"/name)
        study[name]=compare_models(MODELS/name,f)
    assert len(study)==12
    for f in sorted((here/"models/transfer_loso").glob("model_*.joblib")):
        name=f.name
        record=f"fold_{name[6:8]}.json"
        for root in (ROOT,here):
            assert read_json(root/"outputs/transfer_loso"/record)["sha256"]==file_sha(
                     root/"models/transfer_loso"/name)
        study["transfer_loso/"+name]=compare_models(MODELS/"transfer_loso"/name,f)
    assert len(study)==22
    outputs={}
    # All data products emitted by the clean notebook. Stage timings vary and belong
    # to the run record. Fold-specific model hashes are compared separately above.
    for dirname in ("cache","cache/transfer_loso","figures","outputs","outputs/transfer_loso","submissions"):
        for f in sorted((here/dirname).glob("*.*")):
            if f.suffix.lower() not in (".parquet",".csv",".png",".npy",".sha256",".json"):
                continue
            # The module's design digest includes script checksums, whereas the independent
            # notebook hashes its generated input data and includes all code directly.
            if f.name.startswith("fold_") or f.name in {"design.json","manifest.json",
                                                      "transfer_model.json","submission_audit.json",
                                                      "transfer_submission_audit.json"}:
                continue
            rel=f.relative_to(here)
            assert (ROOT/rel).is_file(),rel
            outputs[rel.as_posix()]=file_sha(f)==file_sha(ROOT/rel)
    hashes_m=read_json(OUT/"transfer_loso/design.json")["inputs"]
    hashes_n=read_json(here/"outputs/transfer_loso/design.json")["inputs"]
    assert hashes_m==hashes_n
    assert read_json(OUT/"transfer_loso/manifest.json")["cache"]==read_json(here/"outputs/transfer_loso/manifest.json")["cache"]
    compare_html(here)
    result={"notebook":execution,"models":study,"identical_outputs":sum(outputs.values()),
        "output_count":len(outputs),"files":outputs,"html_matches_apart_from_runtime_and_memory":True}
    save_json(OUT/"reproduction_audit.json",result)
    print("Matched data products",sum(outputs.values()),"/",len(outputs))
    print("Model files with padding differences", [k for k,v in study.items() if not v["identical_bytes"]])
    print("Other changed data products",[k for k,v in outputs.items() if not v])
    assert all(outputs.values())
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("slot",nargs="?")
    args=parser.parse_args()
    audit_run(args.slot)
