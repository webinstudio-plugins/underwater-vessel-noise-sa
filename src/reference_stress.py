"""Paired stress tests for the ambiguity of a reference recording that includes background."""
from common import *
from mixture_sim import add_reference
from features import acoustic_features
from train_and_eval import load_bundle, model_path, predict_bundle

def reference_views(sub, obs, late):
    # This operation is defined only for controlled SA validation with known source IDs.
    assert sub.part.eq("late").all() and sub.kind.eq("port").all()
    assert sub.site.isin(PORTS).all() and sub.site.eq(sub.source_site).all()
    z = late[sub.index.to_numpy()].astype(float)
    source = obs[sub.source_row.to_numpy()].astype(float)
    b = obs[sub.bg.to_numpy()].astype(float)
    ok = np.isfinite(z)
    mb = np.where(ok,b,np.nan)
    v = np.where(ok,np.maximum(energy(z)-energy(b),0),0)
    # Controlled component already accounts for the varying speed, channel and residual bed.
    v = v/v.sum((1,2),keepdims=True)
    flank = np.median(np.concatenate([source[:,:3],source[:,-3:]],axis=1),axis=1)
    bed = np.where(ok,energy(flank[:,None,:]),0.)
    bed /= bed.sum((1,2),keepdims=True)
    views = {"original":z}
    for label,component in (("half_bed",.5*v+.5*bed),("raw_source",energy(source))):
        new,y,_,a = add_reference(mb,component,sub.y.to_numpy())
        np.testing.assert_allclose(y,sub.y,atol=1e-12)
        np.testing.assert_array_equal(np.isfinite(new),ok)
        # Same background, observed support and added-energy budget.
        np.testing.assert_allclose(a.sum((1,2)),np.nansum(energy(new),(1,2))*sub.y.to_numpy(),rtol=1e-12)
        views[label] = new
    return views

def stress_reference(sites=(0,*PORTS)):
    meta,obs = read_windows()
    design = pd.read_parquet(CACHE/"late_design.parquet")
    observations = np.load(CACHE/"late_mix.npy",mmap_mode="r")
    changes = []
    for s in sites:
        path = model_path(s)
        assert file_sha(path)==read_json(OUT/f"fold_{s:02d}.json")["sha256"]
        model = load_bundle(path)
        use = design.kind.eq("port")
        if s:
            use &= design.site.eq(s)
        g = design[use]
        assert (meta.part.to_numpy()[g.source_row]=="late").all()
        frames = []
        for key,view in reference_views(g,obs,observations).items():
            res = predict_bundle(model,acoustic_features(view),view)
            r = g[["example","site","y","wid","source_wid"]].reset_index(drop=True)
            frames.append(pd.concat([r.assign(scheme="LOSO" if s else "time",view=key),res],axis=1))
        changes.append(pd.concat(frames,ignore_index=True))
        del model
    comparisons = pd.concat(changes,ignore_index=True)
    output = []
    for (scheme,view),g in comparisons.groupby(["scheme","view"]):
        err = g.pred-g.y
        output.append(dict(scheme=scheme,view=view,n=len(g),mean_share=g.y.mean(),
             n_references=g.source_wid.nunique(),prediction=g.pred.mean(),mean_bias=err.mean(),
             mae=err.abs().mean(),rmse=np.sqrt(np.mean(err**2)),
             rmse_tree=np.sqrt(np.mean((g.tree-g.y)**2)),rmse_mask=np.sqrt(np.mean((g.net-g.y)**2)),
             rmse_nmf=np.sqrt(np.mean((g.nmf-g.y)**2)),coverage=((g.y>=g.lo90)&(g.y<=g.hi90)).mean()))
    result = pd.DataFrame(output)
    if set(sites)=={0,*PORTS}:
        comparisons.to_parquet(OUT/"reference_pairs.parquet",index=False)
        result.to_csv(OUT/"reference_stress.csv",index=False)
    print(result.round(5).to_string(index=False))
    return result

if __name__=="__main__":
    with timed("reference_stress"):
        stress_reference()
