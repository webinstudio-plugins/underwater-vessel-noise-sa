"""Frozen challenge to the two earlier-time models using additional untouched SA periods."""
from common import *
from scipy.interpolate import PchipInterpolator
from mixture_sim import add_reference, planned_shares
from dose_response import reserved_dose_pairs, paired_dose_ci
from train_and_eval import measure, load_bundle, predict_bundle
from transfer import alternative_data, transfer_predict
from robust_training import ancestor_models, robust_features, robust_predict, ROBUST_PATH

def reserved_cross_design():
    """No main-validation window, library donor or previous dose pair is eligible."""
    meta,_ = read_windows()
    evidence = pd.read_parquet(OUT/"observed_evidence.parquet")
    assert meta.row.equals(evidence.row)
    old = pd.read_parquet(CACHE/"late_design.parquet")
    earlier = reserved_dose_pairs()
    donors = pd.read_parquet(CACHE/"donors.parquet")
    excluded = set(old.bg)|set(earlier.bg)|set(earlier.source)|set(donors.row)
    free = (meta.part=="late")&(meta.n_min==15)&~meta.row.isin(excluded)
    valid = meta[free]
    sites = sorted(valid.site.unique())
    assert sites==[1,5,13]
    target = free&evidence.pulse
    rows = []
    for sid in sites:
        rng = rng_for(930,sid)
        source = np.repeat(meta.index[target&(meta.site!=sid)].to_numpy(),3)
        candidates = meta.index[free&~target&(meta.site==sid)].to_numpy()
        bases = rng.choice(candidates,len(source),replace=False)
        for j,(i,b) in enumerate(zip(source,bases)):
            rows.append(dict(source=i,bg=b,source_wid=meta.wid[i],wid=meta.wid[b],
                        src_site=meta.site[i],site=sid,src_date=meta.start[i].date(),date=meta.start[b].date(),
                        time_factor=(.55,1.,1.65)[j%3]))
    p = pd.DataFrame(rows)
    p["y"] = planned_shares(rng_for(931),len(p))
    assert p.bg.is_unique and p.site.ne(p.src_site).all() and not set(p.bg)&set(p.source)
    assert not (set(p.source)|set(p.bg))&excluded
    assert p.groupby("source").size().eq(6).all()
    return p

def fresh_crossings():
    """Apply a smooth, nonlinear time map and independent curved frequency response."""
    g = reserved_cross_design()
    _,obs = read_windows()
    rng = rng_for(933)
    n = len(g)
    source = obs[g.source.to_numpy()].astype(float)
    t = np.arange(15)
    # A monotone yet non-uniform clock covers different sub-windows. The outer
    # samples approach the boundaries continuously, without repeating a long flat edge.
    rates = np.exp(gaussian_jitter(rng,n))
    cumulative = np.c_[np.zeros(n),np.cumsum(rates,axis=1)]
    scaled = 14*cumulative/cumulative[:,[-1]]-7
    factor = g.time_factor.to_numpy()[:,None]
    centre = rng.uniform(-2.3,2.3,(n,1))
    times = 7.+7.*np.tanh((factor*scaled+centre)/7.)
    flip = rng.random(n)<.5
    times[flip] = 14.-times[flip]
    record = np.arange(n)[:,None]
    # Cubic Hermite interpolation of the individual level tracks, then integration in energy.
    poly = PchipInterpolator(t,source,axis=1)
    idx = np.minimum(np.floor(times).astype(int),13)
    frac = (times-idx)[:,:,None]
    values = poly.c[0,idx,record,:]
    for q in (1,2,3):
        values = values*frac+poly.c[q,idx,record,:]
    for i in (0,n//2,n-1):
        np.testing.assert_allclose(values[i],PchipInterpolator(t,source[i],axis=0)(times[i]),atol=1e-8)
    x = np.linspace(-1.,1.,25)[None,:]
    curve = rng.uniform(-6.,6.,(n,1))*x + rng.uniform(-5.,5.,(n,1))*(x*x-1/3)
    centre_f = rng.uniform(-.9,.9,(n,1))
    curve += rng.uniform(-8.,5.,(n,1))*np.exp(-.5*((x-centre_f)/rng.uniform(.07,.35,(n,1)))**2)
    channel = values+curve[:,None,:]
    mix,y,_,_ = add_reference(obs[g.bg.to_numpy()],energy(channel),g.y.to_numpy())
    np.testing.assert_allclose(y,g.y,atol=1e-12)
    assert np.isfinite(mix).all()
    return g,mix

def gaussian_jitter(rng,n):
    raw = rng.normal(size=(n,16))
    return .23*raw[:,:-2]+.39*raw[:,1:-1]+.23*raw[:,2:]

def evaluate_cross():
    """Run exactly once after training, never update a parameter here."""
    from_design = read_json(OUT/"cross_model.json")
    assert from_design["sha256"]==file_sha(ROBUST_PATH)
    state = load_bundle(ROBUST_PATH)
    previous = ancestor_models()
    results = []
    check = pd.read_csv(OUT/"transfer_benchmark.csv")
    for view in ("original","field","channel","fresh"):
        if view=="fresh":
            g,z = fresh_crossings()
            features = robust_features(z)
        else:
            if view=="original":
                g = pd.read_parquet(CACHE/"late_design.parquet")
                z = np.load(CACHE/"late_mix.npy",mmap_mode="r")
                features = robust_features(z,pd.read_parquet(CACHE/"late_features.parquet"))
            else:
                g,z = alternative_data("late",view)
                features = robust_features(z)
        score = robust_predict(state,previous,features,z)
        # Reconstruct both earlier frozen predictors on the independent trial.
        evaluations = [("Cross",score.pred,score.score)]
        if view=="fresh":
            simple = features[previous[0]["columns"]]
            primary = predict_bundle(previous[0],simple,z,intervals=False)
            other = transfer_predict(previous[1],simple,z)
            evaluations += [("Primary",primary.pred,primary.score),("Broader",other.pred,other.score)]
            g["Primary"],g["Broader"],g["Cross"] = primary.pred,other.pred,score.pred
            g["Primary_score"],g["Broader_score"],g["Cross_score"] = primary.score,other.score,score.score
            g.to_parquet(OUT/"cross_holdout.parquet",index=False)
            interval = paired_dose_ci(g,(g.Broader-g.y).to_numpy()**2,(g.Cross-g.y).to_numpy()**2)
            interval["unique_reference_pool"] = g.source.nunique()
            interval["unique_positive_references"] = g.source[g.y>0].nunique()
            interval["unique_backgrounds"] = g.bg.nunique()
            save_json(OUT/"cross_interval.json",interval)
        for name,probs,detection in evaluations:
            results.append(dict(view=view,method=name,**measure(g.y,probs,detection)))
        print(view,"scored",len(g),flush=True)
    frame = pd.concat([check,pd.DataFrame(results)],ignore_index=True)
    frame.to_csv(OUT/"cross_benchmark.csv",index=False)
    table = frame.pivot(index="view",columns="method",values="rmse")
    m = table.loc[["original","field","channel"]].pow(2).mean()
    # Design rules chosen before the first evaluation. All are SA-only comparisons.
    winner = bool(m.Cross<m.Broader and
                table.at["original","Cross"]<=table.at["original","Broader"]+.015 and
                table.at["fresh","Cross"]<=table.at["fresh","Broader"]-.003)
    decision = dict(qualifies=winner,old_views_mse=m.to_dict(),fresh_gain=interval["rmse_gain"],
               original_penalty=table.at["original","Cross"]-table.at["original","Broader"])
    save_json(OUT/"cross_decision.json",decision)
    print(frame.round(6).to_string(index=False))
    print(interval)
    print(decision)
    return frame

if __name__=="__main__":
    with timed("cross_validation"):
        evaluate_cross()
