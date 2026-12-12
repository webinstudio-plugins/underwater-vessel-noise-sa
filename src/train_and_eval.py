"""Train once per held station and once on all early stations for the matched time test.

This module has no competition CSV reader. Every estimator consumes only SA-derived arrays.
"""
from common import *
from features import acoustic_features
from mask_net import BandMask, train_masks, mask_predict, torch
import gc
import joblib
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score

LADDER = {"constant":"Constant 0.2461","floor_min":"Minimum","floor_p10":"10th percentile",
          "floor_p20":"20th percentile","smooth":"Smooth + broadband","nmf":"Rank-one NMF",
          "tree":"Feature trees","net":"Band masks","pred":"Ensemble"}
NOMINAL = (50,70,80,90,95)
EPOCHS = 14
STACK_FEATURES = ["net","gb","et","tree","gb_logit","net_logit","point","prob",
                  "floor_p10","nmf","nmf_resid","all_range","ship_range","all_lag","all_peakfrac",
                  "n_bands","n_time","all_cpa_corr","ship_high_corr","spectral_entropy","svd_pow_1"]

def partition_arrays(part):
    df = pd.read_parquet(CACHE / f"{part}_design.parquet")
    feat = pd.read_parquet(CACHE / f"{part}_features.parquet")
    mix = np.load(CACHE / f"{part}_mix.npy",mmap_mode="r")
    assert len(df)==len(feat)==len(mix)
    return df,feat,mix

def fold_keys(sid, meta, fit, cal):
    """Both foreground and background must clear station, shared-recorder and time exclusions."""
    rec = pd.read_csv(RAW / "recorders.csv")
    same = rec.site.str.split().str[0].astype(int)==sid
    banned = set(rec.recorder[same])
    bad = ((meta.site==sid) | meta.recorder.isin(banned)).to_numpy()
    def eligible(df,part):
        bg = df.bg.to_numpy()
        d = df.source_row.to_numpy()
        assert (meta.part.to_numpy()[bg]==part).all()
        assert (meta.part.to_numpy()[d[d>=0]]==part).all()
        use = ~bad[bg] & ((d<0)|~bad[d])
        for key in [bg[use],d[use&(d>=0)]]:
            assert sid not in set(meta.site.to_numpy()[key])
            assert not set(meta.recorder.to_numpy()[key]) & banned
        return use
    tr = np.flatnonzero(eligible(fit,"fit"))
    keep = eligible(cal,"cal")
    # Independent calibration periods: earlier for blending + quantiles, later for conformity.
    group = np.zeros(len(meta),int)
    for _,g in meta[meta.part=="cal"].groupby("site"):
        lim = g.start.iloc[len(g)//2]
        group[g.index[g.start+pd.Timedelta(minutes=75)<=lim]] = 1
        group[g.index[g.start>=lim]] = 2
    a = group[cal.bg.to_numpy()]
    d = cal.source_row.to_numpy()
    c = np.where(d>=0,group[d],a)
    first = np.flatnonzero(keep&(a==1)&(c==1))
    second_all = np.flatnonzero(keep&(a==2)&(c==2))
    # One draw per base recording in the final conformal step.
    second = cal.iloc[rng_for(918).permutation(second_all)].drop_duplicates("bg").index.to_numpy()
    def all_sources(df, idx):
        z = df.iloc[idx]
        return (set(z.bg)|set(z.source_row))-{-1}
    ft, ca, co = all_sources(fit,tr), all_sources(cal,first), all_sources(cal,second)
    assert not (ft&ca or ft&co or ca&co)
    assert len(co)>100 and len(ca)>100
    return tr, first, second, sorted(banned)

def boost(args=None, classifier=False):
    params = dict(n_estimators=500, learning_rate=.05, num_leaves=41, min_child_samples=64,
          max_bin=127, colsample_bytree=.66, reg_lambda=3., subsample=.86,subsample_freq=1,
          random_state=SEED,n_jobs=THREADS,verbosity=-1,deterministic=True,device_type="cpu",
          force_col_wise=True)
    params.update(args or {})
    return (lgb.LGBMClassifier if classifier else lgb.LGBMRegressor)(**params)

def raw_heads(bundle, feat, mix):
    """No batch normalization updates or adaptive steps at prediction time."""
    assert list(feat.columns)==bundle["columns"]
    f = feat.reset_index(drop=True)
    gb = bundle["gb"].predict(f,num_threads=THREADS)
    et = bundle["et"].predict(f)
    logit = bundle["detector"].predict(f,raw_score=True,num_threads=THREADS)
    p0,d0 = mask_predict(bundle["mask"],mix)
    p1,d1 = mask_predict(bundle["mask"],mix[:,::-1,:])
    df = pd.DataFrame({"gb":np.clip(gb,0,1),"et":et,"gb_logit":logit,"net":(p0+p1)*.5,
                       "net_logit":(d0+d1)*.5,"constant":.2461})
    df["tree"] = .83*df.gb+.17*df.et
    for k in LADDER:
        if k in f:
            df[k] = f[k]
    return df

def combine(bundle,raw):
    alpha = bundle["alpha"]
    mean = np.clip(raw.net.to_numpy()*alpha+raw.tree.to_numpy()*(1-alpha),0,1)
    prob = bundle["platt"].predict_proba(raw[["gb_logit","net_logit"]])[:,1]
    return raw.assign(pred=mean, score=prob)

def interval_features(pred,feat):
    df = pred.copy()
    df["point"] = df.pred
    df["prob"] = df.score
    for col in STACK_FEATURES:
        if col not in df:
            df[col] = feat[col].to_numpy()
    return df[STACK_FEATURES]

def spreads(bundle, pred, feat):
    mat = interval_features(pred,feat)
    centre = pred.pred.to_numpy()
    left = np.maximum(.02,centre-bundle["q05"].predict(mat,num_threads=THREADS))
    right = np.maximum(.02,bundle["q95"].predict(mat,num_threads=THREADS)-centre)
    return left,right

def predict_bundle(bundle, feat, mix, intervals=True):
    point = combine(bundle,raw_heads(bundle,feat,mix))
    if intervals:
        a,b = spreads(bundle,point,feat)
        for k in NOMINAL:
            fac = bundle["scale"][k]
            point[f"lo{k}"] = np.maximum(0,point.pred.to_numpy()-fac*a)
            point[f"hi{k}"] = np.minimum(1,point.pred.to_numpy()+fac*b)
    assert np.isfinite(point.to_numpy()).all()
    assert point.pred.between(0,1).all() and point.score.between(0,1).all()
    return point

def fit_calibration(bundle, cal, features, mix, a, b):
    """Blend and Platt fit on early calibration. Quantile radii rescaled on later records."""
    ya, yb = cal.y.to_numpy()[a],cal.y.to_numpy()[b]
    fa,fb = features.iloc[a],features.iloc[b]
    raw = raw_heads(bundle,fa,mix[a])
    diff = raw.net.to_numpy()-raw.tree.to_numpy()
    alpha = float(np.clip(diff@(ya-raw.tree.to_numpy())/(diff@diff+EPS),.25,.90))
    bundle["alpha"] = alpha
    bundle["platt"] = LogisticRegression(alpha=2.,random_state=SEED,max_iter=500).fit(
                  raw[["gb_logit","net_logit"]],ya>0)
    pred = combine(bundle,raw)
    mat = interval_features(pred,fa)
    for name,q in [("q05",.05),("q95",.95)]:
        learner = boost(dict(n_estimators=160,num_leaves=15,objective="quantile",alpha=q,min_child_samples=50))
        bundle[name] = learner.fit(mat, ya)
    c = combine(bundle,raw_heads(bundle,fb,mix[b]))
    left,right = spreads(bundle,c,fb)
    error = yb-c.pred.to_numpy()
    scale = np.sort(np.maximum(-error/left,error/right))
    bundle["scale"] = {k:float(scale[min(len(scale),math.ceil((len(scale)+1)*k/100))-1]) for k in NOMINAL}
    return bundle

def make_mask(weights):
    model = BandMask()
    model.encoder.to(memory_format=torch.channels_last)
    model.load_state_dict(weights)
    return model.eval()

def save_bundle(bundle,path):
    # Store weights only for the torch part. No training recordings accompany the checkpoint.
    state = {k:v for k,v in bundle.items() if k!="mask"}
    state["mask_weights"] = {k:v.detach().numpy().copy() for k,v in bundle["mask"].state_dict().items()}
    joblib.dump(state,path,compress=2)

def load_bundle(path):
    # Only load the locally generated, trusted checkpoint.
    state = joblib.load(path)
    weights = {k:torch.from_numpy(v) for k,v in state.pop("mask_weights").items()}
    state["mask"] = make_mask(weights)
    return state

def model_path(sid):
    return MODELS / ("submission_cpu.joblib" if sid==0 else f"loso_{sid:02d}.joblib")

def fit_fold(sid, reuse=None):
    meta,obs = read_windows()
    df,x,z = partition_arrays("fit")
    cal,xc,zc = partition_arrays("cal")
    tr,ca,co,ban = fold_keys(sid,meta,df,cal)
    start = time.perf_counter()
    bundle = {"columns":list(x.columns),"held_site":sid,"seed":SEED}
    provenance = {"site":sid,"banned_recorders":ban,"training":len(tr),"backgrounds":df.bg.iloc[tr].nunique(),
                  "stack":len(ca),"conformal":len(co)}
    for name,ix,des in [("fit",tr,df),("tune",ca,cal),("conf",co,cal)]:
        provenance[name+"_sites"] = sorted(des.site.iloc[ix].unique())
        provenance[name+"_donors"] = sorted(set(des.source_site.iloc[ix])-{0})
        provenance[name+"_hash"] = hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()
    print(f"Hold out {sid}: {len(tr):,} train / {len(ca):,} blend / {len(co):,} conformity",flush=True)
    if reuse is not None:
        # Two stations carry the same recorder token. Reuse only if all three sets match.
        old = read_json(OUT / f"fold_{reuse:02d}.json")
        assert ban==old["banned_recorders"]
        for k in ("fit_hash","tune_hash","conf_hash"):
            assert old[k]==provenance[k]
        assert old["sha256"]==file_sha(model_path(reuse))
        bundle = load_bundle(model_path(reuse))
        bundle["held_site"] = sid
        save_bundle(bundle,model_path(sid))
        provenance.update(net_seconds=0.,fit_seconds=0.,reused_from=reuse,
                          alpha=bundle["alpha"],scale=bundle["scale"],peak_MiB=peak_mib(),
                          sha256=file_sha(model_path(sid)),model_MiB=model_path(sid).stat().st_size/(2**20))
        save_json(OUT / f"fold_{sid:02d}.json",provenance)
        return bundle
    bundle["mask"] = train_masks(z[tr],df.iloc[tr],obs,epochs=EPOCHS)
    provenance["net_seconds"] = time.perf_counter()-start
    X, y = x.iloc[tr],df.y.to_numpy()[tr]
    bundle["gb"] = boost().fit(X,y)
    bundle["et"] = ExtraTreesRegressor(n_estimators=72,max_features=.18,min_samples_leaf=16,
                    max_depth=19,n_jobs=THREADS,random_state=SEED).fit(X,y)
    bundle["et"].n_jobs = 1   # prediction reduction order is fixed
    bundle["detector"] = boost({"n_estimators":350},classifier=True).fit(X,y>0)
    del X,x,z
    gc.collect()
    fit_calibration(bundle,cal,xc,zc,ca,co)
    provenance["fit_seconds"] = time.perf_counter()-start
    provenance["alpha"] = bundle["alpha"]
    provenance["scale"] = bundle["scale"]
    save_bundle(bundle,model_path(sid))
    provenance["model_MiB"] = model_path(sid).stat().st_size/(2**20)
    provenance["sha256"] = file_sha(model_path(sid))
    provenance["peak_MiB"] = peak_mib()
    save_json(OUT / f"fold_{sid:02d}.json",provenance)
    # Equality check after a real save/reload, confined to calibration data.
    other = load_bundle(model_path(sid))
    sample = ca[:32]
    before = predict_bundle(bundle,xc.iloc[sample],zc[sample])
    after = predict_bundle(other,xc.iloc[sample],zc[sample])
    np.testing.assert_allclose(before,after,rtol=1e-7,atol=1e-8)
    print(f"Fold {sid}: saved {provenance['model_MiB']:.1f} MiB, mask weight {bundle['alpha']:.3f}",flush=True)
    return other

def shuffled_views(mix):
    """Two energy-preserving stress tests, applied only to late SA validation."""
    rng = rng_for(770)
    idx = np.arange(len(mix))
    order = np.argsort(rng.random((len(mix),15)),axis=1)
    time_out = mix[idx[:,None],order,:]
    band_out = mix.copy()
    for i,row in enumerate(mix):
        valid = np.flatnonzero(np.isfinite(row).any(0))
        band_out[i][:,valid] = row[:,rng.permutation(valid)]
    return {"time_shuffle":time_out,"band_shuffle":band_out}

def eval_fold(sid, bundle):
    """Same examples for all methods and both splits. Unchanged natural cases scored separately."""
    assert sid == bundle["held_site"]
    design,x,mix = partition_arrays("late")
    ind = np.flatnonzero(design.site==sid) if sid else np.arange(len(design))
    ys = design.iloc[ind].reset_index(drop=True)
    z = mix[ind]
    scored = predict_bundle(bundle,x.iloc[ind],z)
    out = pd.concat([ys,scored],axis=1)
    if sid:
        assert (ys.source_site.isin([0,sid])).all() and (ys.site==sid).all()
        for name,view in shuffled_views(z).items():
            np.testing.assert_allclose(np.nansum(energy(z),(1,2)),np.nansum(energy(view),(1,2)),rtol=1e-12)
            zz = predict_bundle(bundle,acoustic_features(view),view,intervals=False)
            out[name] = zz.pred
            out[name+"_score"] = zz.score
    out.to_parquet(OUT / f"controlled_{sid:02d}.parquet",index=False)
    if not sid:
        return
    # Every real recording is scored once by a model which never saw its station.
    meta,obs = read_windows()
    matrix = pd.read_parquet(CACHE / "natural_features.parquet")
    ix = meta.index[meta.site==sid].to_numpy()
    preds = []
    for pos in range(0,len(ix),4096):
        indices = ix[pos:pos+4096]
        preds.append(predict_bundle(bundle,matrix.iloc[indices],obs[indices]))
    raw = pd.concat(preds,ignore_index=True)
    raw["row"] = ix
    # Two provenance-led sensitivity checks, no learned adaptation.
    for col,select,sl in [("no_first",meta.site.isin(SHORT), (0,slice(None))),
                          ("no_top",meta.sample_rate_hz.eq(12000), (slice(None),slice(23,None)))]:
        choose = np.flatnonzero(select.to_numpy()[ix])
        if not len(choose):
            continue
        altered = obs[ix[choose]].copy()
        altered[:,sl[0],sl[1]] = np.nan
        change = predict_bundle(bundle,acoustic_features(altered),altered,intervals=False)
        for alg in ("pred","score","floor_p10","smooth","nmf"):
            raw.loc[choose,col+"_"+alg] = change[alg].to_numpy()
    raw.to_parquet(OUT / f"unmodified_{sid:02d}.parquet",index=False)
    imp = pd.DataFrame({"site":sid,"feature":bundle["columns"],
                        "gain":bundle["gb"].booster_.feature_importance("gain")})
    imp.to_csv(OUT / f"gain_{sid:02d}.csv",index=False)

def measure(y,point,evidence):
    a,p,s = map(np.asarray,(y,point,evidence))
    assert np.isfinite(a+p+s).all()
    rmse = float(np.sqrt(np.mean((a-p)**2)))
    return dict(n=len(a),rmse=rmse,one_minus_rmse=1.-rmse,mae=float(np.abs(a-p).mean()),
                bias=float((p-a).mean()),auc=float(roc_auc_score(a>0,s)) if (a>0).std()>0 else np.nan)

def score_ladder():
    cv = pd.concat([pd.read_parquet(OUT / f"controlled_{k:02d}.parquet") for k in SITES],ignore_index=True)
    temporal = pd.read_parquet(OUT / "controlled_00.parquet")
    assert cv.example.is_unique and cv.example.equals(temporal.example) and cv.y.equals(temporal.y)
    meta,_ = read_windows()
    natural = pd.concat([pd.read_parquet(OUT / f"unmodified_{k:02d}.parquet") for k in SITES],ignore_index=True)
    assert np.array_equal(natural.row,np.arange(len(meta)))
    natural = meta.merge(natural,on="row",validate="1:1")
    natural.to_parquet(OUT / "natural_oof.parquet",index=False)
    cv.to_parquet(OUT / "loso_oof.parquet",index=False)
    stats = []
    for scheme,rows in [("LOSO",cv),("time",temporal)]:
        for site,g in [(0,rows),*rows.groupby("site")]:
            for alg,method in LADDER.items():
                s = g.score if alg=="pred" else g.net_logit if alg=="net" else g.gb_logit if alg=="tree" else g[alg]
                if alg=="constant":
                    s = np.full(len(g),.5)
                stats.append({"scheme":scheme,"site":site,"key":alg,"method":method,**measure(g.y,g[alg],s)})
    table = pd.DataFrame(stats)
    table.to_csv(OUT / "benchmark.csv",index=False)
    print(table[table.site==0].round(6).to_string(index=False),flush=True)
    return cv,temporal,natural

def run_folds(folds=None, predict_only=False):
    if folds is None:
        folds = (0,*SITES)
    trained = set()
    for sid in folds:
        if not predict_only:
            with timed(f"fit_{sid:02d}"):
                bundle = fit_fold(sid, reuse=2 if sid==6 and 2 in trained else None)
                trained.add(sid)
        else:
            bundle = load_bundle(model_path(sid))
        with timed(f"evaluate_{sid:02d}"):
            eval_fold(sid,bundle)
        del bundle
        gc.collect()
    if all((OUT/f"controlled_{k:02d}.parquet").is_file() for k in (0,*SITES)):
        score_ladder()

if __name__=="__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold",type=int,nargs="+")
    ap.add_argument("--predict-only",action="store_true")
    args = ap.parse_args()
    run_folds(args.fold,args.predict_only)
