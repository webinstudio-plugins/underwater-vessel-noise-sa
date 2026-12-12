"""Exploratory earlier-period fit with cross-recorder additions and local variability features.

The two previous checkpoints are never updated. Only their uncalibrated fit-period heads
are used as possible constituents of this ensemble. No test inputs are loaded here.
"""
from common import *
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from mixture_sim import mask_background, planned_shares, add_reference, cpa_component, tint, PART_KEY
from features import acoustic_features, div, cosine, masked_mean, order_stats
from mask_net import train_masks, mask_predict
from train_and_eval import boost, save_bundle, load_bundle, model_path

ROBUST_PATH = MODELS/"cross_recorder_cpu.joblib"

def robust_windows(part,n):
    """Create a disjoint reference library in the fit or calibration period only."""
    assert part in ("fit","cal")
    rng = rng_for(788,PART_KEY[part])
    meta,obs = read_windows()
    checks = pd.read_parquet(OUT/"observed_evidence.parquet",columns=["row","pulse"])
    assert checks.row.equals(meta.row)
    # This screen uses only the 25 challenge frequencies. No low verification bands enter it.
    g = meta[meta.part==part].copy()
    g["prominent"] = checks.pulse[g.index].to_numpy()
    g["reserved"] = False
    for sid,subset in g[(g.n_min==15)&g.prominent].groupby("site"):
        keep = rng.choice(subset.index,math.ceil(.65*len(subset)),replace=False)
        g.loc[keep,"reserved"] = True
    for sid,subset in g[(g.n_min==15)&~g.prominent].groupby("site"):
        keep = rng.choice(subset.index,math.ceil(.08*len(subset)),replace=False)
        g.loc[keep,"reserved"] = True
    survey = g[~g.reserved]
    # Balance site diversity against repeated use of short field campaigns.
    counts = survey.groupby("site").size().reindex(SITES).to_numpy()
    prob = .55/counts.size+.45*np.sqrt(counts)/np.sqrt(counts).sum()
    sid = rng.choice(SITES,n,p=prob)
    bg = np.empty(n,dtype=int)
    for site in SITES:
        target = np.flatnonzero(sid==site)
        bg[target] = rng.choice(survey.index[survey.site==site],len(target))
    shares = planned_shares(rng,n)
    groups = rng.choice(["analytic","whole","motion","diffuse"],n,p=[.28,.21,.37,.14]).astype("U12")
    groups[shares==0] = "none"
    source = np.full(n,-1,dtype=int)
    for rec,idx in pd.DataFrame({"rec":meta.recorder.to_numpy()[bg]}).groupby("rec").groups.items():
        pool = g[g.reserved & (g.recorder!=rec)]
        for prominent in (False,True):
            use = np.isin(groups[idx],["whole","motion"] if prominent else ["diffuse"])
            ii = np.asarray(idx)[use]
            options = pool[pool.prominent==prominent]
            candidates = options.index.to_numpy()
            # Sample across sites without allowing a tiny donor collection to dominate.
            weight = 1/np.sqrt(options.groupby("site").row.transform("size").to_numpy())
            source[ii] = rng.choice(candidates,len(ii),p=weight/weight.sum())
    used = source>=0
    assert not set(bg)&set(source)
    assert (meta.recorder.to_numpy()[bg[used]]!=meta.recorder.to_numpy()[source[used]]).all()
    assert (meta.part.to_numpy()[np.r_[bg,source[used]]]==part).all()
    desc = pd.DataFrame(dict(site=sid,bg=bg,part=part,source=source,kind=groups,y=shares))
    print(part,desc.kind.value_counts().to_dict(),"backgrounds",desc.bg.nunique(),
          "recorded sources",len(np.unique(source[used])),flush=True)
    z = np.empty((n,15,25),np.float32)
    for i in range(0,n,384):
        sl = slice(i,min(n,i+384))
        batch = desc.iloc[sl]
        q = len(batch)
        raw,fs,holes = mask_background(rng,obs[batch.bg.to_numpy()])
        param,*_ = cpa_component(rng,q,flat=rng.random(q)<.12)
        ref = param.copy()
        ix = np.flatnonzero(batch.source.to_numpy()>=0)
        donor = energy(obs[batch.source.to_numpy()[ix]])
        assert np.isfinite(donor).all()
        ref[ix] = donor
        kinds = batch.kind.to_numpy()[ix]
        # Modulate a measured trajectory. Variable speed, partial crossing, reversal
        # and a smooth frequency response act before the known energy is added.
        warp = kinds=="motion"
        if warp.any():
            rows = ix[warp]
            measured = donor[warp]
            k = len(rows)
            t = np.arange(15,dtype=float)
            speed = np.exp(rng.uniform(np.log(.48),np.log(1.90),(k,1)))
            speed[rng.random(k)<.5] *= -1
            center = rng.uniform(-1.,15.,(k,1))
            where = rng.uniform(4.,10.,(k,1))+speed*(t-center)
            u = np.clip(where,0,14)
            a,b = np.floor(u).astype(int),np.ceil(u).astype(int)
            r = np.arange(k)[:,None]
            moving = measured[r,a]*(1-u+a)[:,:,None]+measured[r,b]*(u-a)[:,:,None]
            width = np.exp(rng.uniform(np.log(.85),np.log(15.),(k,1)))
            dome = (1.+((t-center)/width)**2)**(-rng.uniform(.35,1.15,(k,1)))
            baselevel = rng.uniform(.04,.85,(k,1))
            moving *= (baselevel+(1.-baselevel)*dome)[:,:,None]
            channel = tint(rng,k)*rng.uniform(.15,1.25,(k,1))
            ref[rows] = moving*energy(channel)[:,None,:]
        diffuse = kinds=="diffuse"
        if diffuse.any():
            rows = ix[diffuse]
            ambient = donor[diffuse]
            ambient /= ambient.sum((1,2),keepdims=True)
            prop = rng.uniform(.30,.95,(len(rows),1,1))
            ref[rows] = prop*ambient+(1.-prop)*param[rows]
        values,y,_,_ = add_reference(raw,ref,shares[sl])
        np.testing.assert_allclose(y,shares[sl],atol=1.e-12)
        z[sl] = values
    return desc,z

def fluctuation_block(x):
    """Level-dependent variation and local spectral contrast, per independent observation."""
    x = np.asarray(x,float)
    keep = np.isfinite(x)
    top = np.nanmax(x,axis=(1,2),keepdims=True)
    db = np.where(keep,x-top,0.)
    w = energy(db)*keep
    support = keep.any(1)
    norm = div(w.sum(1),w.sum((1,2))[:,None])
    mu = masked_mean(db,keep)
    q1,mid,q3 = order_stats(db,keep,(.25,.50,.75))
    dx = np.diff(db,axis=1)
    dy = np.diff(w,axis=1)
    ok = keep[:,1:]&keep[:,:-1]
    avg_pair = .5*(db[:,1:]+db[:,:-1])
    centred_pair = avg_pair-masked_mean(avg_pair,ok)[:,None]
    roughness = np.abs(dx)*ok
    roughness_rel = roughness-masked_mean(roughness,ok)[:,None]
    # Variation at the bottom and top of a track can help detect a second sound
    # source that fills its troughs. Band weights always sum to one per window.
    # Ties belong below the threshold. A common dB shift can leave a
    # rounding residue at equality, far below the export resolution.
    quiet = (avg_pair<=mid[:,None]+1.e-9)&ok
    loud = (~quiet)&ok
    sigma1 = masked_mean(roughness,quiet)
    sigma2 = masked_mean(roughness,loud)
    resid_f = db-gaussian_filter1d(db,1.15,axis=2,mode="nearest")
    neighbourhood = keep & np.roll(keep,1,axis=2)&np.roll(keep,-1,axis=2)
    neighbourhood[:,:,[0,-1]] = False
    d2 = np.diff(db,n=2,axis=1)
    delta2 = np.diff(w,n=2,axis=1)
    both = ok[:,:-1]&ok[:,1:]
    values = {"span":q3-q1,"skew":div(q3+q1-2*mid,q3-q1+.01),
           "trough":sigma1,"crest":sigma2,"ratio":div(sigma1-sigma2,sigma1+sigma2+.02),
           "level_diff_corr":cosine(centred_pair*ok,roughness_rel*ok),
           "median_gap":mu-mid,"relative_step":div(masked_mean(np.abs(dy),ok),masked_mean(w,keep)),
           "curvature":masked_mean(np.abs(d2),both),
           "power_curve":div(masked_mean(np.abs(delta2),both),masked_mean(w,keep)),
           "residual":masked_mean(np.abs(resid_f),neighbourhood),
           "resid_sd":np.sqrt(masked_mean((resid_f-masked_mean(resid_f,neighbourhood)[:,None])**2,neighbourhood))}
    out = {}
    for name,m in values.items():
        key = "local_"+name
        out[key+"_w"] = (m*norm).sum(1)
        for label,sl in (("lo",slice(None,8)),("mid",slice(8,15)),("hi",slice(15,None))):
            out[key+"_"+label] = masked_mean(m[:,sl],support[:,sl])
        out[key+"_spread"] = np.sqrt(masked_mean((m-masked_mean(m,support)[:,None])**2,support))
    df = pd.DataFrame(out,dtype="float32")
    assert np.isfinite(df.to_numpy()).all()
    return df

def robust_features(z,X=None):
    basic = acoustic_features(z) if X is None else X.reset_index(drop=True)
    extra = pd.concat([fluctuation_block(z[j:j+512]) for j in range(0,len(z),512)],ignore_index=True)
    return pd.concat([basic,extra],axis=1)

def ancestor_models():
    a,b = model_path(0),MODELS/"transfer_cpu.joblib"
    assert file_sha(a)==read_json(OUT/"fold_00.json")["sha256"]
    assert file_sha(b)==read_json(OUT/"transfer_model.json")["sha256"]
    return load_bundle(a),load_bundle(b)

def constituent_heads(state,previous,X,z):
    # Only these pre-calibration fit-period heads are used. Their parameters remain frozen.
    assert state["columns"]==list(X.columns)
    r,p = {},{}
    for label,obj in zip(("cross","prior","other"),(state,*previous)):
        A = X[obj["columns"]]
        a,u = mask_predict(obj["mask"],z)
        b,v = mask_predict(obj["mask"],z[:,::-1,:])
        r[label+"_net"] = .5*(a+b)
        p[label+"_net"] = .5*(u+v)
        r[label+"_gb"] = obj["gb"].predict(A,num_threads=THREADS).clip(0.,1.)
        p[label+"_gb"] = obj["detector"].predict(A,raw_score=True,num_threads=THREADS)
    return pd.DataFrame(r),pd.DataFrame(p)

def robust_predict(state,previous,X,z):
    pred,logits = constituent_heads(state,previous,X,z)
    assert list(pred.columns)==state["names"]==list(logits.columns)
    pred["pred"] = np.clip(pred.to_numpy()@state["weights"],0.,1.)
    pred["score"] = state["detect_cal"].predict_proba(logits)[:,1]
    return pred

def fit_robust_model():
    start = time.perf_counter()
    m,obs = read_windows()
    d,z = robust_windows("fit",96000)
    d.to_parquet(CACHE/"cross_fit_provenance.parquet",index=False)
    state = {"seed":SEED,"mask":train_masks(z,d,obs,epochs=15)}
    X = robust_features(z)
    print("Fitting additional trees",X.shape,flush=True)
    state["columns"] = list(X.columns)
    state["gb"] = boost({"n_estimators":620,"learning_rate":.045}).fit(X,d.y)
    state["detector"] = boost({"n_estimators":385},classifier=True).fit(X,d.y>0)
    del X,z
    dc,zc = robust_windows("cal",12000)
    assert not (set(d.bg)|set(d.source))&((set(dc.bg)|set(dc.source))-{-1})
    dc.to_parquet(CACHE/"cross_cal_provenance.parquet",index=False)
    previous = ancestor_models()
    r,p = constituent_heads(state,previous,robust_features(zc),zc)
    state["names"] = list(r.columns)
    matrix = r.to_numpy()
    target = dc.y.to_numpy()
    # Non-negative least squares over a simplex. A small fixed penalty stabilises
    # the weights of correlated learners. No held-out record enters the fit.
    prior = np.array([.45,.25,.05,.05,.15,.05])
    def loss(w):
        return np.mean((matrix@w-target)**2)+.0004*np.sum((w-prior)**2)
    optimum = minimize(loss,prior,method="SLSQP",bounds=[(0.,1.)]*6,
                  constraints={"type":"eq","fun":lambda w: np.sum(w)-1.},
                  options={"ftol":1.e-12,"maxiter":500})
    assert optimum.success
    state["weights"] = optimum.x
    state["detect_cal"] = LogisticRegression(alpha=2.,max_iter=450,random_state=SEED).fit(p,dc.y>0)
    save_bundle(state,ROBUST_PATH)
    info = dict(seed=SEED,training=len(d),calibration=len(dc),names=state["names"],weights=optimum.x,
         sha256=file_sha(ROBUST_PATH),bytes=ROBUST_PATH.stat().st_size,fit_seconds=time.perf_counter()-start,
         peak_MiB=peak_mib())
    save_json(OUT/"cross_model.json",info)
    print(info,flush=True)
    return info

if __name__=="__main__":
    with timed("fit_cross"):
        fit_robust_model()
