"""Secondary time-only transfer experiment. All inputs come from the SA archive.

This is explicitly exploratory. It does not alter the frozen ten-site comparison.
"""
from common import *
from scipy.ndimage import gaussian_filter1d
from mixture_sim import add_reference, PART_KEY, tint
from features import acoustic_features
from mask_net import train_masks,mask_predict
from train_and_eval import boost, LogisticRegression, save_bundle, load_bundle, model_path, predict_bundle, measure

def alternative_data(part,style):
    """Keep the same backgrounds, masks and shares. Use disjoint donor periods."""
    assert part in ("fit","cal","late")
    assert style in ("broad","field","channel")
    if part!="late":
        assert style=="broad"
    meta,obs = read_windows()
    design = pd.read_parquet(CACHE/f"{part}_design.parquet")
    bank = pd.read_parquet(CACHE/"donors.parquet")
    bank = bank[bank.part==part]
    assert not design.bg.isin(bank.row).any()
    ref = np.load(CACHE/f"{part}_mix.npy",mmap_mode="r")
    rng = rng_for(233,PART_KEY[part],{"broad":0,"field":1,"channel":2}[style])
    base = np.empty_like(ref)
    donor_rows = np.full(len(design),-1,dtype=int)
    # A mixture of intact, re-channelled and ambient-rich sources in training.
    regimes = rng.choice(["original","complete","mobile","ambient"],len(design),
                         p=[.40,.20,.25,.15]).astype("U12")
    if style=="field":
        regimes[:] = "complete"
    if style=="channel":
        regimes[:] = "new_channel"
    regimes[design.y.to_numpy()==0] = "none"
    for s in SITES:
        ix = np.flatnonzero((design.site.to_numpy()==s)&(~np.isin(regimes,["original","none"])))
        sites = [k for k in PORTS if style=="broad" or k!=s]
        chosen = rng.choice(sites,len(ix))
        for donor_site in sites:
            pick = ix[chosen==donor_site]
            donor_rows[pick] = rng.choice(bank.row[bank.site==donor_site].to_numpy(),len(pick))
    for i in range(0,len(base),512):
        sl = slice(i,min(i+512,len(base)))
        z = ref[sl].astype(float)
        changed = donor_rows[sl]>=0
        base[sl] = z
        if not changed.any():
            continue
        z = z[changed]
        ok = np.isfinite(z)
        g = design.iloc[sl].loc[changed]
        bg = np.where(ok,obs[g.bg.to_numpy()],np.nan)
        ref_db = obs[donor_rows[sl][changed]].astype(float)
        n = len(g)
        reg = regimes[sl][changed]
        v = energy(ref_db)
        mobile = reg=="mobile"
        if mobile.any():
            reverse = rng.random(n)<.5
            t = np.arange(15)[None,:]
            envelope = 1./(1+((t-rng.uniform(-3,17,(n,1)))/rng.uniform(.8,8,(n,1)))**2)
            envelope += rng.uniform(.05,.55,(n,1))
            channel = energy(tint(rng,n))
            mod = np.where(reverse[:,None,None],v[:,::-1,:],v)*envelope[:,:,None]*channel[:,None,:]
            v[mobile] = mod[mobile]
        ambient = reg=="ambient"
        if ambient.any():
            # A slow, nonstationary ambient bed, independently mixed with the original reference.
            a = np.maximum(np.where(ok,energy(z)-energy(bg),0.),0.)
            bed = gaussian_filter1d(v,3.8,axis=1,mode="nearest")
            bed = np.where(ok,bed,0.)
            share = rng.uniform(.20,.85,(n,1,1))
            mixed = share*bed/bed.sum((1,2),keepdims=True)+(1.-share)*a/a.sum((1,2),keepdims=True)
            v[ambient] = mixed[ambient]
        shifted = reg=="new_channel"
        if shifted.any():
            # An unseen stress family: nonlinear frequency response and reversed, unwarped motion.
            f = np.log2(FREQ[None,:]/251.)
            tilt = rng.uniform(-1.75,1.75,(n,1))*f
            ripple = rng.uniform(1.5,5.,(n,1))*np.sin(f*rng.uniform(.5,4.,(n,1))+rng.uniform(-3.,3.,(n,1)))
            v[shifted] = v[shifted,::-1,:]*energy(tilt+ripple)[shifted,None,:]
        mix,y,_,_ = add_reference(bg,v,g.y.to_numpy())
        np.testing.assert_allclose(y,g.y,atol=1.e-12)
        np.testing.assert_array_equal(np.isfinite(mix),ok)
        base[sl][changed] = mix
    h = (donor_rows>=0)
    assert (meta.part.to_numpy()[donor_rows[h]]==part).all()
    if part=="late":
        assert (meta.site.to_numpy()[donor_rows[h]]!=design.site.to_numpy()[h]).all()
    actual = np.where(h,donor_rows,design.source_row.to_numpy())
    design["transfer_arm"] = regimes
    design["transfer_source"] = actual
    assert (meta.part.to_numpy()[actual[actual>=0]]==part).all()
    assert np.array_equal(np.isfinite(base),np.isfinite(ref))
    return design,base

def transfer_heads(state,X,z):
    reg = state["gb"].predict(X,num_threads=THREADS).clip(0,1)
    gb_logit = state["detector"].predict(X,raw_score=True,num_threads=THREADS)
    p,d = mask_predict(state["mask"],z)
    q,e = mask_predict(state["mask"],z[:,::-1,:])
    return pd.DataFrame(dict(gb=reg,net=(p+q)*.5,logit=gb_logit,mask_logit=(d+e)*.5))

def transfer_predict(state,X,z):
    assert state["columns"]==list(X.columns)
    h = transfer_heads(state,X,z)
    a = state["alpha"]
    h["pred"] = a*h.net+(1-a)*h.gb
    h["score"] = state["platt"].predict_proba(h[["logit","mask_logit"]])[:,1]
    return h

def fit_transfer():
    t = time.perf_counter()
    df,z = alternative_data("fit","broad")
    print("Changing only training references",df.transfer_arm.value_counts().to_dict(),flush=True)
    df[["example","transfer_arm","transfer_source"]].to_parquet(CACHE/"transfer_sources.parquet",index=False)
    _,obs = read_windows()
    # Hand-specified training schedule, fixed before scoring any alternate evaluation.
    state = {"seed":SEED,"mask":train_masks(z,df,obs,epochs=12)}
    X = acoustic_features(z)
    state["columns"] = list(X.columns)
    state["gb"] = boost().fit(X,df.y)
    state["detector"] = boost({"n_estimators":350},classifier=True).fit(X,df.y>0)
    del X,z
    cal,zz = alternative_data("cal","broad")
    new = acoustic_features(zz)
    heads = transfer_heads(state,new,zz)
    d = (heads.net-heads.gb).to_numpy()
    state["alpha"] = float(np.clip((d@(cal.y-heads.gb).to_numpy())/(d@d+EPS),.25,.9))
    state["platt"] = LogisticRegression(alpha=2.,random_state=SEED,max_iter=500).fit(
                       heads[["logit","mask_logit"]],cal.y>0)
    path = MODELS/"transfer_cpu.joblib"
    save_bundle(state,path)
    info = dict(alpha=state["alpha"],fit_seconds=time.perf_counter()-t,bytes=path.stat().st_size,
                sha256=file_sha(path),training=len(df),calibration=len(cal),peak_MiB=peak_mib())
    save_json(OUT/"transfer_model.json",info)
    print(info,flush=True)

def transfer_evaluation():
    """Paired all-site time test only. No changes to LOSO or to the first prediction file."""
    path = MODELS/"transfer_cpu.joblib"
    assert read_json(OUT/"transfer_model.json")["sha256"]==file_sha(path)
    original, alt = load_bundle(model_path(0)),load_bundle(path)
    summaries, site_scores, predictions = [],[],[]
    for name in ("original","field","channel"):
        if name=="original":
            g = pd.read_parquet(CACHE/"late_design.parquet")
            X = pd.read_parquet(CACHE/"late_features.parquet")
            z = np.load(CACHE/"late_mix.npy",mmap_mode="r")
            old = pd.read_parquet(OUT/"controlled_00.parquet")
            assert old.example.equals(g.example)
        else:
            g,z = alternative_data("late",name)
            X = acoustic_features(z)
            old = predict_bundle(original,X,z,intervals=False)
        proposed = transfer_predict(alt,X,z)
        keep = g[["example","site","y","bg"]].assign(view=name)
        if name!="original":
            keep["transfer_source"] = g.transfer_source
        for key,alg in [("Primary",old),("Broader",proposed)]:
            keep[key] = alg.pred
            keep[key+"_score"] = alg.score
            metrics = measure(g.y,alg.pred,alg.score)
            summaries.append(dict(view=name,method=key,**metrics))
            for site in SITES:
                ix = g.site.eq(site)
                site_scores.append(dict(view=name,method=key,site=site,**measure(g.y[ix],alg.pred[ix],alg.score[ix])))
        predictions.append(keep)
        del z,X,old,proposed
    result = pd.DataFrame(summaries)
    result.to_csv(OUT/"transfer_benchmark.csv",index=False)
    pd.DataFrame(site_scores).to_csv(OUT/"transfer_by_site.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/"transfer_comparisons.parquet",index=False)
    rmse = result.pivot(index="view",columns="method",values="rmse")
    # Complementary model only if it reduces mean squared error across the three
    # predefined views, improves both measured-reference tests and keeps the
    # primary time-test RMSE penalty below five percentage points.
    qualifies = (rmse.Broader.pow(2).mean()<rmse.Primary.pow(2).mean() and
                 (rmse.Broader[["field","channel"]]<rmse.Primary[["field","channel"]]).all() and
                 rmse.Broader["original"] < rmse.Primary["original"]+.05)
    save_json(OUT/"transfer_decision.json",dict(qualifies=bool(qualifies),mean_mse=rmse.pow(2).mean().to_dict()))
    print(result.round(6).to_string(index=False),flush=True)
    return result

if __name__=="__main__":
    with timed("fit_transfer"):
        fit_transfer()
    with timed("transfer_evaluation"):
        transfer_evaluation()
