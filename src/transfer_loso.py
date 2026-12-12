"""Supplementary SA-only station check for the frozen broader-reference procedure.

This study reports the out-of-site cost of the secondary modelling choice. It never updates
either all-station checkpoint, a release decision or any inference output. Reproduction uses
the ordinary training, transfer and analysis outputs. Each trained fold is stored separately.
"""
from common import *
import argparse
import gc
from features import acoustic_features
from train_and_eval import boost, save_bundle, load_bundle, measure, LogisticRegression
from mask_net import train_masks
from transfer import alternative_data, transfer_heads, transfer_predict
from reference_stress import reference_views
from real_evidence import cluster_means

FOLDER = OUT/"transfer_loso"
STORE = CACHE/"transfer_loso"
WEIGHTS = MODELS/"transfer_loso"
ROLES = ("bg","source_row","transfer_source")

def selections(held, meta, table, part):
    """Use the union of all potential sources, even if one was completely replaced."""
    assert held in SITES and part in ("fit","cal")
    ban = set(meta.loc[meta.site==held,"recorder"])
    all_records = pd.read_csv(RAW/"recorders.csv")
    ban.update(all_records.loc[all_records.site.str.split().str[0].astype(int)==held,"recorder"])
    assert ban==set(read_json(OUT/f"fold_{held:02d}.json")["banned_recorders"])
    valid = (~meta.site.eq(held)&~meta.recorder.isin(ban)).to_numpy()
    chosen = np.ones(len(table),bool)
    for role in ROLES:
        ids = table[role].to_numpy(int)
        assert ids.min()>=-1 and ids.max()<len(meta)
        assert meta.part.iloc[ids[ids>=0]].eq(part).all()
        chosen[ids>=0] &= valid[ids[ids>=0]]
    idx = np.flatnonzero(chosen)
    used = np.unique(table.loc[chosen,list(ROLES)].to_numpy().ravel())
    used = used[used>=0].astype(int)
    assert not (set(meta.recorder.iloc[used])&ban)
    assert held not in set(meta.site.iloc[used])
    rec = dict(n=len(idx),sources=len(used),banned=sorted(ban),sites=sorted(meta.site.iloc[used].unique()),
               selection=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
               source_digest=hashlib.sha256(used.astype("<i8").tobytes()).hexdigest())
    return idx,rec,used

def freeze_design():
    """The reference method, scoring cases and limits remain fixed throughout the study."""
    for p in (FOLDER,STORE,WEIGHTS):
        p.mkdir(parents=True,exist_ok=True)
    code = read_json(OUT/"transfer_sources_locked.json")
    for name in ("reference_stress.py","real_evidence.py","transfer_loso.py"):
        code[name]=file_sha(ROOT/"src"/name)
    for name,dig in code.items():
        assert dig==file_sha(ROOT/"src"/name)
    inputs = [CACHE/f"{part}_design.parquet" for part in ("fit","cal","late")]
    inputs += [CACHE/"transfer_sources.parquet",CACHE/"windows.parquet",OUT/"withheld_band_pairs.csv",
               OUT/"loso_oof.parquet",OUT/"reference_pairs.parquet",OUT/"natural_oof.parquet"]
    spec=dict(question="How well does the secondary training rule work at a previously unseen station?",
        seed=SEED,threads=THREADS,epochs=12,code=code,
        inputs={p.relative_to(ROOT).as_posix():file_sha(p) for p in inputs},
        folds=list(SITES),exclusion="Held site and every shared recorder on background, original and replacement donors",
        endpoints=["12,000 original late mixtures, matched to primary LOSO",
          "698 late port positives under the original, half-bed and untreated reference conditions",
          "624 pairs of unmodified events and controls selected using withheld frequencies",
          "Site summaries on the original 87,799 unaltered observations"],
        role="Exploratory after observing the time test. No retuning, inference or model selection.")
    path=FOLDER/"design.json"
    if not path.is_file():
        save_json(path,spec)
    assert read_json(path)==spec
    return file_sha(path)

def prepare_split(part):
    """Regenerate the exact original broad arms and cache only SA-derived numerical arrays."""
    design,z = alternative_data(part,"broad")
    assert len(z)==(80000 if part=="fit" else 10000)
    if part=="fit":
        earlier=pd.read_parquet(CACHE/"transfer_sources.parquet")
        pd.testing.assert_frame_equal(earlier,design[earlier.columns])
    features = acoustic_features(z)
    assert features.shape==(len(z),425)
    design.to_parquet(STORE/f"{part}_design.parquet",index=False)
    np.save(STORE/f"{part}.npy",z)
    features.to_parquet(STORE/f"{part}_features.parquet",index=False)

def prepare():
    dig = freeze_design()
    for part in ("fit","cal"):
        with timed("secondary_splits_"+part):
            prepare_split(part)
            gc.collect()
    manifest = {"design":dig,"cache":{f.name:file_sha(f) for f in STORE.iterdir() if f.suffix in {".parquet",".npy"}}}
    assert len(manifest["cache"])==6
    save_json(FOLDER/"manifest.json",manifest)
    audit_arms()

def data_handles():
    dig = freeze_design()
    cache=read_json(FOLDER/"manifest.json")
    assert cache["design"]==dig
    for name,value in cache["cache"].items():
        assert file_sha(STORE/name)==value
    return {part:(pd.read_parquet(STORE/f"{part}_design.parquet"),
                  pd.read_parquet(STORE/f"{part}_features.parquet"),
                  np.load(STORE/f"{part}.npy",mmap_mode="r")) for part in ("fit","cal")}

def blend_alpha(heads,cal):
    # Heads are a zero-indexed frame. The calibration subset retains its original row IDs.
    # Both follow the same selection array. Use their order and never join on labels.
    net,gb,target = (s.to_numpy() for s in (heads.net,heads.gb,cal.y))
    assert net.shape==gb.shape==target.shape and np.isfinite(net+gb+target).all()
    delta = net-gb
    return float(np.clip((delta@(target-gb))/(delta@delta+EPS),.25,.9))

def audit_arms():
    tables = data_handles()
    meta,_ = read_windows()
    design,x,z = tables["cal"]
    path=MODELS/"transfer_cpu.joblib"
    assert read_json(OUT/"transfer_model.json")["sha256"]==file_sha(path)
    original=load_bundle(path)
    alpha = blend_alpha(transfer_heads(original,x,z),design)
    # Exact reproduction of the calibration blend serves as an all-site control.
    assert abs(alpha-original["alpha"])<1e-10
    plan={}
    for site in SITES:
        a,ta,u=selections(site,meta,tables["fit"][0],"fit")
        b,tb,v=selections(site,meta,tables["cal"][0],"cal")
        assert len(a)>30000 and len(b)>3000 and len(np.intersect1d(u,v))==0
        plan[str(site)]={"fit":ta,"cal":tb}
        print("Site",site,"fit",len(a),"cal",len(b),flush=True)
    assert plan["2"]==plan["6"]
    save_json(FOLDER/"selections.json",plan)

def candidate_path(site):
    return WEIGHTS/f"model_{site:02d}.joblib"

def construct(held,meta,obs,inputs,plan):
    start=time.perf_counter()
    train,X,z=inputs["fit"]
    cal,xc,zc=inputs["cal"]
    tr,a,u=selections(held,meta,train,"fit")
    ca,b,v=selections(held,meta,cal,"cal")
    assert not np.intersect1d(u,v).size
    assert plan[str(held)]==json.loads(json.dumps(dict(fit=a,cal=b),default=int))
    prior=next((i for i in SITES if i<held and plan[str(i)]==plan[str(held)]
                and (FOLDER/f"fold_{i:02d}.json").exists() and candidate_path(i).exists()),None)
    if prior is None:
        d=train.iloc[tr]
        state={"seed":SEED,"mask":train_masks(z[tr],d,obs,epochs=12)}
        state["columns"]=list(X.columns)
        state["gb"]=boost().fit(X.iloc[tr],d.y)
        state["detector"]=boost({"n_estimators":350},classifier=True).fit(X.iloc[tr],d.y>0)
        heads=transfer_heads(state,xc.iloc[ca],zc[ca])
        state["alpha"]=blend_alpha(heads,cal.iloc[ca])
        state["platt"]=LogisticRegression(alpha=2.,random_state=SEED,max_iter=500).fit(
                        heads[["logit","mask_logit"]],cal.y.to_numpy()[ca]>0)
    else:
        old = read_json(FOLDER/f"fold_{prior:02d}.json")
        assert old["design"]==file_sha(FOLDER/"design.json")
        assert old["sha256"]==file_sha(candidate_path(prior))
        state=load_bundle(candidate_path(prior))
    state["held_site"]=held
    path=candidate_path(held)
    save_bundle(state,path)
    record=dict(site=held,design=file_sha(FOLDER/"design.json"),fit=a,cal=b,reused=prior,
                sha256=file_sha(path),alpha=state["alpha"],seconds=time.perf_counter()-start,
                peak_MiB=peak_mib(),bytes=path.stat().st_size)
    save_json(FOLDER/f"fold_{held:02d}.json",record)
    print("Trained",held,"reuse",prior,"blend",round(state["alpha"],6),flush=True)

def evaluate(held,meta,obs):
    path=candidate_path(held)
    log=read_json(FOLDER/f"fold_{held:02d}.json")
    assert log["design"]==file_sha(FOLDER/"design.json") and file_sha(path)==log["sha256"]
    state=load_bundle(path)
    assert state["held_site"]==held
    design=pd.read_parquet(CACHE/"late_design.parquet")
    z=np.load(CACHE/"late_mix.npy",mmap_mode="r")
    f=pd.read_parquet(CACHE/"late_features.parquet")
    rows=design.index[design.site.eq(held)].to_numpy()
    g=design.iloc[rows]
    assert g.part.eq("late").all() and g.source_site.isin([0,held]).all()
    p=transfer_predict(state,f.iloc[rows],z[rows])
    primary=pd.read_parquet(OUT/f"controlled_{held:02d}.parquet")
    np.testing.assert_array_equal(g.example,primary.example)
    trial=primary[["example","wid","site","kind","bg","y","pred","score"]].copy()
    trial["broader"]=p.pred.to_numpy()
    trial["broader_score"]=p.score.to_numpy()
    assert len(trial)==1200 and trial.example.is_unique
    trial.to_parquet(FOLDER/f"controlled_{held:02d}.parquet",index=False)
    del f
    if held in PORTS:
        positive=g[g.kind.eq("port")]
        values=[]
        for label,view in reference_views(positive,obs,z).items():
            pred=transfer_predict(state,acoustic_features(view),view)
            part=positive[["site","example","source_wid","wid","y"]].copy()
            part["view"]=label
            part["broader"]=pred.pred.to_numpy()
            if label=="original":
                np.testing.assert_allclose(part.broader,trial.loc[trial.kind.eq("port"),"broader"],
                                           rtol=1e-5,atol=5e-6)
            values.append(part)
        pd.concat(values,ignore_index=True).to_parquet(FOLDER/f"stress_{held:02d}.parquet",index=False)
    ids = meta.index[meta.site.eq(held)].to_numpy()
    features=pd.read_parquet(CACHE/"natural_features.parquet")
    parts=[]
    for j in range(0,len(ids),2048):
        batch=ids[j:j+2048]
        data=transfer_predict(state,features.iloc[batch],obs[batch])
        parts.append(pd.DataFrame({"row":batch,"broader":data.pred,"broader_score":data.score}))
    pd.concat(parts,ignore_index=True).to_parquet(FOLDER/f"unaltered_{held:02d}.parquet",index=False)

def paired_intervals(tab):
    """Whole-station resampling on identical late examples, independent of pass-level repetition."""
    y=tab.y.to_numpy()
    a=(y-tab.pred.to_numpy())**2
    b=(y-tab.broader.to_numpy())**2
    mse=pd.DataFrame({"a":a,"b":b,"site":tab.site.to_numpy()}).groupby("site").mean()
    rng=rng_for(17892)
    draws=rng.integers(0,len(mse),size=(10000,len(mse)))
    rmse=np.sqrt(mse.to_numpy()[draws].mean(1))
    score=1-rmse[:,1]
    gap=rmse[:,1]-rmse[:,0]
    return dict(stations=len(mse),n=len(y),draws=len(draws),
        score_low=np.quantile(score,.025),score_high=np.quantile(score,.975),
        error_difference=np.sqrt(b.mean())-np.sqrt(a.mean()),
        error_low=np.quantile(gap,.025),error_high=np.quantile(gap,.975))

def summarize():
    freeze_design()
    def collect(name,sites=SITES):
        return pd.concat([pd.read_parquet(FOLDER/f"{name}_{s:02d}.parquet") for s in sites],ignore_index=True)
    primary=pd.read_parquet(OUT/"loso_oof.parquet")
    t=collect("controlled")
    pd.testing.assert_frame_equal(t[["example","y","pred","score"]],primary[["example","y","pred","score"]])
    assert t.site.value_counts().eq(1200).all() and t.site.nunique()==10
    save_json(FOLDER/"interval.json",paired_intervals(t))
    metrics=[]
    for s,g in [(0,t),*t.groupby("site")]:
        for method,col,sc in (("Primary","pred","score"),("Broader","broader","broader_score")):
            metrics.append(dict(site=s,method=method,**measure(g.y,g[col],g[sc])))
    comp=pd.DataFrame(metrics)
    comp.to_csv(FOLDER/"benchmark.csv",index=False)
    t.to_parquet(FOLDER/"predictions.parquet",index=False)
    stress=collect("stress",PORTS)
    orig=pd.read_parquet(OUT/"reference_pairs.parquet").query("scheme=='LOSO'")
    s=orig.merge(stress,on=["view","site","example","source_wid","wid","y"],validate="1:1")
    assert len(s)==len(stress)==len(orig)==3*698 and s.source_wid.nunique()==162
    lines=[]
    for label,part in s.groupby("view"):
        for sid,g in [(0,part),*part.groupby("site")]:
            rows=dict(view=label,site=sid,n=len(g),donors=g.source_wid.nunique())
            for name in ["pred","broader","floor_p10","smooth","nmf"]:
                rows[name]=np.sqrt(np.mean((g[name]-g.y)**2))
            lines.append(rows)
    pd.DataFrame(lines).to_csv(FOLDER/"references.csv",index=False)
    natural=pd.read_parquet(OUT/"natural_oof.parquet").set_index("row")
    other=collect("unaltered").set_index("row")
    assert other.index.equals(natural.index)
    real=natural.join(other,validate="1:1")
    assert np.isfinite(real[["pred","broader","broader_score"]].to_numpy()).all()
    real["day"]=real.start.dt.floor("D")
    real.groupby("site").agg(n=("wid","size"),days=("day","nunique"),primary=("pred","mean"),
             broader=("broader","mean"),p10=("floor_p10","mean")).to_csv(FOLDER/"station_response.csv")
    pairs=pd.read_csv(OUT/"withheld_band_pairs.csv")
    assert len(pairs)==624
    for key in ("pred","broader","floor_p10","smooth"):
        diff=real.loc[pairs.event,key].to_numpy(float)-real.loc[pairs.control,key].to_numpy(float)
        pairs[key]=.5+.5*np.sign(diff)
    pairs["change"]=pairs.broader-pairs.pred
    pairs["gap_p10"]=pairs.broader-pairs.floor_p10
    rows=[]
    for site,g in [(0,pairs),*pairs.groupby("site")]:
        cols=["pred","broader","floor_p10","smooth","change","gap_p10"]
        mid,lo,hi,d=cluster_means(g,cols,["site","day"],8100+site,draws=5000)
        r=dict(site=site,pairs=len(g),days=d)
        for i,c in enumerate(cols):
            r[c],r[c+"_lo"],r[c+"_hi"]=mid[i],lo[i],hi[i]
        rows.append(r)
    result=pd.DataFrame(rows)
    result.to_csv(FOLDER/"matched.csv",index=False)
    previous=pd.read_csv(OUT/"field_ranks.csv").query("subset=='all'").set_index("method")
    for k in ["pred","floor_p10","smooth"]:
        np.testing.assert_allclose(result.loc[0,k],previous.loc[k,"paired_win"],atol=1.e-12)
    print(comp.head(2).round(6).to_string(index=False))
    print(pd.DataFrame(lines).query("site==0").round(5).to_string(index=False))
    print(result.iloc[:1].round(5).to_string(index=False))

def go(only=None,refit=True):
    d=data_handles()
    meta,obs=read_windows()
    plan=read_json(FOLDER/"selections.json")
    for site in (only or SITES):
        if refit:
            with timed(f"broader_fit_{site:02d}"):
                construct(site,meta,obs,d,plan)
                gc.collect()
        with timed(f"broader_eval_{site:02d}"):
            evaluate(site,meta,obs)
            gc.collect()
    if only is None:
        summarize()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","fit","predict","summary","all"))
    parser.add_argument("--sites",type=int,nargs="+",choices=SITES)
    args=parser.parse_args()
    if args.stage in ("all","prepare"):
        prepare()
    if args.stage in ("all","fit","predict"):
        go(args.sites,refit=args.stage!="predict")
    if args.stage=="summary":
        summarize()
