"""Additional SA-only dose-response experiment. Neither estimator is trained or selected here."""
from common import *
from mixture_sim import add_reference
from features import acoustic_features
from train_and_eval import load_bundle, model_path, predict_bundle, measure
from transfer import transfer_predict

DOSES = (0.,.025,.10,.25,.50,.75,.95)
DOSE_METHODS = ("Primary","Broader","p10","Smooth","NMF")

def reserved_dose_pairs():
    """Use complete, previously unassigned windows in the station-specific late period."""
    meta,_ = read_windows()
    evidence = pd.read_parquet(OUT/"observed_evidence.parquet")
    assert evidence.row.equals(meta.row)
    late = pd.read_parquet(CACHE/"late_design.parquet")
    bank = pd.read_parquet(CACHE/"donors.parquet")
    free = ((meta.part=="late") & (meta.n_min==15) &
            ~meta.row.isin(late.bg) & ~meta.row.isin(bank.row))
    choose = free & evidence.pulse & evidence.paired & (evidence.low_at_peak>=3)
    available = sorted(meta.site[free].unique())
    # Every supported donor appears once with an unused recording at each of the
    # other sites. A base cannot be its own donor or another dose series' base.
    rows = []
    for sid in available:
        base = meta[free & ~choose & (meta.site==sid)]
        donors = meta[choose & (meta.site!=sid)]
        pick = rng_for(712,sid).choice(base.index,len(donors),replace=False)
        for i,b in zip(donors.index,pick):
            rows.append(dict(source=i,bg=b,source_wid=meta.wid[i],wid=meta.wid[b],
                        src_site=meta.site[i],site=sid,src_date=meta.start[i].date(),date=meta.start[b].date()))
    p = pd.DataFrame(rows)
    ids = set(p.source)|set(p.bg)
    assert p.bg.is_unique and not set(p.bg)&set(p.source)
    assert p.source.nunique()==int(choose.sum()) and p.site.ne(p.src_site).all()
    assert not ids&(set(late.bg)|set(late.source_row)|set(bank.row))
    assert meta.loc[list(ids),"part"].eq("late").all()
    assert p.groupby("source").size().eq(len(available)-1).all()
    return p

def paired_dose_ci(pairs,sq0,sq1,draws=4000):
    """Resample all doses together, clustering shared dates in both recording roles.

    Dates are sampled within station. A donor and base share the same date weights
    when they use the same station and day in different pairs. The weights multiply
    across ends of each pair. This is a sensitivity interval for these fixed sites.
    """
    g1 = list(zip(pairs.src_site,pairs.src_date))
    g2 = list(zip(pairs.site,pairs.date))
    dates = sorted(set(g1)|set(g2))
    which = {d:i for i,d in enumerate(dates)}
    f = np.array([which[d] for d in g1])
    b = np.array([which[d] for d in g2])
    rng = rng_for(714)
    # Resample days while retaining all paired dose levels and predictions.
    out = []
    for start in range(0,draws,100):
        k = min(100,draws-start)
        wt = np.zeros((k,len(dates)))
        for sid in sorted(set(pairs.site)|set(pairs.src_site)):
            idx = [j for j,d in enumerate(dates) if d[0]==sid]
            wt[:,idx] = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=k)
        w = wt[:,f]*wt[:,b]
        ok = w.sum(1)>0
        w = w[ok]/w[ok].sum(1,keepdims=True)
        out.extend(np.sqrt(w@sq0)-np.sqrt(w@sq1))
    lo,hi = np.quantile(out,[.025,.975])
    return dict(fixed_sites=sorted(set(pairs.site)),days=len(dates),draws=len(out),
                rmse_gain=np.sqrt(np.mean(sq0))-np.sqrt(np.mean(sq1)),lo=lo,hi=hi)

def dose_response():
    """Measure progression from the exact same base through increasingly strong additions."""
    pairs = reserved_dose_pairs()
    _,obs = read_windows()
    for path,info in [(model_path(0),"fold_00.json"),(MODELS/"transfer_cpu.joblib","transfer_model.json")]:
        assert read_json(OUT/info)["sha256"]==file_sha(path)
    primary = load_bundle(model_path(0))
    other = load_bundle(MODELS/"transfer_cpu.joblib")
    assert primary["held_site"]==0 and primary["seed"]==other["seed"]==SEED
    pairs["pair"] = np.arange(len(pairs))
    grid = pairs.loc[pairs.index.repeat(len(DOSES))].reset_index(drop=True)
    grid["dose"] = np.tile(DOSES,len(pairs))
    # The whole donor includes ambient sound. There is no time warp, tilt or excision.
    x,truth,_,_ = add_reference(obs[grid.bg.to_numpy()],energy(obs[grid.source.to_numpy()]),
                               grid.dose.to_numpy())
    assert np.isfinite(x).all()
    np.testing.assert_allclose(truth,grid.dose,atol=1e-12)
    block = acoustic_features(x)
    a = predict_bundle(primary,block,x,intervals=False)
    b = transfer_predict(other,block,x)
    grid["Primary"],grid["Broader"] = a.pred,b.pred
    grid["Primary_score"],grid["Broader_score"] = a.score,b.score
    grid["p10"],grid["Smooth"],grid["NMF"] = a.floor_p10,a.smooth,a.nmf
    assert grid.groupby("pair").dose.nunique().eq(len(DOSES)).all()
    rows,summary = [],[]
    by_pair = {}
    for name in DOSE_METHODS:
        m = grid[name].to_numpy().reshape(len(pairs),len(DOSES))
        assert np.isfinite(m).all()
        sq = (m-np.asarray(DOSES))**2
        by_pair[name] = sq.mean(1)
        evidence = grid[name+"_score"] if name+"_score" in grid else grid[name]
        summary.append(dict(model=name,**measure(grid.dose,grid[name],evidence),
                    strictly_increasing=(np.diff(m,axis=1)>0).all(1).mean(),
                    adjacent_wins=(np.diff(m,axis=1)>0).mean(),mean_response=(m[:,-1]-m[:,0]).mean()))
        for i,dose in enumerate(DOSES):
            rows.append(dict(model=name,dose=dose,pairs=len(m),donors=pairs.source.nunique(),
                             mean=m[:,i].mean(),median=np.median(m[:,i]),rmse=np.sqrt(sq[:,i].mean()),
                             below_base=(m[:,i]<m[:,0]).mean(),above_base=(m[:,i]>m[:,0]).mean()))
    interval = paired_dose_ci(pairs,by_pair["Primary"],by_pair["Broader"])
    interval.update(pairs=len(pairs),donors=pairs.source.nunique(),observations=len(grid),doses=DOSES)
    save_json(OUT/"dose_change.json",interval)
    result = pd.DataFrame(summary)
    result.to_csv(OUT/"dose_summary.csv",index=False)
    grid.to_parquet(OUT/"dose_pairs.parquet",index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT/"dose_curves.csv",index=False)
    print(interval)
    print(result.round(5).to_string(index=False))
    print(res.pivot(index="dose",columns="model",values="mean").round(4))
    return result,res

if __name__=="__main__":
    with timed("dose_response"):
        dose_response()
