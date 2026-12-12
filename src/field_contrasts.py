"""Matched evidence, including a strictly future subset and sensitivity to site weighting."""
from common import *
from real_evidence import cluster_means
from train_and_eval import load_bundle
from transfer import transfer_predict

def field_contrasts():
    """Keep the originally selected events, dates and control windows frozen."""
    meta,obs = read_windows()
    pairs = pd.read_csv(OUT/"withheld_band_pairs.csv",parse_dates=["day"])
    early = pd.read_parquet(OUT/"late_natural_time.parquet").set_index("row")
    held = pd.read_parquet(OUT/"natural_oof.parquet").set_index("row")
    evidence = pd.read_parquet(OUT/"observed_evidence.parquet").set_index("row")
    all_scores = held[["floor_p10","smooth","nmf","pred","score"]].copy()
    all_scores["excess"] = evidence.burden
    future = pairs.event.isin(early.index)&pairs.control.isin(early.index)
    idx = np.union1d(pairs.event[future],pairs.control[future])
    assert meta.loc[idx,"part"].eq("late").all() and len(idx)==2*future.sum()
    assert file_sha(MODELS/"transfer_cpu.joblib")==read_json(OUT/"transfer_model.json")["sha256"]
    transfer = load_bundle(MODELS/"transfer_cpu.joblib")
    features = pd.read_parquet(CACHE/"natural_features.parquet")
    assert early.index.is_unique and len(early)==int((meta.part=="late").sum())
    later=early.index.to_numpy()
    pieces=[]
    for i in range(0,len(later),2048):
        rows=later[i:i+2048]
        pieces.append(transfer_predict(transfer,features.iloc[rows],obs[rows]))
    eligible = pd.concat(pieces,ignore_index=True)
    all_scores.loc[later,"time_primary"] = early.pred.to_numpy()
    all_scores.loc[later,"time_broader"] = eligible.pred.to_numpy()
    # Keep all later recordings for context, including those not used in any pair.
    contextual = meta.loc[later,["row","wid","site","start"]].copy()
    contextual["day"] = contextual.start.dt.floor("D")
    contextual["pulse"] = evidence.pulse.loc[later].to_numpy()
    fields=["pred","time_primary","time_broader","floor_p10","smooth","excess"]
    contextual[fields] = all_scores.loc[later,fields].to_numpy()
    context_rows=[]
    for sid,g in [(0,contextual),*contextual.groupby("site")]:
        vals,lower,upper,days = cluster_means(g,fields,["site","day"],771+sid)
        record=dict(site=sid,n=len(g),days=days,coherent=int(g.pulse.sum()))
        for i,k in enumerate(fields):
            record[k],record[k+"_lo"],record[k+"_hi"]=vals[i],lower[i],upper[i]
        context_rows.append(record)
    pd.DataFrame(context_rows).to_csv(OUT/"late_field_context.csv",index=False)
    rows = []
    deltas=[]
    for label,g in (("all",pairs),("late",pairs[future])):
        wins={}
        for j,key in enumerate(all_scores.columns):
            if label=="all" and key.startswith("time_"):
                continue
            a,b = (all_scores.loc[g[q],key].to_numpy() for q in ("event","control"))
            assert np.isfinite(a+b).all()
            win = (a>b).astype(float)+.5*(a==b)
            wins[key]=win
            metric = g.assign(win=win,delta=a-b)
            m,lo,hi,blocks = cluster_means(metric,["win","delta"],["site","day"],
                          998+j+int(label=="late")*12)
            drop = [metric.win[metric.site!=s].mean() for s in g.site.unique()]
            rows.append(dict(subset=label,method=key,pairs=len(g),days=blocks,sites=g.site.nunique(),
                   paired_win=m[0],win_lo=lo[0],win_hi=hi[0],event_minus_control=m[1],diff_lo=lo[1],diff_hi=hi[1],
                   equal_site_win=metric.groupby("site").win.mean().mean(),omit_min=min(drop),omit_max=max(drop)))
        comparators=[("floor_p10","pred"),("smooth","pred")]
        if label=="late":
            comparators.extend([("time_broader","time_primary"),("time_broader","floor_p10")])
        for j,(a,b) in enumerate(comparators):
            metric=g.assign(change=wins[a]-wins[b])
            m,lo,hi,blocks=cluster_means(metric,["change"],["site","day"],4431+j+int(label=="late")*10)
            deltas.append(dict(subset=label,a=a,b=b,pairs=len(metric),site_days=blocks,
                               difference=m[0],lo=lo[0],hi=hi[0]))
    results = pd.DataFrame(rows)
    comp = pd.read_csv(OUT/"matched_contrasts.csv").set_index("measure")
    for key in ("pred","floor_p10","score","smooth","nmf"):
        match = results[(results.subset=="all")&(results.method==key)].iloc[0]
        np.testing.assert_allclose(match.paired_win,comp.loc[key,"win"],atol=1e-12)
    results.to_csv(OUT/"field_ranks.csv",index=False)
    pd.DataFrame(deltas).to_csv(OUT/"field_rank_differences.csv",index=False)
    print(results.round(5).to_string(index=False))
    return results

if __name__=="__main__":
    with timed("field_contrasts"):
        field_contrasts()
