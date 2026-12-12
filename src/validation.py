"""All scores are on controlled validation mixtures. Unlabelled cases never have a vessel target."""
from common import *
from train_and_eval import LADDER, NOMINAL, measure, score_ladder

def site_bootstrap(cv, temporal, draws=10000):
    """Resample entire stations, preserving all replicas, source reuse and matched comparisons."""
    assert cv.example.equals(temporal.example)
    ids = np.array(SITES)
    rng = rng_for(313)
    w = rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=draws)
    assert cv.site.value_counts().nunique()==1
    def boot_rmse(df,key):
        avg = (df.y-df[key]).pow(2).groupby(df.site).mean().loc[ids].to_numpy()
        return np.sqrt(w@avg/len(ids))
    def boot_auc(df):
        # Count all positive-negative wins including half credit for ties.
        wins = np.zeros((len(ids),len(ids)))
        pairs = np.zeros_like(wins)
        for i,s in enumerate(ids):
            p = df.score[(df.site==s)&(df.y>0)].to_numpy()
            for j,t in enumerate(ids):
                a = np.sort(df.score[(df.site==t)&(df.y==0)].to_numpy())
                wins[i,j] = (.5*(np.searchsorted(a,p,"left")+np.searchsorted(a,p,"right"))).sum()
                pairs[i,j] = len(p)*len(a)
        assert abs(wins.sum()/pairs.sum()-measure(df.y,df.pred,df.score)["auc"])<1e-10
        return ((w@wins)*w).sum(1)/((w@pairs)*w).sum(1)
    rmse = boot_rmse(cv,"pred")
    records = {"loso_score":1-rmse,"loso_auc":boot_auc(cv),
               "time_score":1-boot_rmse(temporal,"pred"),"time_auc":boot_auc(temporal),
               "paired_vs_time":boot_rmse(temporal,"pred")-rmse}
    for key in LADDER:
        if key!="pred":
            records["gain_over_"+key] = boot_rmse(cv,key)-rmse
    save_json(OUT/"site_bootstrap.json",
         {k:dict(zip(["lo","median","hi"],np.quantile(v,[.025,.5,.975]))) for k,v in records.items()})

def summarise_error(df,mask,name,scheme):
    g = df[mask]
    err = g.pred-g.y
    cover = (g.y>=g.lo90)&(g.y<=g.hi90)
    width = g.hi90-g.lo90
    interval_score = width+20*(np.maximum(g.lo90-g.y,0)+np.maximum(g.y-g.hi90,0))
    base = measure(g.y,g.pred,g.score)
    return dict(regime=name,scheme=scheme,**base,backgrounds=g.bg.nunique(),sites=g.site.nunique(),
                coverage=cover.mean(),width=width.mean(),abs90=err.abs().quantile(.90),
                interval_score=interval_score.mean(),mean_share=g.y.mean(),mean_est=g.pred.mean())

def error_table(cv,temporal):
    rows = []
    curve = []
    rel = []
    for scheme,df in [("LOSO",cv),("time",temporal)]:
        regimes = {"All":np.ones(len(df),bool), "Zero":df.y==0,"Weak":(df.y>0)&(df.y<.05),
           "Moderate":(df.y>=.05)&(df.y<=.7),"Dominant":df.y>.70,
           "Variable":df.bg_range_db>=12,"Stable":df.bg_range_db<6,
           "HF cutoff":df.fs_mask>0,"12 kHz":df.fs_mask==12000,"8 kHz":df.fs_mask==8000,
           "Flat":df.kind=="flat","CPA":df.kind=="cpa","Double":df.kind=="double","Empirical":df.kind=="port",
           "Off window":(df.kind=="cpa")&~df.t0.between(0,14),
           "Missing minute":df.missing_min>0,"Short duty":df.site.isin(SHORT),
           "Full sites":~df.site.isin(SHORT),"All cells":df.n_valid==375,
           "Port sites":df.site.isin(PORTS),"Coastal sites":df.site.isin(COAST)}
        for name,cond in regimes.items():
            rows.append(summarise_error(df,cond,name,scheme))
        for s,g in [(0,df),*df.groupby("site")]:
            for k in NOMINAL:
                low,high = g[f"lo{k}"],g[f"hi{k}"]
                assert (low<=g.pred).all() and (g.pred<=high).all()
                curve.append(dict(scheme=scheme,site=s,n=len(g),nominal=k*.01,
                             coverage=((g.y>=low)&(g.y<=high)).mean(),width=(high-low).mean(),
                             below=(g.y<low).mean(),above=(g.y>high).mean()))
        for i,g in df.groupby(np.minimum((df.score*10).astype(int),9)):
            rel.append(dict(scheme=scheme,bin=i,n=len(g),mean_score=g.score.mean(),frequency=(g.y>0).mean()))
    pd.DataFrame(rows).to_csv(OUT/"error_by_regime.csv",index=False)
    pd.DataFrame(curve).to_csv(OUT/"coverage.csv",index=False)
    pd.DataFrame(rel).to_csv(OUT/"reliability.csv",index=False)
    results = []
    for name,reg,det in [("Original","pred","score"),("Time order shuffled","time_shuffle","time_shuffle_score"),
                              ("Band order shuffled","band_shuffle","band_shuffle_score")]:
        results.append(dict(change=name,**measure(cv.y,cv[reg],cv[det])))
    pd.DataFrame(results).to_csv(OUT/"ablations.csv",index=False)
    gains = pd.concat([pd.read_csv(OUT/f"gain_{s:02d}.csv") for s in SITES],ignore_index=True)
    gains["share"] = gains.gain/gains.groupby("site").gain.transform("sum")
    gains.groupby("feature").share.mean().sort_values(ascending=False).to_csv(OUT/"tree_importance.csv")
    save_json(OUT/"calibration_metrics.json",{scheme:dict(
        brier=np.mean((df.score.to_numpy()-(df.y.to_numpy()>0))**2),
        ece=sum(r["n"]*abs(r["mean_score"]-r["frequency"]) for r in rel if r["scheme"]==scheme)/len(df))
        for scheme,df in [("LOSO",cv),("time",temporal)]})

def choose_examples(cv):
    """Illustrative cases selected by input properties, never minimum model error."""
    candidate = {"Background":(cv.y==0)&(cv.n_valid==375)&(cv.bg_range_db<3)&cv.site.isin([2,5,13]),
       "Passage":(cv.kind=="cpa")&(cv.n_valid==375)&cv.t0.between(4.5,9.5)&cv.tau.between(.7,3.5)&
                 cv.y.between(.50,.8)&(cv.bg_range_db<5),
       "Missing":(cv.kind=="cpa")&(cv.fs_mask==8000)&(cv.missing_min>=1)&
           cv.t0.between(1,13)&cv.tau.between(.8,4)&cv.y.between(.3,.8)&(cv.bg_range_db<10)}
    rows = []
    for label,ok in candidate.items():
        g = cv[ok]
        assert len(g)>0
        if label=="Background":
            i = (g.bg_range_db-1.8).abs().idxmin()
        elif label=="Passage":
            i = ((g.y-.64).abs()+.11*(g.t0-7).abs()+.06*(g.tau-1.8).abs()).idxmin()
        else:
            i = ((g.y-.48).abs()+.03*(g.t0-10).abs()+.05*(g.tau-2).abs()).idxmin()
        rows.append({"case":label,"index":i,"eligible":len(g),**cv.loc[i].to_dict()})
    pd.DataFrame(rows).to_csv(OUT/"controlled_cases.csv",index=False)
    missed = cv.assign(absolute_error=(cv.pred-cv.y).abs()).nlargest(40,"absolute_error")
    missed.to_csv(OUT/"largest_errors.csv",index=False)

def summarise_validation():
    cv,temporal,_ = score_ladder()
    error_table(cv,temporal)
    site_bootstrap(cv,temporal)
    choose_examples(cv)

if __name__=="__main__":
    with timed("validation_summary"):
        summarise_validation()
