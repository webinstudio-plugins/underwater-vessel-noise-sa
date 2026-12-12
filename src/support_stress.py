"""Paired SA support changes. Recompute the physical target after each deletion."""
from common import *
from features import acoustic_features
from train_and_eval import load_bundle, model_path, predict_bundle

def masked_known_share(x,base):
    valid = np.isfinite(x)
    assert np.isfinite(base[valid]).all()
    b = np.where(valid,energy(base),0.)
    z = np.where(valid,energy(x),0.)
    v = np.maximum(0.,z-b)
    assert np.all(z.sum((1,2))>0.)
    return v.sum((1,2))/z.sum((1,2))

def compare_support(sites=SITES):
    meta,obs = read_windows()
    mixed = np.load(CACHE/"late_mix.npy",mmap_mode="r")
    layout = pd.read_parquet(CACHE/"late_design.parquet")
    tables = []
    histories = []
    for s in sites:
        hold = pd.read_parquet(OUT/f"controlled_{s:02d}.parquet")
        ix = layout.index[layout.site==s].to_numpy()
        assert hold.example.equals(layout.example.iloc[ix].reset_index(drop=True))
        path = model_path(s)
        assert file_sha(path)==read_json(OUT/f"fold_{s:02d}.json")["sha256"]
        model = load_bundle(path)
        assert model["held_site"]==s
        x = mixed[ix]
        b = obs[hold.bg.to_numpy()]
        np.testing.assert_allclose(masked_known_share(x,b),hold.y,atol=5.e-6)
        for k,ok in [("top_bands",hold.fs_mask.eq(0).to_numpy()),
                     ("first_minute",np.isfinite(x[:,0]).any(1))]:
            view = x[ok].copy()
            if k=="top_bands":
                view[:,:,23:] = np.nan
            else:
                view[:,0,:] = np.nan
            g = hold[ok].reset_index(drop=True)
            scored = predict_bundle(model,acoustic_features(view),view,intervals=False)
            p = g[["example","site","bg","wid","kind","y","pred","score","floor_p10","nmf"]].copy()
            p["check"] = k
            p["rec_no"] = meta.rec_no.to_numpy()[p.bg]
            p["rate"] = meta.sample_rate_hz.to_numpy()[p.bg]
            p["target_after"] = masked_known_share(view,b[ok])
            p["after"] = scored.pred
            p["target_delta"] = p.target_after-p.y
            p["prediction_delta"] = p.after-p.pred
            p["disagreement"] = p.prediction_delta-p.target_delta
            p["floor_after"] = scored.floor_p10
            p["nmf_after"] = scored.nmf
            assert p.loc[p.y==0,"target_after"].eq(0).all()
            tables.append(p)
        if s in (4,5):
            raw = pd.read_parquet(OUT/f"unmodified_{s:02d}.parquet").merge(
                meta[["row","site","rec_no","start","sample_rate_hz"]],on="row",validate="1:1")
            k = raw[raw.sample_rate_hz==12000].copy()
            k["month"] = k.start.dt.strftime("%Y-%m")
            k["abs_change"] = (k.no_top_pred-k.pred).abs()
            k["change"] = k.no_top_pred-k.pred
            histories.append(k.groupby(["site","rec_no","month"]).agg(n=("row","size"),
                before=("pred","mean"),after=("no_top_pred","mean"),signed=("change","mean"),
                abs_change=("abs_change","mean")).reset_index())
    pairs = pd.concat(tables,ignore_index=True)
    lines = []
    for key,group in pairs.groupby("check"):
        views = {"All":group,"12 kHz recorder":group[group.rate==12000],"13 minutes":group[group.site.isin(SHORT)]}
        views.update({f"Station {int(s):02d}":g for s,g in group.groupby("site")})
        for label,g in views.items():
            if not len(g):
                continue
            null = g[g.y==0]
            lines.append(dict(check=key,subset=label,n=len(g),backgrounds=g.bg.nunique(),
                target_change=g.target_delta.abs().mean(),mean_abs_change=g.prediction_delta.abs().mean(),
                discrepancy=g.disagreement.abs().mean(),rmse_before=np.sqrt(np.mean((g.pred-g.y)**2)),
                rmse_after=np.sqrt(np.mean((g.after-g.target_after)**2)),
                null_n=len(null),null_original=null.pred.mean(),null_changed=null.after.mean()))
    summary = pd.DataFrame(lines)
    if tuple(sites)==tuple(SITES):
        pairs.to_parquet(OUT/"support_pairs.parquet",index=False)
        summary.to_csv(OUT/"support_summary.csv",index=False)
        pd.concat(histories,ignore_index=True).to_csv(OUT/"upper_band_by_month.csv",index=False)
    print(summary.round(5).to_string(index=False))
    return summary,pairs

if __name__=="__main__":
    with timed("support_sensitivity"):
        compare_support()
