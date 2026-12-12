"""Compare predictions made without a site's data to predictions made with its earlier periods."""
from common import *
from features import acoustic_features
from train_and_eval import model_path, load_bundle, predict_bundle
from real_evidence import cluster_means
from scipy.stats import spearmanr

def predict_late_recordings():
    meta,obs = read_windows()
    pick = meta.index[meta.part=="late"].to_numpy()
    assert (meta.part.to_numpy()[pick]=="late").all()
    expected_hash = read_json(OUT/"fold_00.json")["sha256"]
    assert file_sha(model_path(0))==expected_hash
    bundle = load_bundle(model_path(0))
    features = pd.read_parquet(CACHE/"natural_features.parquet")
    pieces = []
    for j in range(0,len(pick),2048):
        idx = pick[j:j+2048]
        piece = predict_bundle(bundle,features.iloc[idx],obs[idx])
        piece["row"] = idx
        pieces.append(piece)
    out = pd.concat(pieces,ignore_index=True)
    assert out.row.is_unique and np.array_equal(out.row,pick)
    out.to_parquet(OUT/"late_natural_time.parquet",index=False)
    print("Time-only unaltered observations",len(out),flush=True)
    return out

def compare_field_transfers():
    earlier = pd.read_parquet(OUT/"late_natural_time.parquet")
    oof = pd.read_parquet(OUT/"natural_oof.parquet")
    same = oof[oof.part=="late"].merge(earlier[["row","pred","score"]],on="row",
                          suffixes=("_loso","_time"),validate="1:1")
    assert len(same)==len(earlier)
    same["day"] = same.start.dt.floor("D")
    same["difference"] = same.pred_loso-same.pred_time
    same["absolute"] = same.difference.abs()
    stats = []
    for sid,g in [(0,same),*same.groupby("site")]:
        m,lo,hi,days=cluster_means(g,["difference","absolute"],["site","day"],411+sid)
        stats.append(dict(site=sid,n=len(g),days=days,held_site=g.pred_loso.mean(),
           held_time=g.pred_time.mean(),signed=m[0],mean_abs=m[1],abs_lo=lo[1],abs_hi=hi[1],
           corr=spearmanr(g.pred_loso,g.pred_time).statistic,abs90=g.absolute.quantile(.9)))
    table = pd.DataFrame(stats)
    table.to_csv(OUT/"natural_model_shift.csv",index=False)
    print(table.round(4).to_string(index=False))
    return table

if __name__=="__main__":
    with timed("natural_transfer"):
        predict_late_recordings()
        if (OUT/"natural_oof.parquet").exists():
            compare_field_transfers()
