"""How much of the apparent real-world transfer gain comes from site composition?"""
from common import *

def field_weighting():
    folder=OUT/"transfer_loso"
    bysite=pd.read_csv(folder/"matched.csv").set_index("site")
    paired=pd.read_csv(OUT/"withheld_band_pairs.csv")
    base=pd.read_parquet(OUT/"natural_oof.parquet").set_index("row")
    other=pd.concat([pd.read_parquet(folder/f"unaltered_{s:02d}.parquet") for s in SITES],
                    ignore_index=True).set_index("row")
    assert other.index.equals(base.index)
    base["broader"]=other.broader
    groups=paired[["site","day"]].copy()
    for key in ("pred","broader","floor_p10","smooth","nmf"):
        d=base.loc[paired.event,key].to_numpy(float)-base.loc[paired.control,key].to_numpy(float)
        groups[key]=.5+.5*np.sign(d)
    groups["change"]=groups.broader-groups.pred
    groups["p10_advantage"]=groups.floor_p10-groups.broader
    cols=list(groups.columns[2:])
    exp=groups.groupby("site")[cols].mean()
    for key in ("pred","broader","floor_p10","smooth","change"):
        np.testing.assert_allclose(exp[key],bysite.loc[exp.index,key],rtol=0.,atol=1.e-12)
    out=[]
    def add(rule,g,weights):
        w=weights/np.sum(weights)
        values=w@g[cols].to_numpy()
        out.append(dict(rule=rule,sites=g.site.nunique(),site_days=g[["site","day"]].drop_duplicates().shape[0],
                        n=len(g),max_pair_weight=w.max(),**dict(zip(cols,values))))
    for label,subset in (("all",groups),("at_least_5_days",groups[groups.site.isin(bysite.index[bysite.days>=5])])):
        # The day threshold is the same as for reporting site intervals.
        add(label+"_pairs",subset,np.ones(len(subset)))
        add(label+"_days",subset,1./subset.groupby(["site","day"]).site.transform("size").to_numpy())
        add(label+"_sites",subset,1./subset.groupby("site").site.transform("size").to_numpy())
    for s in exp.index:
        g=groups[groups.site.ne(s)]
        add(f"omit_site_{s:02d}",g,np.ones(len(g)))
    results=pd.DataFrame(out)
    np.testing.assert_allclose(results.loc[0,"change"],bysite.loc[0,"change"],atol=1.e-12)
    np.testing.assert_allclose(results.loc[2,cols].to_numpy(float),exp.mean().to_numpy(float),atol=1.e-12)
    assert results.loc[0,"n"]==624 and results.loc[0,"sites"]==8
    results.to_csv(OUT/"field_weighting.csv",index=False)
    print(results[["rule","sites","site_days","n","pred","broader","floor_p10","change"]].round(5).to_string(index=False))
    return results

if __name__=="__main__":
    field_weighting()
