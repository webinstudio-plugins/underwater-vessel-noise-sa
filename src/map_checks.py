"""Field-only stability checks. No model fitting, external input or time imputation."""
from common import *
from real_evidence import observed_traces, event_diagnostics, cluster_means

def origin_checks():
    """Use paired windows from the exact same run. Restrict all offsets to common starts."""
    m,x = read_windows()
    tr = np.load(CACHE/"real_traces.npy",mmap_mode="r")
    e = pd.read_parquet(OUT/"observed_evidence.parquet")
    assert m.row.equals(e.row)
    eligible = (m.site.eq(m.site.shift(-1))&m.rec_no.eq(m.rec_no.shift(-1))&
            m.n_min.eq(15)&m.n_min.shift(-1).eq(15)&(m.start.shift(-1)-m.start).eq(pd.Timedelta(minutes=15)))
    bases = m.loc[eligible,["row","site","rec_no","start"]].copy().reset_index(drop=True)
    bases["day"] = bases.start.dt.floor("D")
    pieces = []
    for j in range(0,len(bases),2048):
        block = bases.iloc[j:j+2048].copy()
        k = block.row.to_numpy()
        raw = np.concatenate([x[k],x[k+1]],axis=1)
        low = np.concatenate([tr[k,:,3],tr[k+1,:,3]],axis=1)
        assert np.isfinite(raw).all()
        for shift in (0,5,10):
            sub = raw[:,shift:shift+15]
            a = observed_traces(sub)
            test = event_diagnostics(sub,a[:,:,0],a[:,:,1],low[:,shift:shift+15])
            block[f"excess_{shift}"] = test.burden.to_numpy()
            block[f"event_{shift}"] = test.pulse.to_numpy()
            if shift==0:
                np.testing.assert_allclose(test.burden,e.burden.iloc[k],atol=1.e-7)
            else:
                block[f"gap_{shift}"] = block[f"excess_{shift}"]-block.excess_0
        pieces.append(block)
    all_cases = pd.concat(pieces,ignore_index=True)
    assert all_cases.row.is_unique
    # Compare means on matched anchors, keeping observations of each site-day together.
    out = []
    for s,g in [(0,all_cases),*all_cases.groupby("site")]:
        cols = ["excess_0","excess_5","excess_10","event_0","event_5","event_10","gap_5","gap_10"]
        mid,lo,hi,d = cluster_means(g,cols,["site","day"],stream=1001+s)
        record = dict(site=s,n=len(g),days=d)
        for j,k in enumerate(cols):
            record[k] = mid[j]
            record[k+"_lo"] = lo[j]
            record[k+"_hi"] = hi[j]
        record["extent"] = np.ptp(mid[:3])
        out.append(record)
    report = pd.DataFrame(out)
    report.to_csv(OUT/"window_origin.csv",index=False)
    print(report[["site","n","days","excess_0","excess_5","excess_10","extent"]].round(5).to_string(index=False))
    return report

def pressure_intervals():
    """Intervals for time cells and sensitivity to grouping by date versus week."""
    data = pd.read_parquet(OUT/"natural_oof.parquet").merge(
        pd.read_parquet(OUT/"observed_evidence.parquet",columns=["row","burden","pulse"]),on="row",validate="1:1")
    data["day"] = data.start.dt.floor("D")
    data["week"] = data.day.dt.to_period("W-SUN").dt.start_time
    data["month"] = data.start.dt.month
    data["hour"] = data.start.dt.hour
    out = []
    counter = 0
    for axis in ("station","month","hour"):
        keys = ["site"] if axis=="station" else ["site",axis]
        for ids,g in data.groupby(keys,observed=True,sort=True):
            counter += 1
            site = ids[0]
            record = dict(site=site,axis=axis,bin=0 if len(ids)==1 else ids[1],windows=len(g),
                    minutes=int(g.n_min.sum()),first=g.start.min(),last=g.last_observed.max(),
                    days=g.day.nunique(),weeks=g.week.nunique(),recorders=g.rec_no.nunique(),
                    pulses=int(g.pulse.sum()),median_db=g.ship_med.median())
            # The original date blocks are the reporting convention. A longer
            # block is included for persistent weather and repeat passages.
            for key in ("day","week"):
                vals,lo,hi,n = cluster_means(g,["burden","pred","smooth"],key,
                      stream=1800+counter*2+int(key=="week"))
                for j,q in enumerate(("burden","pred","smooth")):
                    record[q] = vals[j]
                    record[f"{q}_{key}_lo"] = lo[j]
                    record[f"{q}_{key}_hi"] = hi[j]
            out.append(record)
    table = pd.DataFrame(out)
    original = pd.read_csv(OUT/"pressure_by_time.csv")
    matches = original.merge(table[table.axis!="station"],on=["axis","site","bin"],validate="1:1")
    assert len(matches)==len(original) and matches.n.equals(matches.windows)
    for k in ("pred","burden"):
        np.testing.assert_allclose(matches[k+"_x"],matches[k+"_y"],atol=1.e-10)
    for axis in ("station","month","hour"):
        assert table[table.axis==axis].windows.sum()==len(data)
    table.to_csv(OUT/"pressure_intervals.csv",index=False)
    print("Intervals for",len(table),"station, month and hour cells. Limits suppressed below five blocks.")
    return table

if __name__=="__main__":
    with timed("origin"):
        origin_checks()
    if (OUT/"natural_oof.parquet").is_file():
        with timed("map_uncertainty"):
            pressure_intervals()
