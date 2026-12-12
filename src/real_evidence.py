"""Independent evidence on the real series. No label or feature from this module enters any fit."""
from common import *
import pyarrow.parquet as pq

def reserved_low_bands(meta):
    """Join 20 and 25.1 Hz by exact recorder and export timestamp. Never included in the 25 inputs."""
    extra = np.full((len(meta),15),np.nan,np.float32)
    for f in sorted((RAW/"acoustics").glob("*.parquet")):
        sid = int(f.name[:2])
        frame = pq.read_table(f,columns=["recorder","t","TOL_20","TOL_25.1","TOL_100"]).to_pandas(categories=["recorder"])
        for recorder,g in meta[meta.site==sid].groupby("recorder"):
            pool = frame[frame.recorder==recorder]
            pool = pool[~pool.t.duplicated(keep=False)].set_index("t")
            n = int(g.n_min.iloc[0])
            t = g.start.to_numpy()[:,None]+np.arange(n)*np.timedelta64(1,"m")
            where = pool.index.get_indexer(t.ravel())
            assert np.min(where)>=0
            bands = pool.iloc[where][["TOL_20","TOL_25.1"]].to_numpy()
            valid = np.isfinite(bands).all(1)&(bands>=0).all(1)&(bands<=200).all(1)
            p = np.where(valid,levels(energy(bands).sum(1)),np.nan)
            extra[g.index,:n] = p.reshape(-1,n)
            # Check an in-grid anchor independently against each timestamp used for the join.
            a = np.load(CACHE/"observations.npy",mmap_mode="r")
            np.testing.assert_array_equal(a[g.index,:n,5],pool.TOL_100.to_numpy()[where].reshape(-1,n))
    return extra

def observed_traces(z):
    # Missing minutes are absent observations. Do not turn an empty sum into zero sound.
    traces = []
    for sl in (SHIP,slice(17,25),slice(None)):
        sub = z[:,:,sl]
        traces.append(np.where(np.isfinite(sub).all(axis=2),levels(np.nansum(energy(sub),2)),np.nan))
    return np.stack(traces,axis=2).astype(np.float32)

def event_diagnostics(z, ship, high, low):
    """Operational screen keyed to the maximum of the six shipping bands, independent of ML."""
    n = z.shape[1]
    t = ship.argmax(1)
    r = np.arange(len(t))
    l,rgt = np.median(ship[:,:3],axis=1),np.median(ship[:,-3:],axis=1)
    prom = ship[r,t]-np.maximum(l,rgt)
    edges = np.concatenate([z[:,:3,:11],z[:,-3:,:11]],axis=1)
    nband = (z[r,t,:11]-np.median(edges,axis=1)>3.).sum(1)
    support = np.maximum(ship[r,np.maximum(t-1,0)],ship[r,np.minimum(t+1,n-1)])
    event = ((t>=3)&(t<n-3)&(prom>=6)&(prom<38)&(np.abs(l-rgt)<6)&(nband>=6)&
             (ship[r,t]-support<5)&np.isfinite(z).all((1,2)))
    # Relative burden per window: fraction above the louder flank on coherent events only.
    s = energy(ship)
    excess = np.maximum(s-energy(np.maximum(l,rgt))[:,None],0).sum(1)/s.sum(1)
    # Half-window shifts are within-record negative timing controls. No assumption of vessel absence.
    j = (t+n//2)%n
    paired = np.isfinite(low).all(1)
    return pd.DataFrame({"pulse":event,"lf_rise":prom,"co_bands":nband,"excess":excess,
          "burden":event*excess,"high_rise":high[r,t]-np.median(high,1),
          "peak_min":t+1,"paired":paired,
          "low_at_peak":np.where(paired,low[r,t]-np.median(low,1),np.nan),
          "low_at_shift":np.where(paired,low[r,j]-np.median(low,1),np.nan),
          "low_delta":np.where(paired,low[r,t]-low[r,j],np.nan),
          "low_range":np.ptp(low,1),"first_contrast":ship[:,0]-np.median(ship[:,1:],axis=1),
          "first_energy":s[:,0]/s.sum(1),"lf_span":np.ptp(ship,axis=1),
          "hf_span":np.ptp(high,axis=1)})

def trace_audit():
    meta,obs = read_windows()
    low = reserved_low_bands(meta)
    traces = np.concatenate([observed_traces(obs[i:i+1024]) for i in range(0,len(meta),1024)])
    np.save(CACHE/"real_traces.npy",np.concatenate([traces,low[:,:,None]],axis=2))
    batches = []
    for n,g in meta.groupby("n_min"):
        for start in range(0,len(g),2048):
            ix = g.index.to_numpy()[start:start+2048]
            a = event_diagnostics(obs[ix,:n],traces[ix,:n,0],traces[ix,:n,1],low[ix,:n])
            a["row"] = ix
            batches.append(a)
    features = pd.concat(batches,ignore_index=True).sort_values("row").reset_index(drop=True)
    assert np.array_equal(features.row,meta.row)
    features.to_parquet(OUT/"observed_evidence.parquet",index=False)
    check = meta[["row","site"]].merge(features,on="row",validate="1:1")
    print(check.groupby("site").agg(n=("pulse","size"),coherent=("pulse","sum"),
                 low_available=("paired","sum"),first_share=("first_energy","median")).round(4))
    return check

def cluster_means(g, columns, keys, stream, draws=2000, min_blocks=5):
    """Pairs stay together. Resample all windows of each original day or site in one block."""
    means = g[columns].mean().to_numpy()
    agg = g.groupby(keys,sort=True,observed=True)[columns].agg(["sum","count"])
    m = len(agg)
    if m<min_blocks:
        return means,np.full(len(columns),np.nan),np.full(len(columns),np.nan),m
    sums = agg.xs("sum",level=1,axis=1).to_numpy(dtype=float)
    counts = agg.xs("count",level=1,axis=1).to_numpy(dtype=float)
    rng = rng_for(126,stream)
    boots = []
    for j in range(0,draws,100):
        w = rng.multinomial(m,np.full(m,1./m),size=min(100,draws-j))
        boots.append((w@sums)/np.maximum(w@counts,1))
    lo,hi = np.quantile(np.concatenate(boots),[.025,.975],axis=0)
    return means,lo,hi,m

def make_profiles():
    """QC-minute coverage, then equal weight per site. Export clock only."""
    h = pd.read_parquet(OUT/"recorder_date_hour.parquet")
    day = pd.read_csv(OUT/"recorder_day.csv",parse_dates=["date"])
    assert h.n.sum()==day.n.sum()==read_json(OUT/"sa_summary.json")["qc_minutes"]
    day["month"] = day.date.dt.month
    groups = {"Ports":PORTS,"Coastal":COAST,"Other":tuple(sorted(set(SITES)-set(PORTS)-set(COAST)))}
    site_data, pooled = [], []
    for scale,df in [("hour",h),("month",day)]:
        tab = df.groupby(["site",scale]).agg(minutes=("n","sum"),n_days=("date","nunique"),
             median_db=("med","median"),anomaly=("anomaly","median")).reset_index()
        tab = tab.rename(columns={scale:"bin"})
        tab["axis"] = scale
        site_data.append(tab)
        # Each recorded site, irrespective of duty cycle, contributes one value per bin.
        for group,sites in groups.items():
            for k in (range(24) if scale=="hour" else range(1,13)):
                sel = tab[(tab.bin==k)&tab.site.isin(sites)]
                pooled.append(dict(axis=scale,group=group,bin=k,sites=len(sel),
                                   minutes=sel.minutes.sum(),site_days=sel.n_days.sum(),
                                   mean_anomaly=sel.anomaly.mean(),min_anomaly=sel.anomaly.min(),
                                   max_anomaly=sel.anomaly.max()))
    pd.concat(site_data,ignore_index=True).to_csv(OUT/"profile_by_site.csv",index=False)
    pd.DataFrame(pooled).to_csv(OUT/"profile_by_group.csv",index=False)
    # A coverage sensitivity check for monthly estimates. Leave out site-months
    # represented by fewer than five recording dates, keeping omitted bins empty.
    monthly = pd.concat(site_data,ignore_index=True).query("axis=='month'").copy()
    monthly["group"] = np.select([monthly.site.isin(PORTS),monthly.site.isin(COAST)],
                                   ["Ports","Coastal"],default="Other")
    monthly[monthly.n_days>=5].groupby(["group","bin"]).agg(sites=("site","size"),
        anomaly=("anomaly","mean")).reset_index().to_csv(OUT/"profile_coverage_check.csv",index=False)

def pair_withheld_events():
    """A second real-data control. Neither event nor quiet criterion uses a model input."""
    meta,_ = read_windows()
    traces = np.load(CACHE/"real_traces.npy",mmap_mode="r")
    pairs = []
    for sid,site in meta.groupby("site"):
        n = int(site.n_min.iloc[0])
        h = traces[site.row.to_numpy(),:n,3]
        paired = np.isfinite(h).all(1)
        t = h.argmax(1)
        r = np.arange(len(h))
        a,b = np.median(h[:,:3],1),np.median(h[:,-3:],1)
        prop = h[r,t]-np.maximum(a,b)
        near = np.maximum(h[r,np.maximum(t-1,0)],h[r,np.minimum(t+1,n-1)])
        positive = paired&(t>=3)&(t<n-3)&(prop>=6)&(np.abs(a-b)<6)&(h[r,t]-near<5)
        quiet = paired&(np.ptp(h,1)<4)
        sub = site[["site","start","row","ship_med","rec_no","wid"]].copy()
        sub["day"] = sub.start.dt.floor("D")
        sub["positive"] = positive
        sub["quiet"] = quiet
        for (day,rec),g in sub.groupby(["day","rec_no"],sort=True):
            if not g.positive.any() or not g.quiet.any():
                continue
            controls = g[g.quiet]
            # Greedy chronological matching, no replacement, with a 6-hour caliper.
            for e in g[g.positive].itertuples(index=False):
                dt = np.abs((controls.start-e.start).dt.total_seconds()/3600.)
                db = np.abs(controls.ship_med-e.ship_med)
                ok = (dt<=6)&(db<=2)
                if not ok.any():
                    continue
                j = (dt[ok]/6.+db[ok]/2.).idxmin()
                pairs.append(dict(site=sid,day=day,rec_no=rec,event=e.row,control=int(j),
                            event_wid=e.wid,control_wid=controls.loc[j,"wid"],hours=dt[j],level_gap=db[j]))
                controls = controls.drop(index=j)
    cross = pd.DataFrame(pairs)
    assert cross.control.is_unique and cross.event.is_unique and not set(cross.control)&set(cross.event)
    cross.to_csv(OUT/"withheld_band_pairs.csv",index=False)
    print(f"Matched {len(cross):,} withheld-band events across {cross.site.nunique()} sites.")
    return cross

def compare_pairs(data):
    pairs = pd.read_csv(OUT/"withheld_band_pairs.csv")
    base = data.set_index("row")
    metrics = ["lf_span","hf_span","ship_leq","floor_p10","smooth","nmf","pred","score","pulse"]
    result = []
    for j,col in enumerate(metrics):
        a = base.loc[pairs.event,col].to_numpy(float)
        b = base.loc[pairs.control,col].to_numpy(float)
        g = pairs.assign(gap=a-b,win=(a>b).astype(float)+.5*(a==b))
        mean,lo,hi,m = cluster_means(g,["gap","win"],["site","day"],500+j)
        result.append(dict(measure=col,n=len(g),n_days=m,sites=g.site.nunique(),event=a.mean(),
           reference=b.mean(),diff=mean[0],diff_lo=lo[0],diff_hi=hi[0],win=mean[1],win_lo=lo[1],win_hi=hi[1]))
    pd.DataFrame(result).to_csv(OUT/"matched_contrasts.csv",index=False)

def pressure_table(data):
    """Map values and uncertainty for every site. Real scores are similarity indices."""
    traces = np.load(CACHE/"real_traces.npy",mmap_mode="r")
    rows = []
    for s,g in data.groupby("site"):
        vals,lo,hi,days = cluster_means(g,["pulse","burden","pred","floor_p10","smooth","nmf"],
                                         "day",s)
        item = {"site":s,"name":NAMES[s],"windows":len(g),"observed_min":int(g.n_min.sum()),
                "first":g.start.min(),"last":g.last_observed.max(),"days":days,
                "median_db":np.nanmedian(traces[g.row.to_numpy(),:,0]),
                "pulses":int(g.pulse.sum()),"low_valid":int(g.paired.sum()),
                "peak_first":float((g.peak_min==1).mean()),
                "first_energy_median":g.first_energy.median(),"first_contrast_median":g.first_contrast.median()}
        for j,k in enumerate(["pulse","burden","pred","floor_p10","smooth","nmf"]):
            item[k] = vals[j]
            item[k+"_lo"] = lo[j]
            item[k+"_hi"] = hi[j]
        rows.append(item)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"pressure_by_site.csv",index=False)
    return tab

def screen_controls(data):
    """Describe independent acoustic alignment and disagreement across all eligible recordings."""
    true = data.pulse & data.paired
    q = data[true].copy()
    q["same"] = (q.low_at_peak>=3).astype(float)
    q["shift"] = (q.low_at_shift>=3).astype(float)
    # A second control preserves selection of an interior minute. Count all other
    # eligible peak slots in the very same recording, never across a data gap.
    tr = np.load(CACHE/"real_traces.npy",mmap_mode="r")
    probes = tr[q.row.to_numpy(),:,3]
    interior = ((np.arange(15)[None,:]>=3)&(np.arange(15)[None,:]<(q.n_min.to_numpy()[:,None]-3))&
                (np.arange(15)[None,:]!=q.peak_min.to_numpy()[:,None]-1))
    on = (probes-np.nanmedian(probes,axis=1)[:,None]>=3.)
    q["interior"] = (on&interior).sum(1)/interior.sum(1)
    q["interior_gain"] = q.same-q.interior
    q["gain"] = q.same-q["shift"]
    q["hit"] = (q.low_delta>0).astype(float)
    cols = ["same","shift","gain","interior","interior_gain","hit","low_delta","pred","floor_p10","smooth","burden"]
    stats = []
    for s,g in [(0,q),*list(q.groupby("site"))]:
        mean,lo,hi,blocks = cluster_means(g,cols,["site","day"],s+100)
        row = dict(site=s,n=len(g),days=blocks)
        for j,k in enumerate(cols):
            row[k] = mean[j]
            row[k+"_lo"],row[k+"_hi"] = lo[j],hi[j]
        stats.append(row)
    pd.DataFrame(stats).to_csv(OUT/"timing_controls.csv",index=False)
    checks = {"All":np.ones(len(data),bool),"Coherent":data.pulse,
              "Weak":(data.lf_span<3)&(data.hf_span<3),
              "High band only":(data.lf_span<6)&(data.hf_span>=12),
              "First minute":data.peak_min.eq(1),"Other":~data.pulse,
              "Nominal 12 kHz":data.sample_rate_hz.eq(12000)}
    nature = []
    for label,mask in checks.items():
        g = data[mask]
        cols = ["pred","score","floor_p10","smooth","nmf","low_at_peak","lf_span","hf_span"]
        a,b,c,days = cluster_means(g,cols,["site","day"],203+len(nature))
        row = {"case":label,"n":len(g),"site_days":days}
        for j,col in enumerate(cols):
            row[col] = a[j]
            row[col+"_lo"],row[col+"_hi"] = b[j],c[j]
        nature.append(row)
    pd.DataFrame(nature).to_csv(OUT/"natural_controls.csv",index=False)
    # Before/after removing the first slot or two top bands. Timing remains unchanged.
    stress = []
    for key,mask in [("no_first",data.site.isin(SHORT)),("no_top",data.sample_rate_hz.eq(12000))]:
        sel = data[mask]
        for s,g in [(0,sel),*list(sel.groupby("site"))]:
            for alg in ["pred","floor_p10","nmf","smooth","score"]:
                v = g[key+"_"+alg] - g[alg]
                assert v.notna().all()
                stress.append(dict(check=key,site=s,n=len(g),method=alg,before=g[alg].mean(),
                     after=g[key+"_"+alg].mean(),mean_change=v.mean(),mean_abs=v.abs().mean(),
                     p90_abs=v.abs().quantile(.90)))
    pd.DataFrame(stress).to_csv(OUT/"real_sensitivity.csv",index=False)

def select_cases(data):
    """Median representatives within predeclared acoustic strata, using measurements only."""
    bins = [("Quiet", (data.site==5)&(data.lf_span<3)&(data.hf_span<3),"lf_span"),
            ("Coherent", (data.site==1)&data.pulse&(data.low_at_peak>=3),"lf_rise"),
            ("High band", (data.site==13)&(data.hf_span>=12)&(data.lf_span<6),"hf_span"),
            ("Boundary", (data.site==3)&(data.peak_min==1),"first_contrast")]
    choices = []
    for label,cond,col in bins:
        g = data[cond&data.paired]
        assert len(g)>0, label
        i = (g[col]-g[col].median()).abs().idxmin()
        choices.append(dict(case=label,n_stratum=len(g),criterion=col,**data.loc[i].to_dict()))
    pd.DataFrame(choices).to_csv(OUT/"natural_cases.csv",index=False)

def summarize_real():
    data = pd.read_parquet(OUT/"natural_oof.parquet").merge(
          pd.read_parquet(OUT/"observed_evidence.parquet"),on="row",validate="1:1")
    data["day"] = data.start.dt.floor("D")
    data["hour"] = data.start.dt.hour
    data["month"] = data.start.dt.month
    tab = pressure_table(data)
    screen_controls(data)
    select_cases(data)
    compare_pairs(data)
    bytime = []
    for scale in ("hour","month"):
        g = data.groupby(["site",scale]).agg(n=("wid","size"),days=("day","nunique"),
             ship=("ship_med","median"),pulses=("pulse","sum"),burden=("burden","mean"),
             pred=("pred","mean"),p10=("floor_p10","mean")).reset_index()
        bytime.append(g.rename(columns={scale:"bin"}).assign(axis=scale))
    pd.concat(bytime,ignore_index=True).to_csv(OUT/"pressure_by_time.csv",index=False)
    print(tab[["site","windows","days","median_db","pulses","burden","pred"]].round(4).to_string(index=False))
    return data

if __name__=="__main__":
    with timed("real_controls"):
        trace_audit()
        make_profiles()
        pair_withheld_events()
        if (OUT/"natural_oof.parquet").exists():
            summarize_real()
