"""Produce a local station data card and quantify numerical sensitivity at the event threshold."""
from common import *

def check_screen(meta,x,ev,cat):
    """Assess float precision and rounded coincident rises without changing the frozen design."""
    observed = ev.pulse.to_numpy()
    candidate = meta.index.isin(cat.row)
    donors = meta.index.isin(cat.loc[cat.donor,"row"])
    screen = meta.site.isin(PORTS)&meta.part.ne("gap")
    extra=np.zeros(len(x),bool)
    rounded=np.zeros(len(x),bool)
    counts=np.zeros(len(x),int)
    borderline=np.full(len(x),np.nan)
    for n,g in meta.groupby("n_min"):
        for first in range(0,len(g),1024):
            ix=g.index.to_numpy()[first:first+1024]
            z=x[ix,:n].astype(float)
            ship=levels(energy(z[:,:,SHIP]).sum(2))
            k=ship.argmax(1)
            r=np.arange(len(k))
            left=np.median(ship[:,:3],axis=1)
            right=np.median(ship[:,-3:],axis=1)
            prominence=ship[r,k]-np.maximum(left,right)
            neighbour=np.maximum(ship[r,np.maximum(0,k-1)],ship[r,np.minimum(n-1,k+1)])
            rises=z[r,k,:11]-np.median(np.concatenate((z[:,:3,:11],z[:,-3:,:11]),axis=1),axis=1)
            eligible=((k>=3)&(k<n-3)&(prominence>=6)&(prominence<38)&(np.abs(left-right)<6)
                      &(ship[r,k]-neighbour<5)&np.isfinite(z).all((1,2)))
            counts[ix]=(rises>3).sum(1)
            extra[ix]=eligible&(counts[ix]>=6)
            rounded[ix]=eligible&((np.round(rises,2)>3).sum(1)>=6)
            borderline[ix]=np.sort(rises,axis=1)[:,-6]
    np.testing.assert_array_equal(extra[screen],candidate[screen])
    different = (extra!=observed)|(extra!=rounded)
    detail=meta.loc[different,["row","site","wid","part"]].copy()
    detail["map"]=observed[different]
    detail["double"]=extra[different]
    detail["round_rise"]=rounded[different]
    detail["donor"]=donors[different]
    detail["sixth_rise_db"]=borderline[different]
    detail.to_csv(OUT/"event_boundaries.csv",index=False)
    return dict(seen=int(observed.sum()),double=int(extra.sum()),rounded=int(rounded.sum()),
                port_mismatch=int(((observed!=candidate)&screen).sum()),
                mismatch_donors=int((donors&(observed!=candidate)&screen).sum()),
                changed=int((rounded!=observed).sum()))

def summarize_measurements():
    meta,x=read_windows()
    a=pd.read_csv(OUT/"recorder_audit.csv")
    b=pd.read_csv(OUT/"band_coverage.csv")
    p=pd.read_csv(OUT/"pressure_by_site.csv").set_index("site")
    e=pd.read_parquet(OUT/"observed_evidence.parquet")
    cat=pd.read_csv(OUT/"port_candidates.csv")
    stat=check_screen(meta,x,e,cat)
    traces=np.load(CACHE/"real_traces.npy",mmap_mode="r")
    h=pd.read_csv(OUT/"profile_by_site.csv")
    lines=[]
    for s,g in meta.groupby("site"):
        rec=a[a.site==s]
        bands=b[b.site==s]
        w=traces[g.row.to_numpy(),:,0]
        q=np.nanpercentile(w,[1,10,50,90,99])
        np.testing.assert_allclose(q[2],p.loc[s,"median_db"],atol=2e-5)
        c=cat.loc[cat.site==s]
        h2=h[h.site.eq(s)]
        hours=h2[h2.axis.eq("hour")]
        months=h2[h2.axis.eq("month")]
        hi=hours.loc[hours.anomaly.idxmax()]
        lo=hours.loc[hours.anomaly.idxmin()]
        rec_rates=" / ".join(f"{v//1000}" for v in sorted(rec.rate.unique()))
        row=dict(site=s,name=NAMES[s],rate_khz=rec_rates,records=int(rec.rows.sum()),qc=int(rec.qc_minutes.sum()),
            observed_window_minutes=int(np.isfinite(w).sum()),windows=len(g),longest=int(rec.max_run.max()),
            first=g.start.min(),last=g.last_observed.max(),days=int(p.loc[s,"days"]),
            columns=len(bands),full_bands=int(bands.missing.eq(0).sum()),
            partial_bands=int((bands.missing.gt(0)&bands.valid.gt(0)).sum()),empty_bands=int(bands.valid.eq(0).sum()),
            missing_input=int(bands.loc[bands.challenge,"missing"].sum()),
            export_p01=q[0],export_p10=q[1],export_median=q[2],export_p90=q[3],export_p99=q[4],
            coherent=int(p.loc[s,"pulses"]),mean_excess=p.loc[s,"burden"],port_candidates=len(c),
            donors=int(c.donor.sum()),hours=len(hours),months=len(months),months_ge5=int(months.n_days.ge(5).sum()),
            loud_hour=int(hi.bin),quiet_hour=int(lo.bin),hour_range_db=hi.anomaly-lo.anomaly)
        assert row["columns"]==row["full_bands"]+row["partial_bands"]+row["empty_bands"]==62
        lines.append(row)
    out=pd.DataFrame(lines)
    assert out.records.sum()==1715779 and out.qc.sum()==1667041 and out.missing_input.sum()==0
    assert out.coherent.sum()==3611 and out.donors.sum()==len(pd.read_parquet(CACHE/"donors.parquet"))
    out.to_csv(OUT/"station_eda.csv",index=False)
    t=[]
    for r in out.itertuples():
        t.append(f"| {r.site:02d} {r.name} | {r.rate_khz} | {r.records:,} | {r.qc:,} | "
                 f"{r.full_bands}/{r.partial_bands}/{r.empty_bands} | {r.longest:,} | {r.windows:,} | "
                 f"{r.export_p10:.1f} / {r.export_median:.1f} / {r.export_p90:.1f} | {r.coherent:,} | {r.mean_excess:.2%} |")
    activity=[]
    roles=[]
    for s in PORTS:
        g=cat[(cat.site==s)&cat.donor]
        n=g.groupby("part").size()
        roles.append(f"| {NAMES[s]} | {int(n.fit)} | {int(n.cal)} | {int(n.late)} |")
        subset=g[g.part=="late"]
        example=subset.loc[(subset.prominence_db-subset.prominence_db.median()).abs().idxmin()]
        activity.append(f"| {NAMES[s]} | \x60{example.wid}\x60 | {int(example.peak_min)} | "
                       f"{example.prominence_db:.2f} dB | {int(example.coincident_bands)}/11 |")
    profiles=pd.read_csv(OUT/"profile_by_group.csv")
    hr=profiles[(profiles.axis=="hour")&(profiles.group=="Ports")]
    low,high=hr.loc[hr.mean_anomaly.idxmin()],hr.loc[hr.mean_anomaly.idxmax()]
    sept=profiles[(profiles.axis=="month")&(profiles.group=="Coastal")&profiles.bin.eq(9)].iloc[0]
    dense=pd.read_csv(OUT/"profile_coverage_check.csv").query("group=='Coastal' and bin==9").iloc[0]
    note=f"""# Acoustic measurement audit

All times follow the exported clock. The archive contains {len(a)} site–recorder pairs and {a.recorder.nunique()} distinct recorder strings. Site names follow the metadata. Each of the {len(out)} sites supplies 62 exported band columns. In the table, F/P/E counts columns with full, partial or empty numerical support. Rate is the nominal sampling rate in kHz. Run is the longest contiguous sequence of eligible minutes from one recorder.

| Station | kHz | Raw | QC | F/P/E | Run | Windows | P10 / median / P90 dB | Peaks | Excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t)}

The dB distribution covers {int(out.observed_window_minutes.sum()):,} measured minutes inside non-overlapping windows. For each minute we sum linear energy across the six 50.1–158.5 Hz bands and convert the sum to export dB. Absolute calibration remains unverified. Coherent peaks pass the adjacent-minute and multi-band screen in the paper. Excess averages their positive share over the louder flank with zero for windows that fail. No sound source is independently identified.

## Quality and support

- All {int(b.loc[b.challenge,'rows'].sum()):,} original cells in the 25 challenge bands were finite. Outside them, {int(b.missing.sum()):,} cells were missing. The complete [band audit](band_coverage.csv) gives the frequency range, support and distribution of each band by station.
- {int(a.seconds_ne60.sum()):,} source rows had a duration other than 60 seconds, {int(a.non_minres.sum()):,} were outside MinRes, {int(a.low_spread.sum()):,} had spectral spread below 6 dB and {int(a.negative_or_extreme_rows.sum()):,} had values outside 0–200 export dB. Counts overlap. The filter removed {int(out.records.sum()-out.qc.sum()):,} distinct rows. [Recorder-level checks](recorder_audit.csv)
- The nominal 12 kHz recorder contributed {int(a.loc[a.rate==12000,'rows'].sum()):,} rows. Its two upper band centres exceed 6 kHz. We preserved the exports and checked [sensitivity to masking](upper_band_by_month.csv). Simulated high-band cutoffs are controlled perturbations. Cape Recife and Riy Banks contribute 13 observed minutes per window with two missing slots. We never filled a gap with a different burst.
- Fish Hoek recorder 16 has no full window. Its QC minutes still inform the time profiles. Recorder 17 supplies the station’s windows. The site-level and recorder-level samples answer different questions.

## Time and coverage

In the port group, recorder-centred levels ranged from {low.mean_anomaly:+.1f} dB at hour {int(low.bin):02d} to {high.mean_anomaly:+.1f} dB at hour {int(high.bin):02d}. The coastal group’s September mean moved from {sept.mean_anomaly:+.1f} dB to {dense.anomaly:+.1f} dB when a station needed at least five dates in the month. Only {int(dense.sites)} station remained. These profiles describe the dates observed. Recorder turnover, tides, weather and changing site coverage can all affect them. [Station profiles](profile_by_site.csv) · [Coverage check](profile_coverage_check.csv)

## Port references

The bank reserves measured peaks separately within each time block. A donor has no background role in the same controlled design. Each held-station fit excludes the held site and shared recorder strings from both roles. The counts below include all reserved references. Only a subset is drawn for a given experiment.

| Station | Earlier | Calibration | Late |
|---|---:|---:|---:|
{chr(10).join(roles)}

For each port, the following late donor is closest to the median peak prominence among reserved references. The minute index starts at one. These are candidate transients. Their identity as vessels is unconfirmed.

| Port | Window | Peak minute | Rise above louder flank | Rising low bands |
|---|---|---:|---:|---:|
{chr(10).join(activity)}

The frozen map applies a strict rise above 3 dB in at least six bands. Its single-precision screen and the double-precision donor search differed on {stat['port_mismatch']} eligible port windows, of which {stat['mismatch_donors']} entered the donor bank. Across all sites, the map recorded {stat['seen']:,} peaks. Double precision yielded {stat['double']:,}. Rounding individual band rises to 0.01 dB before comparing to 3 dB gave {stat['rounded']:,}. This is a numerical sensitivity check. It does not change the frozen model or map. [Boundary cases](event_boundaries.csv) · [Port catalogue](port_candidates.csv)

See [station_eda.csv](station_eda.csv) for coverage, time extremes and the first and 99th percentiles. The measurements and all derived excerpts are restricted to this challenge.
"""
    (OUT/"measurement_audit.md").write_text(note,encoding="utf8")
    print(stat)
    print(out[["site","windows","days","coherent","donors"]].to_string(index=False))
    return out

if __name__=="__main__":
    summarize_measurements()
