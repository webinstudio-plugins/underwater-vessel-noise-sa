"""Audit every released site. Use only the SA release for windows, donors and map summaries."""
from common import *
import pyarrow.parquet as pq

def verify_release():
    checked = {}
    for row in (RAW / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, name = row.split(None, 1)
        assert (RAW / name).resolve().is_relative_to(RAW.resolve())
        checked[name] = file_sha(RAW / name)
        if checked[name] != digest:
            raise ValueError(f"Archive checksum mismatch for {name}")
    assert len(checked) == 14
    saves = {d:(RAW / d).read_text(encoding="utf8") for d in ("DATA_DICTIONARY.md", "README.md")}
    assert "sample_rate_hz" in saves["DATA_DICTIONARY.md"] and "1,715,779" in saves["README.md"]
    save_json(OUT / "sa_checksums.json", checked)
    stations = pd.read_csv(RAW / "stations.csv")
    stations["sid"] = stations.site.str.split().str[0].astype(int)
    recorders = pd.read_csv(RAW / "recorders.csv")
    recorders["sid"] = recorders.site.str.split().str[0].astype(int)
    recorders["rec_no"] = recorders.index + 1
    assert tuple(sorted(stations.sid)) == SITES and recorders.rows.sum() == stations.minutes.sum()
    return stations.set_index("sid"), recorders

def band_audit(pf, site):
    """Includes all original TOL columns, even those outside the challenge."""
    rows = []
    bands = [n for n in pf.schema_arrow.names if n.startswith("TOL_")]
    for c in bands:
        a = pf.read(columns=[c])[c].to_numpy()
        z = a[np.isfinite(a)]
        q = np.percentile(z, [0,1,10,50,90,99,100]) if len(z) else [np.nan]*7
        rows.append(dict(site=site, band=c, hz=float(c[4:]), challenge=c in BANDS, rows=len(a),
                         valid=len(z), missing=len(a)-len(z), negative=int((z < 0).sum()),
                         **dict(zip(["min","p01","p10","median","p90","p99","max"], q))))
    return rows

def extract_runs(g, x, valid, sid, rec_no):
    """Non-overlapping windows on a real clock. No concatenation across gaps, recs or sites."""
    t = g.t.to_numpy(dtype="datetime64[ms]")
    gaps = np.diff(t).astype("timedelta64[ms]").astype(np.int64)
    contiguous = (gaps == 60000) & valid[1:] & valid[:-1]
    starts = np.flatnonzero(valid & np.r_[True, ~contiguous])
    ends = np.flatnonzero(valid & np.r_[~contiguous, True]) + 1
    lengths = ends - starts
    n = 13 if sid in SHORT else 15
    if sid in SHORT:
        assert lengths.max() == 13, "Reassess duty cycle if the archive changes"
    repeats = lengths // n
    # A duty-cycled 13-minute run occupies real minute slots 1..13, followed by two unavailable slots.
    i0 = np.repeat(starts, repeats) + n * (np.arange(repeats.sum()) - np.repeat(repeats.cumsum() - repeats, repeats))
    if not len(i0):
        return None, None, lengths
    ix = i0[:,None] + np.arange(n)
    assert (np.diff(t[ix], axis=1) == np.timedelta64(60,"s")).all() and valid[ix].all()
    z = np.full((len(ix), 15, 25), np.nan, np.float32)
    z[:, :n] = x[ix]
    w = pd.DataFrame({"site":sid, "rec_no":rec_no, "recorder":g.recorder.iloc[0],
                      "sample_rate_hz":int(g.sample_rate_hz.iloc[0]),
                      "site_export":g.site.iloc[0], "start":t[i0], "last_observed":t[ix[:,-1]],
                      "n_min":n, "source_start":g.src_file.iloc[i0].to_numpy(),
                      "source_end":g.src_file.iloc[ix[:,-1]].to_numpy(),
                      "run_start":np.isin(i0,starts), "valid_cells":np.isfinite(z).sum((1,2))})
    w["wid"] = f"S{sid:02d}.R{rec_no:02d}." + w.start.dt.strftime("%Y%m%dT%H%M%S")
    # Data-only descriptors for audit and interpretation. Never model inputs.
    for name, sl in [("ship",SHIP), ("high",slice(17,25)), ("total",slice(None))]:
        p = levels(np.nansum(energy(z[:, :n, sl]), 2))
        w[name+"_med"] = np.median(p,1)
        w[name+"_range"] = np.ptp(p,1)
        w[name+"_peak_min"] = p.argmax(1)+1
        w[name+"_leq"] = levels(energy(p).mean(1))
    return w, z, lengths

def assign_blocks(meta):
    """Early 60%, calibration 15%, late 25% by station eligibility, plus a 60 min purge."""
    meta["part"] = ""
    for sid, g in meta.groupby("site", sort=True):
        idx = g.index.to_numpy()
        t = g.start.to_numpy()
        assert np.all(t[1:] >= t[:-1] + np.timedelta64(15,"m"))
        cut1, cut2 = t[int(.60*len(t))], t[int(.75*len(t))]
        part = np.select([t < cut1, t < cut2], ["fit", "cal"], default="late")
        for cut in [cut1, cut2]:
            part[(t < cut) & (t + np.timedelta64(75,"m") > cut)] = "gap"
        meta.loc[idx, "part"] = part
        for a,b in [("fit","cal"),("cal","late")]:
            assert t[part==a].max()+np.timedelta64(75,"m") <= t[part==b].min()
    meta["row"] = np.arange(len(meta))
    return meta

def audit_acoustics():
    stations, recs = verify_release()
    metas, arrays, bands, audits, hourlies, daily, profiles = [], [], [], [], [], [], []
    files = sorted((RAW / "acoustics").glob("*.parquet"))
    assert [int(f.name[:2]) for f in files] == list(SITES)
    for f in files:
        sid = int(f.name[:2])
        pf = pq.ParquetFile(f)
        bands.extend(band_audit(pf, sid))
        cols = ["site","recorder","sample_rate_hz","t","src_file","file_kind","dur",
                "qc_duration_ge55","qc_25band_finite","qc_25band_spread_ge6", *BANDS]
        frame = pf.read(columns=cols).to_pandas(categories=["recorder","src_file","file_kind","site"])
        assert len(frame) == stations.loc[sid,"minutes"] and frame.site.nunique() == 1
        assert frame.site.iloc[0] == stations.loc[sid,"site"]
        for rec, g in frame.groupby("recorder", observed=True, sort=True):
            rr = recs[(recs.sid==sid)&(recs.recorder==rec)].iloc[0]
            assert len(g) == rr.rows and g.sample_rate_hz.nunique() == 1
            g = g.sort_values("t", kind="stable").reset_index(drop=True)
            x = g[BANDS].to_numpy(dtype=np.float32)
            finite = np.isfinite(x)
            support = (finite.sum(1) >= 12) & finite[:,SHIP].all(1)
            # Keep observed common bands. No Nyquist assumption from an unverified filename.
            ok_values = (np.isnan(x) | ((x>=0)&(x<=200))).all(1)
            qc = (g.dur.eq(60) & g.qc_25band_spread_ge6 & g.file_kind.eq("MinRes") &
                  ~g.t.duplicated(keep=False)).to_numpy() & ok_values & support
            m, a, lengths = extract_runs(g,x,qc,sid,int(rr.rec_no))
            if m is not None:
                metas.append(m)
                arrays.append(a)
            # Profiles include all QC minutes, even if an entire window is unavailable.
            ts = g.t[qc]
            lev = levels(energy(x[qc,SHIP]).sum(1))
            minutes = pd.DataFrame({"site":sid,"rec_no":rr.rec_no, "date":ts.dt.floor("D").to_numpy(),
                                    "hour":ts.dt.hour.to_numpy(), "month":ts.dt.month.to_numpy(),
                                    "ship_db":lev, "rec_anomaly":lev-np.median(lev)})
            for key in ["hour","month"]:
                p = minutes.groupby(key).agg(n=("ship_db","size"), db=("ship_db","median"),
                      anomaly=("rec_anomaly","median"),p10=("ship_db",lambda u:u.quantile(.1)),
                      p90=("ship_db",lambda u:u.quantile(.9))).reset_index().rename(columns={key:"bin"})
                profiles.append(p.assign(site=sid,rec_no=rr.rec_no,axis=key))
            hourly = minutes.groupby(["date","hour"]).agg(n=("ship_db","size"),
                         med=("ship_db","median"),anomaly=("rec_anomaly","median")).reset_index()
            hourlies.append(hourly.assign(site=sid,rec_no=rr.rec_no))
            day = minutes.groupby("date").agg(n=("ship_db","size"), med=("ship_db","median"),
                           anomaly=("rec_anomaly","median")).reset_index()
            daily.append(day.assign(site=sid,rec_no=rr.rec_no))
            quant = dict(zip(["min","p01","p10","p50","p90","p99","max"], np.percentile(lev,[0,1,10,50,90,99,100])))
            audits.append(dict(site=sid,rec_no=rr.rec_no,recorder=rec,rate=int(g.sample_rate_hz.iloc[0]),
                  rows=len(g),first=g.t.min(),last=g.t.max(),seconds_ne60=int((g.dur!=60).sum()),
                  seconds_lt55=int((g.dur<55).sum()), non_minres=int((g.file_kind!="MinRes").sum()),
                  qc_finite=int(g.qc_25band_finite.sum()), negative_or_extreme_rows=int((~ok_values).sum()),
                  missing=int((~finite).sum()), low_spread=int((~g.qc_25band_spread_ge6).sum()),
                  duplicates=int(g.t.duplicated(keep=False).sum()), gaps_gt60=int((g.t.diff().dt.total_seconds()>60).sum()),
                  qc_minutes=int(qc.sum()), max_run=int(lengths.max()), runs=len(lengths),
                  complete_15=int((lengths//15).sum()), usable_windows=0 if m is None else len(m),
                  **{"ship_"+k:v for k,v in quant.items()}))
        print(f"{sid:02d} {NAMES[sid]:16s} {len(frame):,} records audited", flush=True)
        del frame, g, x, minutes
    meta = pd.concat(metas,ignore_index=True)
    order = meta.sort_values(["site","start","rec_no"],kind="stable").index.to_numpy()
    meta = assign_blocks(meta.loc[order].reset_index(drop=True))
    assert meta.wid.is_unique
    array = np.concatenate(arrays)[order]
    np.save(CACHE / "observations.npy",array)
    meta.to_parquet(CACHE / "windows.parquet",index=False)
    pd.DataFrame(bands).to_csv(OUT / "band_coverage.csv",index=False)
    audit = pd.DataFrame(audits)
    audit.to_csv(OUT / "recorder_audit.csv",index=False)
    assert len(audit)==len(recs) and audit.rows.sum()==1715779
    pd.concat(hourlies,ignore_index=True).to_parquet(OUT / "recorder_date_hour.parquet",index=False)
    pd.concat(daily,ignore_index=True).to_csv(OUT / "recorder_day.csv",index=False)
    pd.concat(profiles,ignore_index=True).to_csv(OUT / "recorder_profiles.csv",index=False)
    split = meta.groupby(["site","part"]).agg(n=("wid","size"),first=("start","min"),
                 last=("last_observed","max"),n_min=("n_min","sum")).reset_index()
    split.to_csv(OUT / "split_manifest.csv",index=False)
    print(split.pivot(index="site",columns="part",values="n"))
    print(f"{audit.qc_minutes.sum():,} QC minutes, {len(meta):,} non-overlapping windows, {audit.complete_15.sum():,} complete")
    save_json(OUT / "sa_summary.json",dict(n=len(meta), n15=audit.complete_15.sum(),qc_minutes=audit.qc_minutes.sum(),
                 rows=audit.rows.sum(), recorders=audit.recorder.nunique(), station_rec_pairs=len(audit),
                 raw_missing=audit.missing.sum(),n_bands=len(bands)//len(SITES)))
    return meta

if __name__ == "__main__":
    with timed("sa_eda"):
        audit_acoustics()
    if "--inspect-test" in sys.argv:
        from test_io import inspect_layout
        inspect_layout()
