"""Independent checks against the SA recorder rows, without simulator or model imports."""
from common import *
import pyarrow.parquet as pq

def trace_recordings(meta, obs):
    """Index the original station exports by recorder and time. Check all 25 levels."""
    raw_bands = ["TOL_"+s for s in (
        "31.6 39.8 50.1 63.1 79.4 100 125.9 158.5 199.5 251.2 316.2 398.1 501.2 "
        "631 794.3 1000 1258.9 1584.9 1995.3 2511.9 3162.3 3981.1 5011.9 6309.6 7943.3"
    ).split()]
    assert raw_bands==BANDS
    sources=pd.read_csv(RAW/"recorders.csv")
    site_counts=[]
    checked=np.zeros(len(meta),bool)
    for path in sorted((RAW/"acoustics").glob("*.parquet")):
        site=int(path.name[:2])
        frame=pq.read_table(path,columns=["t","site","recorder","dur","file_kind","src_file",
                                           "sample_rate_hz",*raw_bands]).to_pandas()
        here=meta[meta.site==site]
        assert frame.site.nunique()==1 and here.site_export.eq(frame.site.iloc[0]).all()
        for rec,g in here.groupby("rec_no"):
            rows=g.row.to_numpy()
            assert np.array_equal(rows,g.index) and not checked[rows].any()
            original=sources.iloc[int(rec)-1]
            assert original.site==frame.site.iloc[0] and g.recorder.eq(original.recorder).all()
            raw=frame.loc[frame.recorder.eq(original.recorder)]
            assert len(raw)==original.rows
            raw=raw.loc[~raw.t.duplicated(keep=False)].set_index("t")
            assert raw.index.is_unique
            length=int(g.n_min.iloc[0])
            assert g.n_min.eq(length).all() and length in (13,15)
            minute=g.start.to_numpy()[:,None]+np.arange(length)*np.timedelta64(1,"m")
            assert (minute[:,-1]==g.last_observed.to_numpy()).all()
            assert np.all(minute[1:,0]>minute[:-1,-1])
            idx=raw.index.get_indexer(minute.ravel())
            assert (idx>=0).all()
            assert raw.dur.to_numpy()[idx].min()==raw.dur.to_numpy()[idx].max()==60
            assert raw.file_kind.iloc[idx].eq("MinRes").all()
            assert np.array_equal(raw.sample_rate_hz.to_numpy()[idx],np.repeat(g.sample_rate_hz.to_numpy(),length))
            for k,field in ((0,"source_start"),(-1,"source_end")):
                assert np.array_equal(raw.src_file.to_numpy()[idx.reshape(-1,length)[:,k]],g[field].to_numpy())
            values=raw[raw_bands].to_numpy(dtype=np.float32)
            linear=idx.reshape(-1,length)
            for i in range(0,len(g),1024):
                ix=rows[i:i+1024]
                np.testing.assert_array_equal(obs[ix,:length],values[linear[i:i+1024]])
                assert np.isnan(obs[ix,length:]).all()
                assert np.array_equal(np.isfinite(obs[ix]).sum((1,2)),meta.valid_cells.to_numpy()[ix])
            checked[rows]=True
        site_counts.append(dict(site=site,window_count=len(here),minutes=int(here.n_min.sum()),
                                level_cells=int(here.valid_cells.sum())))
        print("Traced",site_counts[-1],flush=True)
    assert checked.all() and tuple(s["site"] for s in site_counts)==SITES
    return site_counts

def trace_duplicated_signals(meta,obs):
    """Compare full windows and individual 25-band rows across roles and stations."""
    digest=[hashlib.sha256(row).digest() for row in obs]
    dupe=pd.DataFrame(dict(signal=digest,part=meta.part,site=meta.site))
    dupe=dupe[dupe.duplicated("signal",keep=False)]
    repeated=dupe.groupby("signal",sort=False)[["part","site"]].nunique()
    details=meta.loc[dupe.index,["wid","part"]].to_dict(orient="records")
    # Each finite minute is one complete 100-byte record. This comparison is
    # exact at the storage precision and does not depend on a distance cutoff.
    assert obs.dtype==np.float32 and obs.flags.c_contiguous
    good=np.isfinite(obs).all(2)
    assert np.array_equal(good.sum(1),meta.n_min.to_numpy())
    rows=obs.view("V100").reshape(len(meta),15)[good]
    unique,group,counts=np.unique(rows,return_inverse=True,return_counts=True)
    ix=np.flatnonzero(counts[group]>1)
    w=np.repeat(np.arange(len(meta)),good.sum(1))[ix]
    subpart=meta.part.copy()
    for _,g in meta.loc[meta.part.eq("cal")].groupby("site"):
        split=g.start.iloc[len(g)//2]
        subpart.loc[g.index]=np.select([g.start>=split,g.start+pd.Timedelta(minutes=75)<=split],
                                        ["conformal","tune"],default="inner_gap")
    by_minute=pd.DataFrame(dict(key=group[ix],site=meta.site.to_numpy()[w],role=subpart.to_numpy()[w]))
    both=by_minute.groupby("key")[["site","role"]].nunique()
    result=dict(unique_signals=len(set(digest)),windows_in_duplicate_groups=len(dupe),
                repeated_signal_groups=len(repeated),groups_spanning_partitions=int((repeated.part>1).sum()),
                groups_spanning_stations=int((repeated.site>1).sum()),repeated_windows=details,
                unique_minutes=len(unique),minutes_in_duplicate_groups=len(ix),
                repeated_minute_groups=len(both),minute_groups_spanning_stations=int((both.site>1).sum()),
                minute_groups_spanning_roles=int((both.role>1).sum()))
    assert not any(result[k] for k in result if "_spanning_" in k),result
    return result

def invert_labels(meta,obs,part,broader=False):
    """Recover shares as 1 - B/X on the saved support, independently of mixture generation."""
    folder=CACHE/"transfer_loso" if broader else CACHE
    design=folder/f"{part}_design.parquet"
    data=folder/(part+".npy" if broader else part+"_mix.npy")
    info=pd.read_parquet(design)
    mixed=np.load(data,mmap_mode="r")
    assert mixed.dtype==np.float32 and mixed.shape==(len(info),15,25)
    assert info.part.eq(part).all() and info.example.is_unique
    assert np.array_equal(info.wid.to_numpy(),meta.wid.to_numpy()[info.bg])
    roles=["bg","source_row"]+(["transfer_source"] if broader else [])
    ids=np.unique(info[roles].to_numpy())
    assert ids.min()>=-1 and ids.max()<len(meta)
    assert meta.part.iloc[ids[ids>=0]].eq(part).all()
    counts=info.fs_mask.map({0:25,12000:23,8000:21}).to_numpy()
    assert np.isfinite(counts).all()
    errs=[]
    bounds=[]
    for j in range(0,len(info),512):
        seg=slice(j,j+512)
        d=info.iloc[seg]
        index=d.bg.to_numpy()
        v=mixed[seg]
        x=v.astype(np.float64)
        b=obs[index].astype(np.float64)
        ok=np.isfinite(x)
        nz=ok.any(2)
        assert np.array_equal(nz.sum(1)+d.missing_min.to_numpy(),meta.n_min.to_numpy()[index])
        assert np.array_equal(ok.sum((1,2)),d.n_valid.to_numpy())
        support=np.isfinite(b)&nz[:,:,None]&(np.arange(25)<counts[seg,None,None])
        assert np.array_equal(support,ok)
        assert np.isnan(x[~ok]).all() and (x[ok]>=b[ok]).all()
        y=d.y.to_numpy()
        assert (y>=0).all() and (y<1).all()
        null=ok&(y==0)[:,None,None]
        np.testing.assert_array_equal(b[null],x[null])
        peak=np.nanmax(x,(1,2),keepdims=True)
        def power_sum(levels_db):
            shifted=np.where(ok,levels_db-peak,-np.inf)
            return np.exp(shifted*(np.log(10.)/10)).sum(axis=(1,2))
        recovered=1.-power_sum(b)/power_sum(x)
        # A stored level can round by at most half of its float32 spacing. The
        # largest resulting factor bounds the error of the positive linear sum.
        half=np.max(np.abs(np.spacing(np.where(ok,v,np.float32(0)))),(1,2)).astype(np.float64)/2.
        bound=(1-y)*np.expm1(half*(np.log(10.)/10))+2.e-12
        error=np.abs(y-recovered)
        assert np.all(error<=bound),(part,j,error.max(),(error-bound).max())
        errs.append(error)
        bounds.append(bound)
    delta,limit=np.concatenate(errs),np.concatenate(bounds)
    return dict(model="broader" if broader else "primary",part=part,examples=len(info),
        no_addition=int(info.y.eq(0).sum()),valid_cells=int(info.n_valid.sum()),
        mean_abs_error=delta.mean(),max_abs_error=delta.max(),max_rounding_bound=limit.max(),
        violations=int(np.sum(delta>limit)),sha256_design=file_sha(design),sha256_levels=file_sha(data))

def audit():
    meta,obs=read_windows()
    stations=trace_recordings(meta,obs)
    copies=trace_duplicated_signals(meta,obs)
    print("Signal identity",copies,flush=True)
    cases=[]
    for broader,parts in [(False,("fit","cal","late")),(True,("fit","cal"))]:
        for part in parts:
            r=invert_labels(meta,obs,part,broader)
            cases.append(r)
            print(r["model"],part,r["examples"],"max absolute share error",r["max_abs_error"],flush=True)
    out=dict(stations=stations,minutes=sum(d["minutes"] for d in stations),
             level_cells=sum(d["level_cells"] for d in stations),observed_windows=len(meta),
             identity=copies,checks=cases,stored_mixtures=sum(d["examples"] for d in cases),
             max_abs_error=max(x["max_abs_error"] for x in cases),violations=sum(x["violations"] for x in cases),
             method="Re-index original recorder timestamps, compare 25 float32 band levels, invert 1 - B/X only over observed cells. Each tolerance follows the local float32 dB spacing.")
    save_json(OUT/"lineage_audit.json",out)
    return out

if __name__=="__main__":
    audit()
