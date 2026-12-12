"""Interpret the frozen network in units of total energy, on held-out SA data only."""
from common import *
from train_and_eval import load_bundle, model_path, predict_bundle
from mask_net import mask_predict
from features import acoustic_features
from real_evidence import cluster_means

# Non-overlapping sets of centre frequencies, covering all 25 inputs.
AUDIT_REGIONS = {"31.6–39.8":slice(0,2), "50.1–158.5":slice(2,8),
                 "199.5–794.3":slice(8,15), "1000–7943.3":slice(15,25)}

def band_allocations(model, x, background=None):
    """Each region contributes a fraction of observed total energy, not a class probability."""
    a,_,u = mask_predict(model,x,return_masks=True)
    b,_,v = mask_predict(model,x[:,::-1,:],return_masks=True)
    observed = np.nansum(energy(x),axis=1)
    total = observed.sum(1,keepdims=True)
    share = .5*(u.astype(float)+v.astype(float))*observed/total
    np.testing.assert_allclose(share.sum(1),.5*(a+b),atol=3.e-6,rtol=1.e-5)
    allocation = {"observed":observed/total,"network":share}
    if background is not None:
        assert np.isfinite(background[np.isfinite(x)]).all()
        bg = np.sum(np.where(np.isfinite(x),energy(background),0.),axis=1)
        allocation["known"] = np.maximum(observed-bg,0.)/total
    parts = {f"{src}_{j}":values[:,sl].sum(1) for j,sl in enumerate(AUDIT_REGIONS.values())
             for src,values in allocation.items()}
    return pd.DataFrame(parts)

def rotate_support(x, group):
    """Half-cycle shift within valid times. Keep masks, band energies and marginal levels."""
    out = x.copy()
    for i,z in enumerate(x):
        ok = np.isfinite(z[:,group])
        active = np.flatnonzero(ok.any(1))
        if len(active):
            assert (ok[active]==ok[active[0]]).all()
            out[i,active,group] = z[np.roll(active,len(active)//2),group]
    np.testing.assert_array_equal(np.isfinite(x),np.isfinite(out))
    np.testing.assert_allclose(np.nansum(energy(x),1),np.nansum(energy(out),1),rtol=1e-12)
    return out

def audit_acoustic_dependence():
    """Post-fit check of per-band estimates and synchrony on held-out sites and periods."""
    cv = pd.read_parquet(OUT/"loso_oof.parquet")
    natural = pd.read_parquet(OUT/"natural_oof.parquet")
    pairs = pd.read_csv(OUT/"withheld_band_pairs.csv")
    events = set(pairs.event)|set(pairs.control)
    design = pd.read_parquet(CACHE/"late_design.parquet")
    mix = np.load(CACHE/"late_mix.npy",mmap_mode="r")
    meta,obs = read_windows()
    assert cv.example.equals(design.example) and natural.wid.equals(meta.wid)
    bands, contrasted, shifts = [],[],[]
    for s,g in cv.groupby("site",sort=True):
        path = model_path(s)
        assert file_sha(path)==read_json(OUT/f"fold_{s:02d}.json")["sha256"]
        model = load_bundle(path)
        assert model["held_site"]==s
        x = mix[g.index]
        alloc = band_allocations(model["mask"],x,obs[g.bg.to_numpy()])
        np.testing.assert_allclose(alloc.filter(like="network_").sum(axis=1),g.net,atol=4e-6)
        np.testing.assert_allclose(alloc.filter(like="known_").sum(axis=1),g.y,atol=5e-6)
        alloc["site"],alloc["example"] = s,g.example.to_numpy()
        bands.append(alloc)
        sel = natural[(natural.site==s)&natural.row.isin(events)]
        if len(sel):
            est = band_allocations(model["mask"],obs[sel.row.to_numpy()])
            np.testing.assert_allclose(est.filter(like="network_").sum(axis=1),sel.net,atol=4e-6)
            est["row"] = sel.row.to_numpy()
            contrasted.append(est)
        # Both interventions move a peak and share a wrap point. Only the partial
        # rotation breaks alignment with the rest of the spectrum.
        dist = g[["site","example","y","pred"]].copy()
        for key,group in [("rotate_all",slice(None)),("rotate_ship",SHIP)]:
            view = rotate_support(x,group)
            r = predict_bundle(model,acoustic_features(view),view,intervals=False)
            dist[key] = r.pred.to_numpy()
        shifts.append(dist)
        del model
    frames = pd.concat(bands,ignore_index=True)
    assert frames.example.equals(cv.example)
    controls = pd.concat(contrasted,ignore_index=True).set_index("row",verify_integrity=True)
    assert set(controls.index)==events
    rows = []
    for j,name in enumerate(AUDIT_REGIONS):
        p,y,observed = (frames[f"{k}_{j}"] for k in ("network","known","observed"))
        col = f"network_{j}"
        event = controls.loc[pairs.event,col].to_numpy()
        quiet = controls.loc[pairs.control,col].to_numpy()
        m,lo,hi,days = cluster_means(pairs.assign(change=event-quiet),["change"],["site","day"],651+j)
        rows.append(dict(hz=name,n=len(p),observed=observed.mean(),known=y.mean(),network=p.mean(),
                         mae=(p-y).abs().mean(),rmse=np.sqrt(np.mean((p-y)**2)),bias=(p-y).mean(),
                         pairs=len(pairs),pair_days=days,real_event=event.mean(),real_quiet=quiet.mean(),
                         difference=m[0],low=lo[0],high=hi[0]))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"band_allocations.csv",index=False)
    frames.to_parquet(OUT/"controlled_band_allocations.parquet",index=False)
    d = pd.concat(shifts,ignore_index=True)
    assert d.example.equals(cv.example)
    result = []
    for sid,g in [(0,d),*d.groupby("site")]:
        for kind in ("pred","rotate_all","rotate_ship"):
            measure = g[kind]
            result.append(dict(site=sid,condition=kind,n=len(g),rmse=np.sqrt(np.mean((measure-g.y)**2)),
                      mean_change=(measure-g.pred).mean(),mean_abs_change=(measure-g.pred).abs().mean()))
    rotation = pd.DataFrame(result)
    rotation.to_csv(OUT/"synchrony_checks.csv",index=False)
    print(tab.round(5).to_string(index=False))
    print(rotation[rotation.site==0].round(5).to_string(index=False))
    return tab,rotation

if __name__=="__main__":
    with timed("spectral_audit"):
        audit_acoustic_dependence()
