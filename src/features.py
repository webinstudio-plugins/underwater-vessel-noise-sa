"""Deterministic acoustic features. All reductions are confined to a single 15 x 25 window."""
from common import *
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

QFLOOR = (0.,.1,.2,.5,.9,1.)
SLICES = {"all":slice(None),"rumble":slice(0,3),"ship":SHIP,"mach":slice(6,12),
          "mid":slice(10,17),"high":slice(17,25)}
TGRID = np.arange(15, dtype=float)
LOGF = np.log2(FREQ/100.)
CPA_CENTRES = np.repeat(np.arange(-3.,18.),5)
CPA_WIDTHS = np.tile([.6,1.25,2.5,5.,10.],21)
CPA = 1/(1+((TGRID[None,:]-CPA_CENTRES[:,None])/CPA_WIDTHS[:,None])**2)

def div(a,b):
    return np.divide(a,np.maximum(b,EPS))

def order_stats(values, valid, probs=QFLOOR):
    """Linear quantiles over axis 1. Unsupported slices return 0 and carry zero weight."""
    n = valid.sum(axis=1)
    s = np.sort(np.where(valid,values,np.inf),axis=1)
    s = np.where(np.isfinite(s),s,0.)
    out = []
    for q in probs:
        j = q*np.maximum(n-1,0)
        k = np.floor(j).astype(int)
        a = np.take_along_axis(s,k[:,None],axis=1).squeeze(1)
        b = np.take_along_axis(s,np.ceil(j).astype(int)[:,None],axis=1).squeeze(1)
        out.append(a + (b-a)*(j-k))
    return out

def masked_mean(a, ok):
    return div(np.sum(a*ok,axis=1),ok.sum(axis=1))

def centred(a, ok):
    return (a-masked_mean(a,ok)[:,None])*ok

def cosine(a,b):
    return div(np.sum(a*b,axis=1),np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1)))

def spread(a, ok):
    return np.sqrt(masked_mean(centred(a,ok)**2,ok))

def smooth_baseline(e, ok):
    """Seven-slot lower envelope, Gaussian smoothing, then a multi-band support weight."""
    low = minimum_filter1d(np.where(ok,e,np.inf),size=7,axis=1,mode="nearest")
    good = np.isfinite(low)
    base = div(gaussian_filter1d(np.where(good,low,0.),1.45,axis=1,mode="nearest"),
               gaussian_filter1d(good.astype(float),1.45,axis=1,mode="nearest"))
    diff = np.maximum(e-base,0)*ok
    broadband = div(((e>base*1.50)&ok).sum(2),ok.sum(2))
    ratio = div(diff.sum(2),e.sum(2))
    score = div((diff.sum(2)*broadband).sum(1),e.sum((1,2)))
    return score, ratio, broadband

def rank1_separator(e, ok, initial, steps=10):
    """Non-negative fixed-intercept-shape NMF. Return both components in input energy units.

    The constant-in-time background b_f and rank-one excess u_t v_f are updated by
    masked coordinate least squares, with a band weight inverse to mean energy.
    Anchoring the lowest activation at zero fixes the otherwise arbitrary offset.
    """
    mean_e = masked_mean(e,ok)
    scale = np.sqrt(np.maximum(mean_e,EPS))[:,None,:]
    x = e/scale
    b = initial[:,None,:]/scale
    a = np.maximum(x-b,0.)
    v = np.sqrt(np.maximum(masked_mean(a*a,ok),0.))[:,None,:]
    valid_t = ok.any(2,keepdims=True)
    for _ in range(steps):
        u = np.maximum(0.,div(((x-b)*ok*v).sum(2,keepdims=True), (ok*v*v).sum(2,keepdims=True)))
        shift = np.where(valid_t,u,np.inf).min(1,keepdims=True)
        u = np.maximum(0.,u-shift)
        b = b+shift*v
        v = np.maximum(0.,div((u*(x-b)*ok).sum(1,keepdims=True),(u*u*ok).sum(1,keepdims=True)))
        b = np.maximum(0.,masked_mean(x-u*v,ok)[:,None,:])
    fit = u*v*scale*ok
    bg = b*scale*ok
    # Allocate observed energy according to the nonnegative reconstruction ratio.
    vessel = e*div(fit,fit+bg)
    return e-vessel, vessel, div(np.abs(e-fit-bg).sum((1,2)),e.sum((1,2))), u[:,:,0]

def cpa_match(series, present, e, ok):
    """Matched filter over a fixed template bank. Includes outside-window maxima."""
    y = centred(series,present)
    k = present.astype(float)
    norm2 = np.maximum(k@(CPA**2).T-div((k@CPA.T)**2,k.sum(1,keepdims=True)),EPS)
    cc = div(y@CPA.T,np.sqrt(norm2*(y*y).sum(1,keepdims=True)))
    chosen = cc.argmax(1)
    g = CPA[chosen,:,None]
    centred_g = g - masked_mean(g,ok)[:,None,:]
    v = np.maximum(0., div((centred_g*e).sum(1), (centred_g**2 * ok).sum(1)))
    b = np.maximum(0.,masked_mean(e-g*v[:,None,:],ok))
    pred = g*v[:,None,:]
    share = div((e*div(pred,b[:,None,:]+pred)).sum((1,2)),e.sum((1,2)))
    return cc.max(1), CPA_WIDTHS[chosen], np.abs(CPA_CENTRES[chosen]-7), share

def feature_block(db, components=False):
    """Return scale-free features for an independent batch. No fitted or dataset-level state."""
    db = np.asarray(db, dtype=np.float64)
    if db.ndim!=3 or db.shape[1:]!=(15,25):
        raise ValueError("Expected (windows,15,25)")
    ok = np.isfinite(db)
    if not ok.any((1,2)).all():
        raise ValueError("Window contains no observations")
    r = np.arange(len(db))
    visible_t, visible_f = ok.any(2), ok.any(1)
    top = np.where(ok,db,-np.inf).max((1,2),keepdims=True)
    z = np.where(ok,db-top,0.)
    e = np.where(ok,energy(z),0.)
    total = e.sum((1,2))
    weight = e.sum(1)/total[:,None]
    f = {"obs_fraction":ok.mean((1,2)),"n_time":visible_t.sum(1),"n_bands":visible_f.sum(1)}
    # Temporal lower quantiles in linear units, with each floor charged only for available cells.
    lower = order_stats(e,ok)
    for name,base in zip(["floor_min","floor_p10","floor_p20","floor_med"],lower[:4]):
        f[name] = np.clip(1.-(ok.sum(1)*base).sum(1)/total,0.,1.)
    f["smooth"], rat, broad = smooth_baseline(e,ok)
    f["smooth_ratio"] = masked_mean(rat,visible_t)
    f["smooth_max"] = rat.max(1)
    f["smooth_support"] = broad.max(1)
    f["smooth_average"] = masked_mean(broad,visible_t)
    bg, v, f["nmf_resid"], u = rank1_separator(e,ok,lower[1])
    f["nmf"] = v.sum((1,2))/total
    f["nmf_peak"] = div(u.max(1),u.sum(1))
    f["nmf_ship"] = div(v[:,:,SHIP].sum((1,2)),e[:,:,SHIP].sum((1,2)))
    f["nmf_high"] = div(v[:,:,17:].sum((1,2)),e[:,:,17:].sum((1,2)))
    f["nmf_overlap"] = cosine(bg.sum(1),v.sum(1))
    if components:
        return bg,v,top
    # Temporal morphology of integrated linear energy, per frequency region.
    traces, raw, bandpower, peakloc = {},{},{},{}
    for name, sl in SLICES.items():
        sub = e[:,:,sl]
        count = ok[:,:,sl].sum(2)
        vis = count>0
        # Equal-band-count equivalent only for trajectory features, never for target arithmetic.
        y = div(sub.sum(2),count)*count.max(1,keepdims=True)
        db_t = levels(y)*vis
        raw[name] = y
        l = centred(db_t,vis)
        traces[name] = l
        peak = peakloc[name] = y.argmax(1)
        bandpower[name] = y.sum(1)
        w = div(y,bandpower[name][:,None])
        tbar = (TGRID*w).sum(1)
        variance = ((TGRID-tbar[:,None])**2*w).sum(1)
        a,b,c,d,h,k = order_stats(y,vis)
        dif = np.diff(db_t,axis=1)
        adj = vis[:,1:] & vis[:,:-1]
        sec = adj[:,1:] & adj[:,:-1]
        sd = np.sqrt(masked_mean(l*l,vis))
        wdb = levels(masked_mean(y,vis))
        key = name + "_"
        vals = {"frac":sub.sum((1,2))/total,"range":levels(k)-levels(a),
            "crest":levels(k)-levels(d),"lower":levels(d)-levels(b),"tail":levels(k)-levels(h),
            "meanabove":wdb-levels(d),"meanfloor":wdb-levels(b),
            "p20":1.-div(c,masked_mean(y,vis)),"peakfrac":w.max(1),
            "peakedge":abs(peak-7),"tspread":np.sqrt(variance),"skew":abs(tbar-7.),
            "sd":sd, "kurt":div(masked_mean(l**4,vis),sd**4+1e-9),
            "rough":masked_mean(abs(dif),adj),"curve":masked_mean(abs(np.diff(dif,axis=1)),sec),
            "jagged":div(masked_mean(abs(dif),adj),sd+.02),
            "lag":cosine(l[:,1:]*adj,l[:,:-1]*adj),"sym":cosine(l,l[:,::-1]),
            "turn":masked_mean((dif[:,1:]*dif[:,:-1]<0).astype(float),sec),
            "maxstep":(abs(dif)*adj).max(1),
            "rms":np.sqrt(masked_mean(dif**2,adj)),
            "nun":div(v[:,:,sl].sum((1,2)),sub.sum((1,2)))}
        for key2,value in vals.items():
            f[key+key2] = np.where(vis.any(1),value,0.)
        if name in ("all","ship","high"):
            fit = cpa_match(y,vis,e,ok)
            for suffix,value in zip(["corr","tau","offset","share"],fit):
                f[key+"cpa_"+suffix] = np.where(vis.any(1),value,0.)
    for a,b in [("all","ship"),("ship","high"),("ship","mid"),("rumble","ship"),
                ("mach","mid"),("mid","high"),("rumble","high"),("ship","mach")]:
        key = a+"_"+b+"_"
        f[key+"corr"] = cosine(traces[a],traces[b])
        f[key+"cos"] = cosine(raw[a],raw[b])
        f[key+"time"] = abs(peakloc[a]-peakloc[b])
        f[key+"slope"] = levels(bandpower[a])-levels(bandpower[b])
        f[key+"shift"] = (traces[a]-traces[b])[r,peakloc[a]]
    # Per-band floor contrasts, spectral shape changes, and coherence.
    zc = centred(z,ok)
    zsd = np.sqrt(masked_mean(zc**2,ok))
    zmin,z10,z20,zmed,z90,zmax = [levels(y) for y in lower]
    mean_db = levels(masked_mean(e,ok))
    spec = mean_db-masked_mean(mean_db,visible_f)[:,None]
    diff = np.diff(z,axis=1)
    pairs = ok[:,1:]&ok[:,:-1]
    rough = masked_mean(abs(diff),pairs)
    corr = cosine(zc,traces["all"][:,:,None]*ok)
    unit = div(zc,zsd[:,None,:]+.02)
    resp = div(unit.sum(2),ok.sum(2))
    f["coh_max"] = resp.max(1)
    f["coh_spread"] = spread(resp,visible_t)
    f["coh_peak"] = resp[r,peakloc["all"]]
    f["coh_nbands"] = div(((zc>3)&ok).sum(2),ok.sum(2)).max(1)
    for suffix,value in zip(["corr","tau","offset","share"],cpa_match(resp,visible_t,e,ok)):
        f["coh_cpa_"+suffix] = value
    atpeak = zc[r,peakloc["all"]]
    bfloor = 1.-div(lower[1],masked_mean(e,ok))
    series = {"peakfloor":zmax-z10,"steadiness":z90-z10,"bandshare":weight,
              "tilt":spec, "dbvar":zsd, "rough":rough, "coh":corr,
              "atpeak":atpeak,"meanabove":mean_db-zmed,"bandfloor":bfloor,
              "roughrel":div(rough,zsd+.05), "upper":zmax-zmed}
    # Aggregate all bands with explicit support, octave scale and energy weighting.
    freq_c = centred(np.broadcast_to(LOGF,visible_f.shape),visible_f)
    for key,x1 in series.items():
        x1 = x1*visible_f
        f["band_"+key+"_w"] = (weight*x1).sum(1)
        f["band_"+key+"_mean"] = masked_mean(x1,visible_f)
        f["band_"+key+"_sd"] = spread(x1,visible_f)
        f["band_"+key+"_max"] = x1.max(1)
        f["band_"+key+"_slope"] = div((freq_c*x1).sum(1),(freq_c**2).sum(1))
        for label,sl in [("lo",slice(None,10)),("hi",slice(15,None))]:
            f["band_"+key+"_"+label] = masked_mean(x1[:,sl],visible_f[:,sl])
        if key in ("peakfloor","tilt","rough","coh"):
            for j in range(25):
                f[f"{key}_b{j:02d}"] = x1[:,j]
    # Neighbouring-band agreement, weighted energy concentration and smoothness.
    f["spectral_entropy"] = -(weight*np.log(np.maximum(weight,EPS))).sum(1)
    f["spectral_center"] = (weight*LOGF).sum(1)
    f["spectral_mass"] = (weight**2).sum(1)
    f["spectral_change"] = cosine(lower[1],weight)
    for lag in [1,3,6]:
        co = cosine(zc[:,:,lag:],zc[:,:,:-lag])
        pairf = visible_f[:,lag:] & visible_f[:,:-lag]
        f[f"neighbour_{lag}"] = masked_mean(co,pairf)
        f[f"neighbour_sd_{lag}"] = spread(co,pairf)
        f[f"spectrum_{lag}"] = masked_mean(abs(spec[:,lag:]-spec[:,:-lag]),pairf)
    for label,matrix in [("pow",e),("db",zc),("coh",unit),("ex",np.maximum(e-lower[1][:,None,:],0.))]:
        s2 = np.linalg.svd(matrix,compute_uv=False)**2
        frac = div(s2,s2.sum(1,keepdims=True))
        f["svd_"+label+"_1"] = frac[:,0]
        f["svd_"+label+"_2"] = frac[:,1]
        f["svd_"+label+"_4plus"] = frac[:,3:].sum(1)
    frame = pd.DataFrame(f,dtype=np.float32)
    if not np.isfinite(frame.to_numpy()).all():
        raise ArithmeticError("Nonfinite features")
    return frame

def acoustic_features(z, batch=384):
    return pd.concat([feature_block(z[i:i+batch]) for i in range(0,len(z),batch)],ignore_index=True)

def cache_features(parts=("fit","cal","late","natural")):
    for part in parts:
        z = np.load(CACHE / ("observations.npy" if part=="natural" else f"{part}_mix.npy"), mmap_mode="r")
        frame = acoustic_features(z)
        print(part,frame.shape,"scale-free features",flush=True)
        frame.to_parquet(CACHE / f"{part}_features.parquet",index=False)
        del frame

if __name__ == "__main__":
    with timed("feature_extraction"):
        cache_features()
