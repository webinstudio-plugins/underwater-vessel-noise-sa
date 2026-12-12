"""Controlled, masked energy additions from the released SA archive and a seeded acoustic model."""
from common import *
from scipy.ndimage import gaussian_filter1d

# Stream keys are fixed in advance. A changed training size never changes a validation draw.
PART_KEY = {"fit":11, "cal":22, "late":33, "gap":44}
SIZES = {"fit":8000, "cal":1000, "late":1200}
MINS = np.arange(15, dtype=float)
OCT = np.log2(FREQ/100.)

def find_passages(meta, obs):
    """Screen port transients, never declaring a vessel label. Reserve donors within each split."""
    events = []
    for (sid, part), g in meta.loc[meta.site.isin(PORTS) & (meta.part!="gap")].groupby(["site","part"]):
        # A prominence screen in the shipping band, temporal support and multi-band agreement.
        for j in range(0,len(g),2048):
            ind = g.index[j:j+2048].to_numpy()
            z = obs[ind].astype(float)
            ship = levels(energy(z[:,:,SHIP]).sum(2))
            t = ship.argmax(1)
            peak = ship.max(1)
            left, right = (np.median(ship[:,s],1) for s in (slice(0,3),slice(-3,None)))
            prom = peak-np.maximum(left,right)
            support = np.maximum(ship[np.arange(len(t)),np.maximum(t-1,0)],
                                 ship[np.arange(len(t)),np.minimum(t+1,14)])
            edge = np.median(np.concatenate((z[:,:3,:11],z[:,-3:,:11]),axis=1),axis=1)
            rise = z[np.arange(len(t)),t,:11] - edge
            count = (rise>3).sum(1)
            ok = ((t>=3)&(t<=11)&(prom>=6)&(np.abs(left-right)<6)&
                  (count>=6)&(peak-support<5)&(prom<38)&np.isfinite(z).all((1,2)))
            screened = meta.loc[ind[ok],["wid","row","site","recorder","start","part"]].copy()
            screened["prominence_db"] = prom[ok]
            screened["coincident_bands"] = count[ok]
            screened["peak_min"] = t[ok]+1
            events.append(screened)
    catalog = pd.concat(events,ignore_index=True)
    catalog["donor"] = False
    for (s,p), g in catalog.groupby(["site","part"]):
        n = min(400, max(1,math.ceil(len(g)/3)))
        chosen = rng_for(18,s,PART_KEY[p]).choice(g.index.to_numpy(),n,replace=False)
        catalog.loc[chosen,"donor"] = True
    catalog.to_csv(OUT / "port_candidates.csv",index=False)
    assert catalog[catalog.donor].groupby("part").site.nunique().min()==3
    print(catalog.groupby(["site","part"]).donor.agg(["sum","size"]),flush=True)
    return catalog[catalog.donor].reset_index(drop=True)

def excess_templates(obs, donors):
    """A positive excess over a log-linear flank interpolation. Residual sound can remain."""
    z = obs[donors.row.to_numpy()].astype(float)
    first, last = np.median(z[:,:3],1), np.median(z[:,-3:],1)
    u = np.clip((MINS-1.)/12.,0,1)[None,:,None]
    floor = energy((1-u)*first[:,None,:]+u*last[:,None,:])
    excess = np.maximum(energy(z)-floor,0.)
    excess = gaussian_filter1d(excess,.65,axis=1,mode="nearest")
    # Low-level residual ambience, as a reference recording need not be vessel-only.
    excess += .02 * floor
    return excess / excess.sum((1,2),keepdims=True)

def tint(rng,n):
    tilt = rng.uniform(-2.3,2.3,(n,1)) * (OCT[None,:]-1.)
    slow = gaussian_filter1d(rng.normal(size=(n,25)),1.75,axis=1)
    return tilt + slow*rng.uniform(1,6,(n,1))

def timewarp_empirical(rng, bank):
    n = len(bank)
    reverse = rng.random(n)<.5
    centre = np.argmax(bank[:,:,SHIP].sum(2),axis=1)
    speed = np.exp(rng.uniform(np.log(.58),np.log(1.6),n))
    warped = centre[:,None]+np.where(reverse,-1.,1.)[:,None]*speed[:,None]*(MINS[None,:]-rng.uniform(-2,16,(n,1)))
    u = np.clip(warped,0,14)
    lo, hi = np.floor(u).astype(int), np.ceil(u).astype(int)
    frac = (u-lo)[:,:,None]
    rows = np.arange(n)[:,None]
    v = bank[rows,lo]*(1-frac)+bank[rows,hi]*frac
    outside = np.abs(warped-u)
    v *= (1+(outside/3.)**2)[:,:,None]**(-.85)
    v *= energy(tint(rng,n))[:,None,:]
    return v/v.sum((1,2),keepdims=True)

def ship_spectrum(rng, n):
    """Broadband propeller shoulder plus low machinery lines on third-octave support."""
    small = rng.random((n,1)) < .32
    knee = np.where(small,rng.uniform(120,1300,(n,1)),rng.uniform(42,270,(n,1)))
    x = np.log2(FREQ[None,:]/knee)
    db = -np.maximum(-x,0)*rng.uniform(.7,6,(n,1))-np.maximum(x,0)*rng.uniform(.4,5.8,(n,1))
    # A second broad lobe represents cavitation extending into the kilohertz bands.
    hump = rng.uniform(300,4200,(n,1))
    broad = -rng.uniform(1,16,(n,1))-2.5*(np.log2(FREQ[None,:]/hump)/rng.uniform(.7,2.1,(n,1)))**2
    s = energy(db) + energy(broad)
    blade = np.exp(rng.uniform(np.log(18),np.log(115),(n,1)))
    for harmonic in (1,2,3,4):
        centre = blade*harmonic
        width = rng.uniform(.11,.31,(n,1))
        line = np.exp(-.5*(np.log2(FREQ[None,:]/centre)/width)**2)
        weight = energy(rng.uniform(-4,12,(n,1)) - 2.*np.log2(harmonic))
        s += weight*line*(centre<=251.2)*(rng.random((n,1))<.77)
    spectrum = s * energy(tint(rng,n)+rng.normal(0,1.2,(n,25)))
    return spectrum/spectrum.sum(1,keepdims=True)

def cpa_component(rng, n, flat=None):
    """Single passage with motion, smooth modulation and a band-averaged surface reflection."""
    if flat is None:
        flat = np.zeros(n,dtype=bool)
    t0 = rng.uniform(0,14,n)
    centred = rng.random(n)<.30
    t0[centred] = rng.uniform(5,9,centred.sum())
    edge = rng.random(n)<.23
    t0[edge] = np.where(rng.random(edge.sum())<.5, -1.,1.)*rng.uniform(7,13,edge.sum())+7.
    tau = np.exp(rng.uniform(np.log(.55),np.log(7.5),n))
    tau[flat] = rng.uniform(13.,48.,flat.sum())
    p = rng.uniform(.62,1.55,n)
    # Energy at closest point of approach (CPA) is proportional to (1 + u^2)^(-p).
    u = (MINS[None,:]-t0[:,None])/tau[:,None]
    distance = np.sqrt(1+u**2)
    g = (1+u**2)**(-p[:,None])
    # An unresolved reference bed can be present at all minutes.
    bed = rng.beta(1.2,5.,(n,1))*rng.uniform(0.,.65,(n,1))
    g = g/g.max(1,keepdims=True)+bed
    spectrum = ship_spectrum(rng,n)
    # Reflection phase 2*pi*f*delta_t with delta_t ~ 2*z_source*z_receiver/(c*r).
    # The sinc averages cos(phase) over a finite-width band. Relative power stays positive.
    delay0 = np.exp(rng.uniform(np.log(1e-5),np.log(.004),(n,1)))
    delay = delay0/distance
    phase = delay[:,:,None]*FREQ
    reflect = rng.uniform(0,.88,(n,1,1))
    bw = 10**.05-10**(-.05)
    mirror = 1+reflect**2-2*reflect*np.cos(2*np.pi*phase)*np.sinc(phase*bw)
    shadow = gaussian_filter1d(rng.normal(size=(n,15,4)),1.15,axis=1)
    drift = shadow[:,:,0,None]+shadow[:,:,1,None]*OCT/4.
    drift += shadow[:,:,2,None]*np.sin(OCT*1.4)+shadow[:,:,3,None]*np.cos(OCT*1.4)
    jitter = gaussian_filter1d(rng.normal(size=(n,15,25)),.65,axis=2)
    extra = rng.uniform(.15,2.1,(n,1,1))*drift + rng.uniform(.12,1.85,(n,1,1))*jitter
    extra[flat] *= .20
    # Blend the surface response toward its time average in the slow regime.
    mirror[flat] = .90*mirror[flat].mean(1,keepdims=True) + .10*mirror[flat]
    v = g[:,:,None]*spectrum[:,None,:]*mirror*energy(extra)
    return v/v.sum((1,2),keepdims=True), t0, tau, p

def planned_shares(rng, n):
    # Design prior, fixed before evaluation. No priors are read from the challenge CSV.
    k = np.array([.30,.12,.50])*n
    a,b,c = np.floor(k).astype(int)
    shares = np.r_[np.zeros(a),rng.uniform(.003,.05,b),rng.beta(1.2,2.2,c),
                   rng.uniform(.70,.997,n-a-b-c)]
    rng.shuffle(shares)
    return shares

def mask_background(rng, z):
    """Instrument and missing-minute stress, independent of the assigned share."""
    z = z.astype(float,copy=True)
    n = len(z)
    fs = rng.choice([0,12000,8000], size=n, p=[.70,.20,.10])
    miss = (FREQ[None,:]*10**.05 > fs[:,None]/2) & (fs[:,None] > 0)
    z = np.where(miss[:,None,:], np.nan, z)
    # Missing records can occur anywhere. No test-derived frequency or pattern dictionary.
    n_drop = rng.choice([0,1,2],n,p=[.60,.30,.10])
    u = rng.random((n,15))
    u[~np.isfinite(z).any(2)] = 2.
    holes = np.argsort(np.argsort(u,axis=1),axis=1) < n_drop[:,None]
    z[holes] = np.nan
    return z, fs, n_drop

def add_reference(background_db, reference, share):
    """Exact energy accounting on the intersection with the observed mask, including y=0."""
    s = np.asarray(share,dtype=float).reshape(-1,1,1)
    if np.any((s<0)|(s>=1)) or not np.all(np.isfinite(s)):
        raise ValueError("A finite measured background requires 0 <= share < 1")
    good = np.isfinite(background_db)
    b = np.where(good,energy(background_db),0.)
    v = np.where(good,reference,0.)
    bv = b.sum((1,2),keepdims=True)
    vv = v.sum((1,2),keepdims=True)
    assert (bv>0).all() and (vv>0).all() and (v>=0).all()
    v = v * ((s/(1-s))*bv/vv)
    x = b+v
    y = v.sum((1,2))/x.sum((1,2))
    assert np.max(np.abs(y-s.ravel()))<2.e-12
    return np.where(good,levels(x),np.nan), y, b, v

def draw_design(meta, donors, site, part, size, key=0):
    """No evaluation source is reused outside its partition. Port validation is strictly local."""
    rng = rng_for(23,site,PART_KEY[part],key)
    g = meta[(meta.site==site)&(meta.part==part)&~meta.row.isin(donors.row)]
    choices = g.row.to_numpy()
    rows = np.concatenate([rng.permutation(choices) for _ in range(math.ceil(size/len(g)))])[:size]
    shares = planned_shares(rng,size)
    kind = rng.choice(["cpa","double","flat"],size,p=[.71,.16,.13]).astype("U12")
    real = rng.random(size)<.26
    d = donors[donors.part==part]
    if part=="late":
        # Donors from a second station never enter a held-site validation example.
        d = d[d.site==site]
    if not len(d):
        real[:] = False
    kind[real] = "port"
    kind[shares==0] = "none"
    donor_id = np.full(size,-1,dtype=int)
    if len(d):
        ds = rng.choice(np.unique(d.site),size=size)
        for s in np.unique(d.site):
            mask = (ds==s)&(kind=="port")
            donor_id[mask] = rng.choice(d.index[d.site==s],size=mask.sum())
    return pd.DataFrame({"site":site,"part":part,"bg":rows,"assigned":shares,
                          "kind":kind,"donor":donor_id,"draw":np.arange(size)})

def simulate_block(design, obs, bank, donors, rng):
    n = len(design)
    b, fs, holes = mask_background(rng,obs[design.bg.to_numpy()])
    v, t0, tau, exponent = cpa_component(rng,n,(design.kind=="flat").to_numpy())
    twice = (design.kind=="double").to_numpy()
    if twice.any():
        v2, *_ = cpa_component(rng,twice.sum())
        r = rng.uniform(.2,.8,(twice.sum(),1,1))
        v[twice] = v[twice]*r + v2*(1.-r)
    real = (design.kind=="port").to_numpy()
    if real.any():
        v[real] = timewarp_empirical(rng,bank[design.donor.to_numpy()[real]])
    x,y,bg,vessel = add_reference(b,v,design.assigned.to_numpy())
    info = design.drop(columns="assigned").copy()
    info["y"] = y
    info["source_site"] = np.where(real,donors.site.to_numpy()[info.donor.to_numpy()],0)
    info["source_row"] = np.where(real,donors.row.to_numpy()[info.donor.to_numpy()],-1)
    info["fs_mask"] = fs
    info["missing_min"] = holes
    info["n_valid"] = np.isfinite(x).sum((1,2))
    for name,value in [("t0",t0),("tau",tau),("p",exponent)]:
        info[name] = np.where(real|(y==0),np.nan,value)
    trajectory = levels(bg.sum(2))
    trajectory[bg.sum(2)==0] = np.nan
    info["bg_range_db"] = np.nanmax(trajectory,1)-np.nanmin(trajectory,1)
    info["bg_sd_db"] = np.nanstd(trajectory,1)
    return x, info, (bg,vessel)

def build_mixtures(sizes=None):
    if sizes is None:
        sizes = SIZES
    meta, obs = read_windows()
    donors = find_passages(meta,obs)
    bank = excess_templates(obs,donors)
    donors.to_parquet(CACHE / "donors.parquet",index=False)
    np.save(CACHE / "bank.npy",bank)
    for part,n in sizes.items():
        info_all = []
        # Only simulated mixtures and their provenance are cached. No labels are supplied.
        buf = np.lib.format.open_memmap(CACHE / f"{part}_mix.npy",mode="w+",dtype="float32",
                                        shape=(n*len(SITES),15,25))
        cursor = 0
        for sid in SITES:
            design = draw_design(meta, donors, sid, part, n)
            rng = rng_for(160,sid,PART_KEY[part])
            for i in range(0,n,512):
                z, log, _ = simulate_block(design.iloc[i:i+512],obs,bank,donors,rng)
                buf[cursor:cursor+len(log)] = z
                cursor += len(log)
                info_all.append(log)
        buf.flush()
        del buf
        df = pd.concat(info_all,ignore_index=True)
        assert not df.bg.isin(donors.row).any()
        assert (meta.part.to_numpy()[df.bg]==part).all()
        has = df.source_row>=0
        assert (meta.part.to_numpy()[df.source_row[has]]==part).all()
        if part=="late":
            assert (df.site[has]==df.source_site[has]).all()
        df["wid"] = meta.wid.to_numpy()[df.bg]
        df["source_wid"] = np.where(has,meta.wid.to_numpy()[df.source_row],"")
        df["example"] = part+"." + df.wid + "." + df.draw.astype(str)
        assert df.example.is_unique and len(df)==len(SITES)*n
        df.to_parquet(CACHE / f"{part}_design.parquet",index=False)
        print(part,df.kind.value_counts().to_dict(), "unique backgrounds",df.bg.nunique(),flush=True)
    print("Mixtures constructed. All valid-cell target identities verified.",flush=True)

if __name__ == "__main__":
    with timed("simulation"):
        build_mixtures()
