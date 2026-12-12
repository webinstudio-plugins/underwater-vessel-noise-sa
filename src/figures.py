"""Five print-scale figures. All marks are computed from held-out outputs or the SA archive."""
from common import *
from features import feature_block
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image

INK, SLATE, GRID = "#112F3B","#415D67","#D3DFE1"
COOL, LIGHT, WARM, VIOLET = "#00786F","#81C8BE","#BE511B","#69549A"
WCOLOR = LinearSegmentedColormap.from_list("level",["#E0F3F2","#72CEBF","#138D86","#145670","#112B50"])
FIGURE_FILES = ["fig1_sa_pressure_map.png","fig2_spectral_physics_examples.png",
                "fig3_loso_benchmark_ablation.png","fig4_uncertainty_and_failures.png",
                "fig5_diurnal_seasonal_pressure.png"]
PLOT_STYLE = {"font.family":"DejaVu Sans","font.size":8.1,"axes.titlesize":9.2,"axes.labelsize":8.1,
        "axes.titleweight":"bold","axes.titlepad":6.,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.65,"axes.edgecolor":SLATE,"axes.labelcolor":INK,
        "text.color":INK,"xtick.color":SLATE,"ytick.color":SLATE,"xtick.labelsize":7.3,
        "ytick.labelsize":7.3,"xtick.major.size":2.6,"ytick.major.size":2.6,
        "legend.frameon":False,"legend.fontsize":7.5,"grid.color":GRID,"grid.linewidth":.55,
        "axes.axisbelow":True,"axes.unicode_minus":True,"figure.dpi":110}

def save_fig(fig,no):
    where = FIG / FIGURE_FILES[no-1]
    fig.savefig(where,dpi=300,facecolor="white",metadata={"Software":"Matplotlib | SA acoustic analysis"})
    plt.close(fig)
    with Image.open(where) as im:
        assert min(im.size)>780 and all(abs(v-300)<.1 for v in im.info["dpi"])
        print(where.name, im.size, flush=True)

def axis_design(ax,which="y"):
    ax.grid(axis=which)
    ax.spines[["left","bottom"]].set_color(GRID)

def geo_axes(ax,xlim,ylim,xticks,yticks,small=False):
    ax.set(xlim=xlim,ylim=ylim)
    ax.set_aspect(1/np.cos(np.deg2rad(np.mean(ylim))))
    ax.set_xticks(xticks,[f"{x:g}°E" for x in xticks])
    ax.set_yticks(yticks,[f"{abs(y):g}°S" for y in yticks])
    ax.grid(color="#C4D9DD",lw=.45,ls=(0,(2.5,3)))
    ax.set_facecolor("white" if small else "#F3F8F9")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#9AB5BB")
        spine.set_linewidth(.6)
    ax.tick_params(labelsize=6.6 if small else 7.4,length=1.7,pad=2.0,
                   left=not small,bottom=not small)
    if small:
        ax.set_yticklabels([])
        ax.set_xticklabels([])

def scale_bar(ax,x,y,km,fs=7.0):
    dlon = km / (111.195*np.cos(np.deg2rad(y)))
    ax.plot([x,x+dlon],[y,y],color=INK,lw=1.6,solid_capstyle="butt")
    ax.plot([x,x+dlon],[y,y],marker="|",color=INK,ms=4,lw=0)
    ax.annotate(f"{km:g} km",(x+dlon/2,y),xytext=(0,3),textcoords="offset points",
                ha="center",va="bottom",size=fs)

@mpl.rc_context(PLOT_STYLE)
def fig_map():
    # Graticule only, no coastline drawn from unverified points and no spatial interpolation.
    place = pd.read_csv(RAW/"stations.csv")
    place["site"] = place.site.str.split().str[0].astype(int)
    tab = pd.read_csv(OUT/"pressure_by_site.csv").merge(place,on="site",validate="1:1").set_index("site")
    norm = Normalize(75,105)
    fig = plt.figure(figsize=(6.1,3.76))
    ax = fig.add_axes([.071,.195,.905,.764])
    geo_axes(ax,(16.73,33.95),(-35.13,-27.60),[18,21,24,27,30,33],[-34,-32,-30,-28])
    def mark(axes,s,tiny=False):
        row = tab.loc[s]
        x,y = row.longitude_candidate,row.latitude_candidate
        area = (9 if tiny else (27+25*row.burden*100))
        axes.scatter(x,y,s=area,c=[WCOLOR(norm(row.median_db))],edgecolors=INK,
                     linewidths=.65,zorder=5)
        return x,y
    def tag(axes,s,offset,align="left",text=None,fs=7.7):
        p = mark(axes,s)
        axes.annotate(text or NAMES[s],xy=p,xytext=offset,textcoords="offset points",
           ha=align,va="center",size=fs,fontweight="bold" if s in PORTS else "normal",color=INK,
           arrowprops=dict(arrowstyle="-",color=SLATE,lw=.55,shrinkA=1.5,shrinkB=4),zorder=6)
    tag(ax,1,(-5,13),"right")
    tag(ax,2,(5,-14),"left")
    for s in [13,10,9,7,3,5,6,4]:
        mark(ax,s,True)
    # Both zooms use geographic coordinates, with a separate scale bar.
    for (x0,x1,y0,y1,cx,cy) in [(17.67,18.76,-34.40,-32.76,19.1,-31.96),
                                (24.70,26.58,-34.36,-33.61,25.0,-31.96)]:
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="none",edgecolor=SLATE,lw=.7))
        ax.plot([(x0+x1)/2,cx],[y1,cy],color=SLATE,lw=.7,ls=(0,(2,2)))
    west = ax.inset_axes([.026,.427,.253,.535])
    geo_axes(west,(17.53,19.49),(-34.49,-32.70),[18,19],[-34,-33],True)
    tag(west,13,(11,4),text="Saldanha Bay",fs=7.05)
    tag(west,10,(11,5),fs=7.05)
    tag(west,9,(11,-6),fs=7.05)
    west.scatter(tab.loc[13,"longitude_alternative"],tab.loc[13,"latitude_alternative"],
                 marker="x",c=WARM,s=23,lw=1.15,zorder=7)
    scale_bar(west,17.65,-34.32,40,6.4)
    south = ax.inset_axes([.307,.427,.419,.535])
    geo_axes(south,(24.66,26.73),(-34.46,-33.59),[25,26],[-34],True)
    tag(south,7,(-13,-21),text="St Francis",fs=7.1)
    tag(south,5,(-12,11),align="right",text="St Croix I.",fs=7.1)
    tag(south,3,(-5,-18),align="center",fs=7.1)
    tag(south,6,(9,-15),fs=7.1)
    tag(south,4,(3,14),align="center",text="Bird I.",fs=7.1)
    scale_bar(south,26.28,-34.385,30,6.4)
    scale_bar(ax,30.6,-34.59,200,7.0)
    for x,y,label in [(18.22,-34.76,"Western Cape"),(25.65,-34.72,"South coast")]:
        ax.text(x,y,label,ha="center",va="center",fontsize=7.1,color=SLATE)
    ax.annotate("N",xy=(33.24,-31.28),xytext=(33.24,-32.20),ha="center",va="top",
                arrowprops=dict(arrowstyle="-|>",lw=.95,color=INK),weight="bold",size=7.5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=WCOLOR),cax=fig.add_axes([.074,.072,.356,.029]),
                      orientation="horizontal",ticks=[75,85,95,105])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.8,pad=1.5)
    fig.text(.073,.129,"Median 50–160 Hz level (export dB)",fontsize=7.75,weight="bold")
    fig.text(.521,.129,"Mean coherent excess (%)",fontsize=7.75,weight="bold")
    for i,val in enumerate([0,2,4,6]):
        x = .542+.114*i
        ax.scatter(x,.072,s=27+25*val,c="#D9ECEC",edgecolors=INK,linewidths=.7,
                   transform=fig.transFigure,clip_on=False,zorder=9)
        fig.text(x+.028,.072,f"{val}%",size=7.3,ha="left",va="center")
    save_fig(fig,1)

@mpl.rc_context(PLOT_STYLE)
def fig_examples():
    cases = pd.read_csv(OUT/"controlled_cases.csv")
    obs = np.load(CACHE/"observations.npy",mmap_mode="r")
    late = np.load(CACHE/"late_mix.npy",mmap_mode="r")
    z = late[cases["index"].to_numpy()].astype(float)
    b = np.where(np.isfinite(z),energy(obs[cases.bg.to_numpy()]),0.)
    total = np.where(np.isfinite(z),energy(z),0.)
    added = np.maximum(total-b,0.)
    ref = added.sum((1,2))/total.sum((1,2))
    np.testing.assert_allclose(ref,cases.y,atol=4.e-6)
    bg,ex,peak = feature_block(z,components=True)
    est = ex.sum((1,2))/(bg+ex).sum((1,2))
    floor_t = (bg*energy(peak)).sum(2)
    fig = plt.figure(figsize=(6.1,3.50))
    cmap = mpl.colormaps["magma"].copy()
    cmap.set_bad("#CCD8DC")
    labels = ["A    No addition","B    CPA passage","C    Masked passage"]
    times = np.arange(1,16)
    for i in range(3):
        x0 = .090+i*.293
        top = fig.add_axes([x0,.554,.260,.335])
        ax = fig.add_axes([x0,.211,.260,.247])
        a = z[i]-np.nanmax(z[i])
        im = top.imshow(a.T,cmap=cmap,origin="lower",interpolation="nearest",aspect="auto",
                extent=(.5,15.5,-.5,24.5),vmin=-40,vmax=0)
        top.set_title(labels[i],fontsize=8.25,loc="left",pad=6)
        top.set_yticks([0,5,10,15,20,24],["32","100","316","1k","3.2k","7.9k"] if i==0 else [])
        top.set_xticks([])
        top.spines[:].set_visible(False)
        top.tick_params(length=0)
        good = np.isfinite(z[i]).any(1)
        a,bv = b[i].sum(1),added[i].sum(1)
        denom = (a+bv).max()
        ax.bar(times,a/denom,color=COOL,width=.88,lw=0)
        ax.bar(times,bv/denom,bottom=a/denom,color="#EA8E53",width=.88,lw=0)
        for j in np.flatnonzero(~good):
            ax.axvspan(times[j]-.5,times[j]+.5,facecolor="#CCD8DC",lw=0)
        ax.plot(times,np.where(good,floor_t[i]/denom,np.nan),color=INK,lw=1.1,
                marker=".",ms=2.6,markerfacecolor="white",markeredgewidth=.5)
        ax.set(xlim=(.45,15.55),ylim=(0,1.03),xticks=[1,5,10,15])
        ax.set_yticks([0,.5,1],["0","0.5","1"] if i==0 else [])
        axis_design(ax)
        fitted = cases.pred.iloc[i]
        assert np.isfinite(fitted)
        short = lambda n: f"{n:.2f}".lstrip("0")
        ax.set_title(f"y {short(ref[i])}   NMF {short(est[i])}   Fit {short(fitted)}",
                     loc="center",size=7.15,pad=4,weight="normal")
        if i==0:
            top.set_ylabel("Band (Hz)",labelpad=1)
            ax.set_ylabel("Energy / peak",labelpad=2)
        if i==1:
            ax.set_xlabel("Minute in window",labelpad=2)
    cax = fig.add_axes([.943,.554,.014,.335])
    cb = fig.colorbar(im,cax=cax,ticks=[-40,-20,0])
    cb.ax.tick_params(length=2,pad=1,labelsize=6.5)
    cb.outline.set_visible(False)
    cax.set_title("dB",fontsize=7.0,pad=6)
    handles = [Rectangle((0,0),1,1,fc=COOL),Rectangle((0,0),1,1,fc="#EA8E53"),
          Line2D([0],[0],color=INK,lw=1.1,marker=".",ms=3),Rectangle((0,0),1,1,fc="#CCD8DC")]
    fig.legend(handles,["Measured base","Added","NMF base","Missing"],loc="lower center",ncols=4,
               columnspacing=1.3,borderpad=.1,handlelength=1.4,bbox_to_anchor=(.515,.007))
    save_fig(fig,2)

@mpl.rc_context(PLOT_STYLE)
def fig_benchmark():
    b = pd.read_csv(OUT/"benchmark.csv")
    allm = b[(b.scheme=="LOSO") & (b.site==0)].set_index("key")
    other = b[(b.scheme=="time") & (b.site==0)].set_index("key")
    names = ["Constant","Minimum floor","p10 floor","p20 floor","Smooth ratio",
             "Rank-one NMF","Feature trees","Band masks","Ensemble"]
    fig = plt.figure(figsize=(6.1,4.06))
    order = ["constant","floor_min","floor_p10","floor_p20","smooth","nmf","tree","net","pred"]
    y = np.arange(len(order))
    for j,(field,title) in enumerate([("one_minus_rmse","A    1 − RMSE"),("auc","B    ROC AUC")]):
        ax = fig.add_axes([.208+.407*j,.409,.305,.485])
        a,t = allm.loc[order,field].values,other.loc[order,field].values
        ax.set(xlim=(0,1.02),ylim=(8.55,-.55),xticks=[0,.25,.5,.75,1])
        ax.set_title(title,loc="left",pad=6)
        ax.set_xticks([0,.25,.5,.75,1],["0",".25",".50",".75","1"])
        ax.set_yticks(y,names if not j else [])
        if not j:
            ax.tick_params(axis="y",labelsize=7.8)
            ax.get_yticklabels()[-1].set_weight("bold")
        ax.tick_params(axis="y",length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color=GRID,lw=.5)
        for r in (5.5,7.5):
            ax.axhline(r,color=GRID,lw=.65,zorder=1)
        for i,(p,q) in enumerate(zip(a,t)):
            ax.hlines(i,0,p,color=LIGHT if i<6 else COOL,lw=1.6,zorder=2)
            ax.scatter(p,i,s=28,marker="o",color=COOL,zorder=4)
            ax.scatter(q,i,s=25,marker="D",facecolor="none",edgecolor=WARM,lw=.95,zorder=5)
            ax.text(1.052,i,f"{p:.3f}",ha="left",va="center",size=7.45,
                    weight="bold" if i==8 else "normal")
        if field=="auc":
            ax.axvline(.5,color=SLATE,lw=.8,ls=(0,(2,2)),zorder=1)
    fig.legend([Line2D([],[],ls="",marker="o",color=COOL,ms=5),
                Line2D([],[],ls="",marker="D",mfc="none",mec=WARM,ms=5)],
               ["Held site (values at right)","Held time"],loc="upper right",
               bbox_to_anchor=(.995,1.012),ncol=2,handlelength=.8,columnspacing=1.4)
    fig.text(.015,.278,"C    Ensemble by held site",size=9.0,weight="bold")
    fig.text(.988,.278,"Acoustics only  ·  no AIS",size=7.4,color=SLATE,ha="right")
    sub = b[(b.scheme=="LOSO")&(b.site>0)&(b.key=="pred")].set_index("site").loc[list(SITES)]
    val = sub[["one_minus_rmse","auc"]].to_numpy().T
    ax = fig.add_axes([.172,.097,.818,.147])
    bottom = min(.80,np.floor(val.min()*20)/20.)
    ax.imshow(val,cmap=WCOLOR,norm=Normalize(bottom,1.),interpolation="none",aspect="auto")
    for j in range(len(SITES)):
        for i in range(2):
            rgb = np.asarray(WCOLOR(Normalize(bottom,1.)(val[i,j]))[:3])
            linear = np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            luminance = linear @ np.array([.2126,.7152,.0722])
            ax.text(j,i,f"{val[i,j]:.3f}".lstrip("0"),ha="center",va="center",
                    color="white" if luminance<.18 else "#050D14",fontsize=7.75)
    ax.set_xticks([])
    ax.set_yticks([0,1],["1 − RMSE","AUC"])
    ax.set_xticks(np.arange(1,len(SITES))-.5,minor=True)
    ax.set_yticks([.5],minor=True)
    ax.grid(which="minor",color="white",lw=.8)
    ax.tick_params(which="both",length=0)
    ax.spines[:].set_visible(False)
    counts = pd.read_parquet(CACHE/"late_design.parquet",columns=["site","bg"]).groupby("site").bg.nunique()
    for row,label,centre in [("site","Site ID",.067),("bases","Bases",.025)]:
        fig.text(.158,centre,label,size=7.25,ha="right",va="center",color=SLATE)
        for j,sid in enumerate(SITES):
            text = f"{sid:02d}" if row=="site" else f"{counts[sid]:,}"
            fig.text(.172+.818*(j+.5)/len(SITES),centre,text,
                     size=7.25,ha="center",va="center",color=INK if row=="site" else SLATE)
    save_fig(fig,3)

@mpl.rc_context(PLOT_STYLE)
def fig_failure():
    cov = pd.read_csv(OUT/"coverage.csv")
    rel = pd.read_csv(OUT/"reliability.csv")
    ab = pd.read_csv(OUT/"error_by_regime.csv")
    ab = ab[ab.scheme=="LOSO"].set_index("regime")
    fig = plt.figure(figsize=(6.1,4.29))
    ax = fig.add_axes([.100,.602,.350,.295])
    ax.plot([40,100],[40,100],ls=(0,(3,3)),color=SLATE,lw=.8)
    for s,g in cov.query("site>0 and scheme=='LOSO'").groupby("site"):
        ax.plot(g.nominal*100,g.coverage*100,color="#B9CED0",lw=.8,alpha=.9)
    for name,c,m in [("LOSO",COOL,"o"),("time",WARM,"s")]:
        g = cov[(cov.site==0)&(cov.scheme==name)]
        ax.plot(g.nominal*100,g.coverage*100,color=c,marker=m,lw=1.3,ms=3.5,mew=.6,
                markerfacecolor=c if m=="o" else "white")
    lower = min(40,int(np.floor(cov.coverage.min()*10)*10))
    ax.set(xlim=(45,100),ylim=(max(0,lower-2),101.5),xticks=[50,60,70,80,90,100],
           ylabel="Covered (%)",xlabel="Target coverage (%)")
    ax.set_title("A    Share intervals",loc="left")
    axis_design(ax,"both")
    ax2 = fig.add_axes([.602,.602,.355,.295])
    ax2.plot([0,1],[0,1],ls=(0,(3,3)),color=SLATE,lw=.8)
    for name,c,m in [("LOSO",COOL,"o"),("time",WARM,"s")]:
        g = rel[rel.scheme==name]
        ax2.plot(g.mean_score,g.frequency,color=c,marker=m,lw=1.3,ms=3.5,mew=.6,
                 markerfacecolor=c if m=="o" else "white")
    ax2.set(xlim=(-.02,1.02),ylim=(-.03,1.03),xticks=[0,.25,.5,.75,1],
           yticks=[0,.25,.5,.75,1],ylabel="Fraction with addition",xlabel="Mean calibrated score")
    ax2.set_title("B    Addition evidence",loc="left")
    axis_design(ax2,"both")
    fig.legend([Line2D([],[],color=COOL,lw=1.4,marker="o",ms=3.5),
                Line2D([],[],color=WARM,lw=1.4,marker="s",ms=3.5,mfc="white"),
                Line2D([],[],color="#B0CACA",lw=1.)],
                ["Held site","Held time","Individual sites in A"],loc="upper center",
                bbox_to_anchor=(.51,1.017),ncol=3,columnspacing=1.5,handlelength=1.3,fontsize=7.5)
    keys = ["All","Zero","Weak","Variable","HF cutoff","Flat","Empirical","Double"]
    names = ["All mixtures","No addition","Weak (0–5%)","Variable base","Upper cutoff",
             "Slow / flat","Port template","Two passages"]
    table = ab.loc[keys]
    ax = fig.add_axes([.248,.081,.414,.340])
    yy = np.arange(len(keys))
    hi = math.ceil(table.rmse.max()*20)/20.
    ax.set(xlim=(0,hi),ylim=(len(keys)-.5,-.5))
    axis_design(ax,"x")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.barh(yy,table.rmse,color=[COOL if k=="All" else WARM if val>=ab.loc["All","rmse"] else LIGHT
             for k,val in zip(keys,table.rmse)],height=.54)
    ax.set_yticks(yy,names,fontsize=7.75)
    ax.tick_params(axis="y",length=0,pad=6)
    for j,row in enumerate(table.itertuples()):
        for u,item in zip([1.19,1.45,1.74],[f"{row.rmse:.3f}",f"{row.n:,}",f"{100*row.coverage:.1f}%"]):
            ax.text(u*hi,j,item,ha="right",va="center",fontsize=7.55,weight="bold" if j==0 else "normal")
    for u,label in zip([1.19,1.45,1.74],["RMSE","n","90% cover"]):
        ax.text(u*hi,-1.09,label,ha="right",va="center",fontsize=7.55,weight="bold")
    fig.text(.016,.445,"C    Held-site error by regime",size=9.0,weight="bold")
    save_fig(fig,4)

def profile_axes(fig):
    tab = pd.read_csv(OUT/"profile_by_group.csv")
    check = pd.read_csv(OUT/"profile_coverage_check.csv")
    groups = [("Ports",WARM,"o"),("Coastal",COOL,"s")]
    handles = [Line2D([],[],color=c,lw=1.4,marker=m,ms=4) for _,c,m in groups]
    fig.legend(handles,["Port group","Coastal comparison"],loc="upper right",bbox_to_anchor=(.99,1.008),
               ncols=2,handlelength=1.4,columnspacing=1.35)
    for j,axis in enumerate(["hour","month"]):
        ax = fig.add_axes([.093+.480*j,.751,.399,.172])
        axis_design(ax,"y")
        ax.axhline(0,color=SLATE,ls="--",lw=.65)
        sub = tab[tab.axis==axis]
        for group,c,m in groups:
            g = sub[sub.group==group]
            x,y,n = g.bin.to_numpy(),g.mean_anomaly.to_numpy(),g.sites.to_numpy()
            if j:
                dx = -.10 if group=="Ports" else .10
                ax.plot(x+dx,y,c=c,lw=.8,alpha=.60)
                ax.scatter(x+dx,y,edgecolor=c,marker=m,
                     facecolors=[c if num>1 else "white" for num in n],s=14,lw=.9,zorder=3)
            else:
                ax.plot(x,y,c=c,lw=1.6)
        if not j:
            ax.set_title("A    Hour on export clock",loc="left")
            ax.set(xlim=(-.5,23.5),xticks=[0,4,8,12,16,20,23],ylim=(-4.3,4.3),yticks=[-4,-2,0,2,4],
                   ylabel="Relative level (dB)")
        else:
            ax.set_title("B    Month of recording",loc="left")
            ax.set(xlim=(.5,12.5),ylim=(-5.2,17.9),yticks=[-5,0,5,10,15])
            ax.set_xticks(np.arange(1,13),list("JFMAMJJASOND"))
            sep = check[(check.group=="Coastal")&(check.bin==9)].anomaly.iloc[0]
            ax.scatter([9.1],[sep],marker="x",s=26,c=COOL,lw=1.25,zorder=4)
            ax.annotate("One Bird Island date",xy=(9.1,15.27),xytext=(.80,13.0),ha="left",size=6.9,
                         arrowprops=dict(arrowstyle="-",color=SLATE,lw=.6,shrinkB=3))
            ax.annotate("≥5 dates",xy=(9.1,sep),xytext=(6.0,5.7),ha="center",size=6.9,
                         arrowprops=dict(arrowstyle="-",color=SLATE,lw=.6,shrinkB=3))

def time_heatmaps(fig):
    tab = pd.read_csv(OUT/"pressure_by_time.csv")
    tab = tab[tab.axis=="month"]
    sites = [*PORTS,*COAST,6,7,9,10]
    names = ["Richards Bay","Durban","Saldanha Bay","Cape Recife","Bird Island","St Croix I.",
             "Riy Banks","St Francis","Fish Hoek","Sea Point"]
    def grid(col):
        return tab.pivot(index="site",columns="bin",values=col).reindex(
               index=sites,columns=range(1,13)).to_numpy()
    n = grid("days")
    for j,(key,title) in enumerate([("burden","C    Coherent excess (%)"),("pred","D    Model response (%)")]):
        x = .195+.407*j
        ax = fig.add_axes([x,.371,.370,.277])
        data = 100.*grid(key)
        cap = max(1.,math.ceil(np.nanmax(data)))
        cmap = WCOLOR.copy()
        cmap.set_bad("#E8E9E9")
        im = ax.imshow(data,vmin=0,vmax=cap,cmap=cmap,aspect="auto",interpolation="none")
        ax.set_yticks(np.arange(10),names if not j else [])
        if not j:
            for i,tick in enumerate(ax.get_yticklabels()):
                if i<3:
                    tick.set_color(WARM)
                if 3<=i<6:
                    tick.set_color(COOL)
        ax.set_xticks(np.arange(12),list("JFMAMJJASOND"))
        ax.set_xticks(np.arange(.5,11,1),minor=True)
        ax.set_yticks(np.arange(.5,9,1),minor=True)
        ax.grid(which="minor",color="white",lw=.7)
        ax.tick_params(which="both",length=0,pad=2.5)
        ax.spines[:].set_visible(False)
        for y in (2.5,5.5):
            ax.axhline(y,color="white",lw=1.9)
        for i,k in zip(*np.nonzero(n<5)):
            ax.plot(k,i,marker=".",markersize=2.4,color="white" if data[i,k]/cap>.5 else INK)
        ax.set_title(title,loc="left",size=8.45,pad=5)
        bar = fig.add_axes([x+.023,.300,.323,.012])
        cb = fig.colorbar(im,cax=bar,orientation="horizontal",ticks=[0,cap/2,cap],format="%g")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=1.5,pad=1.3,labelsize=6.8)
    fig.text(.016,.318,"Grey = no data",size=7.,color=SLATE)
    fig.text(.016,.293,"Dot = <5 dates",size=7.,color=SLATE)

def case_traces(fig):
    cases = pd.read_csv(OUT/"natural_cases.csv")
    tr = np.load(CACHE/"real_traces.npy",mmap_mode="r")
    colors = [COOL,VIOLET,WARM]
    fig.text(.016,.230,"E    Unaltered windows",fontsize=8.8,weight="bold")
    fig.legend([Line2D([],[],color=c,lw=1.3) for c in colors],
               ["50–160 Hz","20 + 25.1 Hz","1.6–7.9 kHz"],loc="center right",
               bbox_to_anchor=(.994,.238),ncols=3,fontsize=6.9,columnspacing=1.0,handlelength=1.15)
    for i,row in cases.iterrows():
        ax = fig.add_axes([.068+.237*i,.053,.194,.121])
        z = tr[int(row.row),:int(row.n_min),:][:,[0,3,1]]
        z = z-np.median(z,axis=0,keepdims=True)
        x = np.arange(1,len(z)+1)
        for k,c in reversed(list(enumerate(colors))):
            ax.plot(x,z[:,k],color=c,lw=1.05,marker="." if k==0 else "",ms=2.25)
        ax.set_xlim(.4,15.6)
        ax.set_xticks([1,8,15])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
        ax.axhline(0,lw=.5,color=GRID,zorder=0)
        if len(z)<15:
            ax.axvspan(len(z)+.5,15.6,color="#E8E9E9",zorder=0)
        ax.tick_params(axis="both",length=1.5,pad=1.25,labelsize=6.6)
        ax.set_title(f"{int(row.site):02d}   {row['case']}",fontsize=7.45,loc="left",pad=3.5)
        axis_design(ax)
    fig.text(.52,.003,"Minute in window  ·  dB relative to each trace median",ha="center",va="bottom",
             size=7.35,color=SLATE)

@mpl.rc_context(PLOT_STYLE)
def fig_time():
    fig = plt.figure(figsize=(6.10,5.76))
    profile_axes(fig)
    time_heatmaps(fig)
    case_traces(fig)
    save_fig(fig,5)

def generate_figures():
    fig_map()
    fig_examples()
    fig_benchmark()
    fig_failure()
    fig_time()

if __name__=="__main__":
    with timed("figures"):
        generate_figures()



