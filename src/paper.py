"""Typeset the six-page paper from calculated tables. The HTML embeds all five PNGs."""
from common import *
from figures import FIGURE_FILES
import base64
from html import escape

PAPER_TITLE = "Measuring added vessel sound along South Africa’s coast"
PAPER_CSS = """
@page { size: A4; margin: 2.8cm 3cm; }
* { box-sizing: border-box; }
html,body { padding:0; margin:0; color:#101417; background:white; }
body { font-family: Georgia, "Times New Roman", serif; font-size:10.5pt; line-height:1.19;
  font-variant-numeric: lining-nums tabular-nums; }
.sheet { width:100%; break-after: page; page-break-after: always; }
.sheet:last-child { break-after:auto; page-break-after:auto; }
header { font: bold 9.6pt "Times New Roman",serif; letter-spacing:.65pt; color:black;
  border-bottom:.8pt solid #132b32; text-transform:uppercase; padding:0 0 4pt; margin:0 0 10pt; }
header span { float:right; letter-spacing:.4pt; }
h1,h2,h3 { font-weight:bold; color:#000; margin:0; text-align:left; break-after:avoid; }
h1 { font-size:20pt; line-height:1.11; letter-spacing:-.42pt; margin-bottom:8pt; }
h2 { font-size:16.6pt; line-height:1.12; letter-spacing:-.28pt; margin:0 0 7pt; }
h3 { font-size:11.4pt; line-height:1.15; margin:8.3pt 0 3pt; }
p { text-align:left; orphans:2; widows:2; margin:0 0 5.4pt; }
b,strong { color:#000; }
sub,sup { font-size:74%; line-height:0; }
figure { width:100%; margin:7pt 0 6.5pt; padding:0; break-inside:avoid; }
figure img { width:100%; display:block; object-fit:contain; }
figcaption, caption, .small { font-family:"Times New Roman", Georgia, serif; font-size:10pt; line-height:1.13; }
figcaption { margin:4.2pt 0 0; }
table { width:100%; border-collapse:collapse; margin:6.5pt 0 6pt; font:10pt/1.10 "Times New Roman",serif;
  font-variant-numeric:lining-nums tabular-nums; break-inside:avoid; border-bottom:.65pt solid #577477; }
caption { text-align:left; caption-side:top; padding:0 0 3pt; }
th,td { text-align:right; padding:1.6pt 3pt; white-space:nowrap; }
td:first-child,th:first-child { text-align:left; padding-left:3pt; }
th { color:#000; font-weight:700; border-top:.7pt solid #233b42; border-bottom:.6pt solid #577477; }
tbody tr:nth-child(even) { background:#eff5f4; }
.eq { text-align:center; font-size:11pt; font-style:italic; padding:2pt 0 3pt; margin:3pt auto 5pt; }
.ref { font:10pt/1.12 "Times New Roman",serif; margin-top:6pt; padding-top:4pt;
   border-top:.6pt solid #809597; }
a { color:#103f4c; text-decoration:underline; text-decoration-thickness:.45pt; }
.nowrap { white-space:nowrap; }
@media screen {
  html { background:#e6ecec; }
  body { max-width:210mm; margin:20px auto; background:transparent; }
  .sheet { margin:0 auto 20px; min-height:297mm; background:white; padding:2.8cm 3cm;
           box-shadow:0 1px 10px rgba(20,45,45,.11); }
}
@media print { * { print-color-adjust: exact; -webkit-print-color-adjust: exact; } }
"""

def paper_image(num,description,caption):
    data = base64.b64encode((FIG/FIGURE_FILES[num-1]).read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{escape(description)}">'
            f'<figcaption><b>Figure {num}.</b> {caption}</figcaption></figure>')

def paper_table(num,caption,headers,rows):
    cols = "".join(f"<th>{k}</th>" for k in headers)
    cells = "".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
    return (f"<table><caption><b>Table {num}.</b> {caption}</caption>"
            f"<thead><tr>{cols}</tr></thead><tbody>{cells}</tbody></table>")

def paper_shell(sheets):
    body = ""
    for i,(heading,content) in enumerate(sheets,1):
        body += (f'<section class="sheet"><header><span>{i:02d} / 06</span>'
                 f'South African acoustics &nbsp; · &nbsp; {heading}</header>{content}</section>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<title>{PAPER_TITLE}</title><style>{PAPER_CSS}</style></head><body>{body}</body></html>')

def field_opening(primary,timing):
    start = pd.read_csv(OUT/"window_origin.csv").query("site==0").iloc[0]
    pairs = pd.read_csv(OUT/"matched_contrasts.csv").set_index("measure")
    broad = pd.read_csv(OUT/"field_weighting.csv").set_index("rule").loc["all_pairs"]
    one = paper_image(1,"Candidate hydrophone positions, relative levels and coherent transients",
        "Colour shows median minute level within eligible windows. Circle area above a fixed minimum shows mean coherent excess. Dots link to enlarged groups. The cross marks an alternative position for site 13. Coordinates are provisional. We used no spatial interpolation.")
    return ("Pressure maps",f"""
    <h1>Measuring added vessel sound<br>along South Africa’s coast</h1>
    <p><b>Summary.</b> On 12,000 controlled mixtures at ten held-out sites, our model scored <b>{primary.one_minus_rmse:.4f}</b> for 1 − RMSE and <b>{primary.auc:.4f}</b> for diagnostic ROC AUC. In 624 pairs of real recordings, a simple energy floor ranked low-frequency peaks above controls {pairs.loc['floor_p10','win']:.1%} of the time, ahead of our primary ({pairs.loc['pred','win']:.1%}) and broader ({broad.broader:.1%}) models. Of {int(timing.n):,} coherent peaks, {timing.same:.1%} coincided with a 3 dB rise in unused bands, versus {timing['shift']:.1%} after a time shift. We map acoustic activity. Vessel identity remains unresolved.</p>
    {one}
    <h3>What the circles measure</h3>
    <p>For each minute we sum linear energy in the six bands centred from 50.1 to 158.5 Hz, then take 10 log<sub>10</sub> of that sum. Absolute pressure calibration is unverified. A candidate must peak outside the first and last three minutes, rise by 6 to under 38 dB above the louder three-minute flank median, and have a neighbour within 5 dB. The flanks must agree within 6 dB. At least six of the eleven lowest bands must rise by over 3 dB against their pooled flank medians.</p>
    <p>We divided summed positive excess above the louder flank by total shipping-band energy, assigned zero to windows that failed the screen, then averaged within station. Weather, animals and equipment can also produce this <i>coherent excess</i>.</p>
    <p>St Francis (5.6%) and Bird Island (5.1%) exceed Richards Bay (2.7%). Persistent sound can raise both flanks and escape the screen. Across {int(start.n):,} starts at seven sites with 30-minute runs, moving the window five minutes raised mean excess from {start.excess_0:.2%} to {start.excess_5:.2%}.</p>
    <p class="ref">Measurements from SAEON, SANBI, the SA Underwater Radiated Noise consortium and data holders via the <a href="https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data">Zindi challenge archive</a>. All analyses use the original export clock.</p>
    """)

def source_page():
    example = pd.read_csv(OUT/"controlled_cases.csv").iloc[0]
    drop = pd.read_parquet(OUT/"support_pairs.parquet")
    rec = drop[(drop.example==example.example)&(drop.check=="top_bands")].iloc[0]
    pic = paper_image(2,"Three measured backgrounds with controlled energy additions and recovered floors",
        "Levels are relative to each window’s peak. Bars show energy by minute divided by its peak. The line is the non-negative matrix factorisation (NMF) background. Grey marks gaps. Labels give truth (<i>y</i>), NMF and held-site fit. Cases were chosen by range, timing, support and share.")
    return ("Controlled mixtures",f"""
    <h2>Separating a known addition</h2>
    <p>Ships may already be present. Our target is the added reference alone. Let <i>B</i> = 10<sup><i>L</i>/10</sup> be measured energy, <i>V</i> a reference and <i>M</i> the valid minute-band cells. For a chosen share <i>s</i>,</p>
    <p class="eq">a = [s / (1 − s)] Σ<sub>M</sub>B / Σ<sub>M</sub>V, &nbsp; X = B + aV, &nbsp; y = Σ<sub>M</sub>aV / Σ<sub>M</sub>X.</p>
    <p>We drew 30% zeros, 12% uniform on 0.003–0.05, 50% Beta(1.2, 2.2) and 8% uniform on 0.70–0.997. We verified every share after masking up to two extra minutes and simulating high-band loss at nominal rates of 8 or 12 kHz.</p>
    {pic}
    <h3>Two sources of variation</h3>
    <p>At ports 01, 02 and 13 we reserved screened peaks, subtracted an interpolated flank floor and varied speed, direction and spectral tilt. Ambient sound can remain in the reference.</p>
    <p>For synthetic crossings we used <i>g</i>(<i>t</i>) = [1 + ((<i>t</i> − <i>t</i><sub>0</sub>)/τ)²]<sup>−p</sup>. We varied closest point of approach (CPA) inside and outside the window, with τ from 0.55 to 7.5 minutes or 13 to 48 for slow passes, and <i>p</i> from 0.62 to 1.55. Low harmonics, a cavitation shoulder, channel tilt and a band-averaged Lloyd’s mirror term shaped the spectrum (<a href="https://doi.org/10.1121/1.5001063">Gassmann et al., 2017</a>). Some draws superposed two passages.</p>
    <h3>Energy baselines</h3>
    <p>We subtracted the band minimum or 10th or 20th percentile per valid cell. A smoothed seven-minute minimum weighted excess by the fraction of bands above 1.5 times baseline. Ten NMF updates fitted a steady spectrum and a rank-one transient.</p>
    <p><b>A false positive.</b> In A (St Croix, 17 June 2025 at 06:01), the model estimated {example.pred:.1%} with a 90% interval of {example.lo90:.1%}–{example.hi90:.1%}. Hiding the top two bands still gave {rec.after:.1%}. The interval also missed the true share in B. Energy alone cannot identify a unique split. The parts <i>rX</i> and <span class="nowrap">(1 − <i>r</i>)<i>X</i></span> give the same observation for any <span class="nowrap">0 ≤ <i>r</i> ≤ 1</span>.</p>
    """)

def bracket(lo,hi):
    return "—" if pd.isna(lo) or pd.isna(hi) else f"{100*lo:.1f}–{100*hi:.1f}"

def station_table():
    tab = pd.read_csv(OUT/"pressure_by_site.csv")
    rows = []
    for row in tab.itertuples():
        name = row.name.replace("Island","I.")
        rows.append([f"{int(row.site):02d} &nbsp;{name}",f"{row.windows:,}",f"{row.days:,}",
           f"{row.median_db:.1f}",f"{100*row.burden:.1f}",bracket(row.burden_lo,row.burden_hi),
           f"{100*row.smooth:.1f}",f"{100*row.pred:.1f}"])
    return paper_table(1,"Unaltered windows. Level is the median in Figure 1. Excess, smooth baseline and held-site model are window means in percent. Excess intervals resample days (2,000 draws) and require five dates.",
         ["Site","Windows","Days","dB","Excess","95% interval","Smooth","Model"],rows)

def pressure_page():
    table = station_table()
    qc = read_json(OUT/"sa_summary.json")
    return ("Field coverage",f"""
    <h2>Which recordings support the map?</h2>
    <p>From {qc['rows']:,} exports, we kept {qc['qc_minutes']:,} unique 60-second recorder rows of type MinRes with at least 6 dB spectral range and levels in 0–200 export dB. All 25 common bands were finite, including two high bands of uncertain support on a nominal 12 kHz recorder.</p>
    <p>We formed {qc['n']:,} non-overlapping windows at exact one-minute spacing within recorder and site. Of these, {qc['n15']:,} were complete. Cape Recife and Riy Banks had at most 13 consecutive eligible minutes. We kept their 13 measurements and two missing slots, never joining the next burst. St Francis had no eligible run longer than 15 minutes.</p>
    {table}
    """)

def checked_field_page():
    title,body = pressure_page()
    pair = pd.read_csv(OUT/"matched_contrasts.csv").set_index("measure")
    s = pd.read_csv(OUT/"real_sensitivity.csv").query("site==0").set_index(["check","method"])
    a,b = s.loc[("no_first","pred")],s.loc[("no_first","floor_p10")]
    c = s.loc[("no_top","pred")]
    pulse = pd.read_csv(OUT/"timing_controls.csv").query("site==0").iloc[0]
    model = pair.loc["pred"]
    heuristic = pair.loc["smooth"]
    p10 = pair.loc["floor_p10"]
    gap = pd.read_csv(OUT/"field_rank_differences.csv").query("subset=='all' and a=='floor_p10'").iloc[0]
    shift = pd.read_csv(OUT/"natural_model_shift.csv").query("site==5").iloc[0]
    p = pair.loc["lf_span"]
    return title, body+f"""
    <h3>Checks using frequencies withheld from fitting</h3>
    <p>Neither 20 nor 25.1 Hz entered the model. At the shipping-band peak, we checked if their combined level exceeded its window median by at least 3 dB. Compared with a half-window shift, wrapping within the recording, the rise rate was {100*pulse.gain:.1f} percentage points higher (95% interval {bracket(pulse.gain_lo,pulse.gain_hi)}, resampling {int(pulse.days):,} site-days). Against the other eligible interior minutes, the difference was {100*pulse.interior_gain:.1f} points ({bracket(pulse.interior_gain_lo,pulse.interior_gain_hi)}). Shared interference could explain some agreement.</p>
    <p>We matched {int(model.n):,} sustained peaks in those bands with quiet controls (range below 4 dB), pairing within recorder and date, six hours and 2 dB of median shipping level. Shipping-band range changed by {p['diff']:+.1f} dB. The smooth rule changed by {100*heuristic['diff']:+.1f} points and the model by {100*model['diff']:+.1f} ({100*model.diff_lo:+.1f} to {100*model.diff_hi:+.1f}).</p>
    <p>Counting ties half, the model ranked the event higher in {model.win:.1%} of pairs. The 10th percentile (p10) floor rule did so in {p10.win:.1%}, a {100*gap.difference:.1f}-point advantage ({bracket(gap.lo,gap.hi)}). This tests response to a sound, without identifying its source. The controlled ranking reverses here.</p>
    <h3>When a clock boundary dominates</h3>
    <p>At sites 03 and 06, minute one held a median 97.6% and 99.3% of shipping-band energy. It was the maximum in 770 of 773 bursts. Removing it moved mean p10 from {b.before:.1%} to {b.after:.1%} and the model from {a.before:.1%} to {a.after:.1%}. Check the recorder before attributing such peaks. The screen excludes them by design, hence both zero intervals in Table 1.</p>
    <p>Dropping the top two bands at the nominal 12 kHz recorder moved estimates by {100*c.mean_abs:.2f} points on average in absolute terms. St Croix had the largest mean model response despite modest excess. On its {int(shift.n):,} late windows the mean fell from {shift.held_site:.1%} to {shift.held_time:.1%} when earlier data from that site entered training. A model response alone is a poor guide to local traffic.</p>
    """

def benchmark_page(primary,tm):
    check = pd.read_csv(OUT/"ablations.csv").set_index("change")
    ci = read_json(OUT/"site_bootstrap.json")
    errors = pd.read_csv(OUT/"error_by_regime.csv").query("scheme=='LOSO'").set_index("regime")
    full = errors.loc["Full sites"]
    g = ci["loso_score"]
    h = ci["loso_auc"]
    ship = pd.read_csv(OUT/"band_allocations.csv").set_index("hz").loc["50.1–158.5"]
    fold = read_json(OUT/"fold_00.json")
    audit = read_json(OUT/"submission_audit.json")
    ranks = pd.read_csv(OUT/"tree_importance.csv").set_index("feature")
    lags = ranks.loc[["all_lag","mach_lag","mid_lag"],"share"].sum()
    n = int(errors.loc["All","backgrounds"])
    chart = paper_image(3,"Benchmark scores on identical controlled observations by method and held station",
          "Only 1 − RMSE determines rank. AUC compares cases with and without additions. Baselines rank by share. Both tests use 1,200 cases per site. Bases are distinct late backgrounds.")
    return "Held-out SA evaluation",f"""
    <h2>Does separation transfer across stations?</h2>
    <p>We split each site by time (60% fit, 15% calibration, 25% late) with hour-long gaps. We drew 80,000 fit and 10,000 calibration mixtures. Leave-one-station-out (LOSO) folds excluded that site and shared recorder tokens from both pools, including donors. Late cases used {n:,} backgrounds and parametric or local port additions. The time test trained on all sites earlier.</p>
    {chart}
    <h3>How the model reads a window</h3>
    <p>A convolutional network estimated band fractions, weighted by observed energy. At <span class="nowrap">50–160 Hz</span> its mean contribution to total energy was {ship.network:.1%}, against {ship.known:.1%} known (MAE {ship.mae:.3f}). LightGBM and Extra Trees used 425 relative features. Correlation between adjacent minutes across three frequency ranges accounted for {lags:.1%} of LightGBM split gain. An early pilot informed gain augmentation. We fixed 14 epochs before late evaluation and fitted blend weights on early calibration cases.</p>
    <h3>Acoustic controls without AIS</h3>
    <p>LOSO scored {primary.one_minus_rmse:.4f} (95% interval {g['lo']:.3f}–{g['hi']:.3f} from 10,000 station resamples) with AUC {primary.auc:.4f} ({h['lo']:.3f}–{h['hi']:.3f}). Complete-run sites scored {full.one_minus_rmse:.4f}. Held time scored {tm.one_minus_rmse:.4f} with AUC {tm.auc:.4f}. Preserving energy but shuffling minutes gave {check.loc['Time order shuffled','one_minus_rmse']:.3f} and shuffling bands gave {check.loc['Band order shuffled','one_minus_rmse']:.3f}. Inputs excluded AIS, identifiers and absolute levels.</p>
    <p>The 0.2461 constant beat every floor rule. Blending improved the network’s score by 0.0027 (paired 95% interval {ci['gain_over_net']['lo']:.4f}–{ci['gain_over_net']['hi']:.4f}).</p>
    <p class="ref">Seed 42, four CPU threads. The all-site fit took {fold['fit_seconds']/60:.1f} min after preprocessing and used {fold['peak_MiB']/1024:.2f} GiB peak memory. Weights occupy {fold['model_MiB']:.1f} MiB. Loading and scoring 1,500 windows took {audit['cpu_seconds_wall']:.1f} s. See the notebook for versions and execution.</p>
    """

def ranking_table():
    weights=pd.read_csv(OUT/"field_weighting.csv").set_index("rule")
    board=pd.read_csv(OUT/"transfer_loso/benchmark.csv").query("site==0").set_index("method")
    raw=pd.read_csv(OUT/"transfer_loso/references.csv").query("site==0 and view=='raw_source'").iloc[0]
    floor=pd.read_csv(OUT/"benchmark.csv").query("site==0 and scheme=='LOSO' and key=='floor_p10'").iloc[0]
    rows=[]
    for label,k,rmse in (("Primary","pred",board.loc["Primary","rmse"]),
                         ("Broader","broader",board.loc["Broader","rmse"]),("p10 floor","floor_p10",floor.rmse)):
        wins=[f"{weights.loc[g,k]:.1%}" for g in ("all_pairs","all_sites","at_least_5_days_sites")]
        rows.append([label,f"{rmse:.3f}",f"{raw[k]:.3f}",*wins])
    return paper_table(2,"Held-site RMSE on 12,000 mixtures and 698 intact additions. Field columns give the share of pairs ranking events higher, with equal weights per pair, per site or per site with at least five dates.",
                     ["Method","All RMSE","Intact RMSE","624 pairs","8 sites","4 sites"],rows)

def uncertainty_page():
    cover = pd.read_csv(OUT/"coverage.csv")
    main = cover.query("scheme=='LOSO' and site==0 and nominal==0.90").iloc[0]
    sites = cover.query("scheme=='LOSO' and site!=0 and nominal==0.90")
    q = read_json(OUT/"calibration_metrics.json")["LOSO"]
    error = pd.read_csv(OUT/"error_by_regime.csv").query("scheme=='LOSO'").set_index("regime")
    test = pd.read_csv(OUT/"reference_stress.csv").query("scheme=='LOSO'").set_index("view")
    original,bed,raw = (test.loc[k] for k in ["original","half_bed","raw_source"])
    field = pd.read_csv(OUT/"transfer_loso/matched.csv").set_index("site")
    gap = field.loc[0]
    pic = paper_image(4,"Empirical coverage, classifier reliability and share errors by failure regime",
        "A shows coverage. B bins scores by tenths. In C, weak means 0 &lt; share &lt; 5%, variable ≥12 dB range, cutoff masks high bands and slow denotes τ of 13–48 minutes. Groups overlap.")
    return "Uncertainty and failure modes", f"""
    <h2>What the intervals miss</h2>
    <p>Logistic regression combined classifier and network logits on early calibration cases. We scaled distances to LightGBM’s 5th and 95th percentiles (minimum 0.02) by a conformal quantile of side-normalised errors, using one later draw per background (<a href="https://arxiv.org/abs/1905.03222">Romano et al., 2019</a>). Site shift and donor reuse limit exchangeability.</p>
    {pic}
    <p>The 90% intervals covered <b>{main.coverage:.2%}</b> ({sites.coverage.min():.1%}–{sites.coverage.max():.1%} by site) with mean width {main.width:.3f}. Weak additions had bias {error.loc['Weak','bias']:+.3f}. The controlled Brier score was {q['brier']:.3f}.</p>
    <h3>Changing the reference, keeping the share</h3>
    <p>In {int(original.n)} port mixtures ({int(original.n_references)} donors, six from Durban), replacing half the addition with steady donor ambience raised RMSE from {original.rmse:.3f} to {bed.rmse:.3f}. Intact recordings gave {raw.rmse:.3f} and {raw.coverage:.1%} coverage. Our exploratory broader model trained a 12-epoch network and LightGBM on intact and modified donors under the same exclusions.</p>
    {ranking_table()}
    <p>The broader model gained {100*gap.change:.1f} points across field pairs (95% interval {bracket(gap.change_lo,gap.change_hi)} by site-day). Equal site weights reversed the gain. One St Francis pair then counted as much as {int(field.loc[1,'pairs'])} at Richards Bay. Four sites had at least five matched dates.</p>
    """

def case_page():
    cases = pd.read_csv(OUT/"natural_cases.csv")
    table = []
    for _,r in cases.iterrows():
        when = pd.Timestamp(r["start"]).strftime("%Y-%m-%d %H:%M")
        table.append([f"{int(r.site):02d} / {int(r.rec_no):02d}",when,r["case"],f"{r.lf_span:.1f}",f"{r.burden:.3f}",
                       f"{r.floor_p10:.3f}",f"{r.pred:.3f}"])
    case_table = paper_table(3,"Panel E. Site, recorder row and start identify the window. Range and excess use the shipping bands. The last three columns are fractions. Only the site 01 peak enters Figure 1 with positive excess.",
              ["Site / rec.","Export start","Case","Range (dB)","Excess","p10","Model"],table)
    pic = paper_image(5,"Hour and month contrasts, station-month pressure estimates and four real observation windows",
        "A–B centre levels on recorder medians and average site medians of hourly or daily medians. Ports are 01, 02, 13 and coastal sites 03–05. Open points have one site. C–D average windows by month. E shows median cases with separate scales. Quiet refers to the shipping and high bands.")
    return "Time and acoustic evidence",f"""
    <h2>Coverage changes the seasonal picture</h2>
    <p>Port levels ranged from −3.1 dB at hour 03 to +2.6 dB at hour 19 on the export clock. September’s coastal mean fell from +15.3 to +0.5 dB when we required five dates per site. Bird Island contributed just 359 minutes on one date, leaving only St Croix after screening.</p>
    {pic}
    {case_table}
    <p class="small"><b>Field use.</b> Review peaks against instrument logs. To estimate vessel counts, sizes or ship-only sound, first check clocks, calibrate recorders and observe passages and competing sources independently.</p>
    """

def write_html():
    bench = pd.read_csv(OUT/"benchmark.csv")
    core = bench[(bench.site==0)&(bench.key=="pred")].set_index("scheme")
    primary,tm = core.loc["LOSO"],core.loc["time"]
    timing = pd.read_csv(OUT/"timing_controls.csv").query("site==0").iloc[0]
    parts = [field_opening(primary,timing),checked_field_page(),source_page(),
             benchmark_page(primary,tm),uncertainty_page(),case_page()]
    html = paper_shell(parts)
    assert html.count("data:image/png;base64,")==5 and html.count('<section class="sheet">')==6
    doc = PAPER/"research_writeup.html"
    doc.write_text(html,encoding="utf8")
    print("Saved",doc)
    return doc

if __name__=="__main__":
    write_html()
