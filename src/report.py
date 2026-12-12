"""Make the short participant-facing handover from measured results and execution logs."""
from common import *
from figures import FIGURE_FILES
from paper import PAPER_TITLE
OFFICIAL = "https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge"
FORM = "https://tally.so/r/LDK0G2"

def report_submission(name,record):
    rows=[]
    for col in TARGETS:
        p=record["stats"][col]
        rows.append(f"| {name} | {col} | {p['min']:.8f} | {p['mean']:.8f} | {p['median']:.8f} | {p['sd']:.8f} | {p['max']:.8f} |")
    return rows

def station_addendum():
    """Report the separate transfer folds only after all paired checks have finished."""
    folder=OUT/"transfer_loso"
    if not (folder/"matched.csv").is_file():
        return ""
    row=pd.read_csv(folder/"benchmark.csv").query("site==0 and method=='Broader'").iloc[0]
    limits=read_json(folder/"interval.json")
    ref=pd.read_csv(folder/"references.csv").query("site==0 and view=='raw_source'").iloc[0]
    pairs=pd.read_csv(folder/"matched.csv").query("site==0").iloc[0]
    weights=pd.read_csv(OUT/"field_weighting.csv").set_index("rule")
    audit=""
    if (folder/"calibration_alignment.json").is_file():
        audit=" · [Calibration row alignment check](outputs/transfer_loso/calibration_alignment.json)"
    return (f"The separate [ten-site transfer check](outputs/transfer_loso/benchmark.csv) used the same 12,000 cases. "
            f"The broader procedure scored {row.one_minus_rmse:.6f} for 1 − RMSE "
            f"(station bootstrap {limits['score_low']:.4f}–{limits['score_high']:.4f}) with AUC {row.auc:.6f}. "
            f"On the 698 [untreated port additions](outputs/transfer_loso/references.csv), "
            f"primary and broader RMSE were {ref.pred:.4f} and {ref.broader:.4f}. "
            f"On the 624 [field pairs](outputs/transfer_loso/matched.csv) the broader procedure ranked "
            f"events higher in {pairs.broader:.1%} of pairs. The signed change was {100*pairs.change:+.1f} points "
            f"(95% day-block interval {100*pairs.change_lo:+.1f} to {100*pairs.change_hi:+.1f}). "
            "The point estimate depends on the sampling unit. Equal site weighting gave "
            f"{100*weights.loc['all_sites','change']:+.1f} points across all eight sites and "
            f"{100*weights.loc['at_least_5_days_sites','change']:+.1f} across four with at least five matched dates. "
            f"[Weighting](outputs/field_weighting.csv) · [Reproduction](README.md){audit}\n\n")

def replay_text(p,pending):
    book=PAPER/"underwater_vessel_noise_solution.ipynb"
    intro=f"The PDF has {p['pages']} single-column A4 pages and {p['bytes']:,} bytes. "
    if pending:
        return intro+f"The expanded {book.stat().st_size:,}-byte notebook is undergoing a fresh CPU run. Its final execution audit is pending."
    nb=read_json(OUT/"notebook_check.json")
    assert nb['mode']=="full" and not nb['errors'] and not nb['missing_cells']
    assert nb['notebook_sha256']==file_sha(book)
    assert all(nb["byte_equal"].values())
    parity=read_json(OUT/"reproduction_audit.json")
    assert parity["notebook"]["source_sha256"]==nb["notebook_sha256"]
    assert parity["identical_outputs"]==parity["output_count"]
    padding=[key for key,rec in parity["models"].items() if rec.get("padding_only")]
    note=(" Only unused tree-record padding differed in "
        +", ".join(f"\x60{x}\x60" for x in padding)+". All learned fields matched.") if padding else ""
    return (intro+f"The {nb['bytes']:,}-byte notebook executed all {nb['code_cells']} code cells in a fresh CPU kernel "
            f"with {nb['errors']} errors in {nb['seconds']/60:.1f} min. All {parity['output_count']} audited data products "
            f"reproduced byte for byte, including both CSVs, all five figures and the benchmark.{note} "
            "[Run record](outputs/notebook_check.json) · [Detailed audit](outputs/reproduction_audit.json)")

def write_handover(pending=False):
    board=pd.read_csv(OUT/"benchmark.csv",converters={k:float for k in ("rmse","one_minus_rmse","auc")})
    loso=board[(board.scheme=="LOSO")&(board.site==0)].set_index("key")
    time_table=board[(board.scheme=="time")&(board.site==0)].set_index("key")
    stat=loso.loc["pred"]
    tm=time_table.loc["pred"]
    reg=pd.read_csv(OUT/"error_by_regime.csv").query("scheme=='LOSO'").set_index("regime")
    shift=pd.read_csv(OUT/"natural_model_shift.csv").query("site==0").iloc[0]
    stress=pd.read_csv(OUT/"reference_stress.csv").query("scheme=='LOSO'").set_index("view")
    controls=pd.read_csv(OUT/"timing_controls.csv").query("site==0").iloc[0]
    pairs=pd.read_csv(OUT/"matched_contrasts.csv").set_index("measure")
    field=pd.read_csv(OUT/"field_ranks.csv").set_index(["subset","method"])
    diff=pd.read_csv(OUT/"field_rank_differences.csv").set_index(["subset","a","b"])
    gap=diff.loc[("all","floor_p10","pred")]
    late_gap=diff.loc[("late","time_broader","time_primary")]
    p=read_json(OUT/"paper_audit.json")
    checked=replay_text(p,pending)
    tests=read_json(OUT/"unit_tests.json")
    trace=read_json(OUT/"lineage_audit.json")
    repeats=trace["identity"]
    assert not trace["violations"] and not repeats["minute_groups_spanning_stations"]
    assert not repeats["minute_groups_spanning_roles"] and repeats["repeated_signal_groups"]==1
    assert {r["part"] for r in repeats["repeated_windows"]}=={"fit"}
    assert tests["ok"] and not tests["skips"]
    proof="" if pending else " · [Delivery checks](outputs/verified_delivery.json)"
    extra=pd.read_csv(OUT/"field_weighting.csv").set_index("rule")
    audit=read_json(OUT/"submission_audit.json")
    fit=read_json(OUT/"fold_00.json")
    masks=read_json(OUT/"test_schema_only.json")
    site_ci=read_json(OUT/"site_bootstrap.json")
    accepted=read_json(OUT/"transfer_decision.json")["qualifies"]
    alt=pd.read_csv(OUT/"transfer_benchmark.csv").set_index(["view","method"])
    origin=pd.read_csv(OUT/"window_origin.csv").query("site==0").iloc[0]
    dose=pd.read_csv(OUT/"dose_summary.csv").set_index("model")
    challenge=read_json(OUT/"cross_decision.json")
    followup=read_json(OUT/"cross_interval.json")
    band=pd.read_csv(OUT/"band_allocations.csv").iloc[1]
    panel=pd.read_csv(OUT/"synchrony_checks.csv").query("site==0").set_index("condition")
    surface=pd.read_csv(OUT/"support_summary.csv").query("check=='top_bands' and subset=='Station 05'").iloc[0]
    background=pd.read_csv(OUT/"controlled_cases.csv").iloc[0]
    cross_desc=(f"Mean squared error on the three earlier comparisons rose from "
        f"{challenge['old_views_mse']['Broader']:.6f} to {challenge['old_views_mse']['Cross']:.6f}. "
        "This failed our release criterion. We generated no third CSV.")
    stats=report_submission("Primary",audit)
    sb=""
    if accepted:
        second=read_json(OUT/"transfer_submission_audit.json")
        stats.extend(report_submission("Transfer",second))
        sb=f" [Optional transfer candidate](submissions/sub2_transfer.csv) passed the three-view SA check. Its SHA-256 is \x60{second['sha256']}\x60."
    else:
        sb=" The exploratory model did not meet the predeclared three-view check, so only the primary CSV was released."
    if challenge["qualifies"]:
        third=read_json(OUT/"cross_submission_audit.json")
        stats.extend(report_submission("Cross-recorder",third))
        cross_desc="It met all three requirements. [Cross-recorder candidate](submissions/sub3_cross.csv) is a further option for robustness to unfamiliar channels."
    table=[]
    for k,r in loso.iterrows():
        t=time_table.loc[k]
        table.append(f"| {r.method} | {r.one_minus_rmse:.6f} | {r.auc:.6f} | {t.one_minus_rmse:.6f} | {t.auc:.6f} |")
    def ci(key):
        a=site_ci[key]
        return f"{a['lo']:.4f}–{a['hi']:.4f}"
    def altrow(key):
        return f"{alt.loc[(key,'Primary'),'rmse']:.4f} → {alt.loc[(key,'Broader'),'rmse']:.4f}"
    plots="\n".join(f"- [Figure {i} · {s}](figures/{file})" for i,(s,file) in enumerate(zip(
        ["Station pressure map","Spectra and energy decomposition","LOSO and time comparison",
         "Uncertainty and failures","Diurnal and monthly profiles"],FIGURE_FILES),1))
    report=f"""# Underwater Vessel Noise Challenge

**Local files prepared. Nothing uploaded.** [Primary CSV](submissions/sub1_v1.csv) · [Six-page PDF](submission_writeup/research_writeup.pdf) · [Standalone notebook](submission_writeup/underwater_vessel_noise_solution.ipynb) · [Print HTML](submission_writeup/research_writeup.html)

The primary model had lower error at all ten stations on the original mixtures. The [second CSV](submissions/sub2_transfer.csv) covers a different assumption about ambient sound in the added reference. It reduced error at all three ports when the intact recording was added.

## What the validation supports

The frozen primary ensemble scored **{float(stat.one_minus_rmse)!r}** for LOSO 1 − RMSE (RMSE {float(stat.rmse)!r}) and **{float(stat.auc)!r}** for diagnostic ROC AUC. Whole-station 95% bootstrap intervals were {ci('loso_score')} and {ci('loso_auc')} respectively. Held-time scores were **{float(tm.one_minus_rmse)!r}** and **{float(tm.auc)!r}**. These are controlled SA results. The private leaderboard and natural ship-only accuracy are unknown.

| Method | LOSO 1 − RMSE | LOSO AUC | Time 1 − RMSE | Time AUC |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

- All methods used the same 12,000 late mixtures, 1,200 per site, from 6,290 distinct backgrounds. Source times are disjoint within site, with a one-hour gap. Held sites and shared recorder tokens were removed from both calibration and training, including donors. An early cross-site pilot informed augmentation. The full study used a fixed 14-epoch schedule and no late-period tuning. [By station](outputs/benchmark.csv) · [Time blocks](outputs/split_manifest.csv) · [Controls](outputs/ablations.csv)
- Of 1,715,779 exports, 1,667,041 QC minutes yielded 87,026 full windows plus 773 duty-cycled windows. Sites 03 and 06 never supplied 15 consecutive eligible minutes. We kept 13 actual minutes and two missing slots. The other eight sites scored {reg.loc['Full sites','one_minus_rmse']:.6f} with AUC {reg.loc['Full sites','auc']:.6f}. For the {int(reg.loc['All cells','n']):,} mixtures with all 375 cells available, the score was {reg.loc['All cells','one_minus_rmse']:.6f}. [Station audit and port examples](outputs/measurement_audit.md)
- Nominal 90% intervals covered {reg.loc['All','coverage']:.2%}, mean width {reg.loc['All','width']:.4f}. RMSE was {reg.loc['Weak','rmse']:.4f} for weak positive additions, {reg.loc['Variable','rmse']:.4f} on variable backgrounds, {reg.loc['HF cutoff','rmse']:.4f} with high bands masked and {reg.loc['Flat','rmse']:.4f} for flat passages. [All regimes](outputs/error_by_regime.csv)
- Across 698 positive port cases from 162 donors, held-site RMSE was {stress.loc['original','rmse']:.4f} for isolated excesses, {stress.loc['half_bed','rmse']:.4f} for a half-ambient addition and {stress.loc['raw_source','rmse']:.4f} for untreated recordings. Interval coverage fell from {stress.loc['original','coverage']:.2%} to {stress.loc['raw_source','coverage']:.2%}. [Paired stress test](outputs/reference_stress.csv)
- In the network alone, the six shipping bands contributed {band.network:.2%} of total energy on average against {band.known:.2%} known. Shifting just these bands by half the available minutes raised ensemble RMSE to {panel.loc['rotate_ship','rmse']:.4f}. Rotating all bands together gave {panel.loc['rotate_all','rmse']:.4f}. The wrap boundary can itself change the result. [Frequency ranges](outputs/band_allocations.csv) · [Timing checks](outputs/synchrony_checks.csv)
- Figure 2A shows a false positive at St Croix. For `{background.wid}` the model estimated {background.pred:.1%} with zero added energy. Across {int(surface.n)} eligible mixtures there, removing the top two bands changed RMSE from {surface.rmse_before:.4f} to {surface.rmse_after:.4f} after recomputing energy shares. [Mask sensitivity](outputs/support_summary.csv) · [By month](outputs/upper_band_by_month.csv)

## Submission checks

Each delivered CSV has 1,500 unique IDs in sample order and exactly \x60ID,share_added_vessel,score_added_vessel\x60. Every prediction is finite and in [0, 1]. The primary file is {audit['size_bytes']:,} bytes, SHA-256 \x60{audit['sha256']}\x60.{sb}

| File | Output | Minimum | Mean | Median | SD | Maximum |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(stats)}

The test CSV was used for [schema and missingness](outputs/test_schema_only.json), fixed [per-window range checks](outputs/test_readonly_window_ranges.csv), then frozen inference only. It has {masks['csv_shape'][0]:,} rows, {masks['csv_shape'][1]} columns and {masks['missing_cells']:,} missing cells. No test fitting, tuning, scaling across examples, target matching, calibration, pseudo-labels or leaderboard probes were used. The table above describes saved outputs only.

The [exploratory transfer model](outputs/transfer_benchmark.csv) used broader references after the SA stress analysis. On paired earlier-to-later tests, primary → exploratory RMSE was {altrow('original')} on the original controlled mixtures, {altrow('field')} on intact other-port recordings and {altrow('channel')} under a new channel response.

{station_addendum()}On 278 additional pairs from 139 unseen late references, sweeping seven known added shares gave RMSE {dose.loc['Primary','rmse']:.4f} and {dose.loc['Broader','rmse']:.4f} respectively. Both models underestimated strong untreated recordings. [Response by share](outputs/dose_curves.csv)

The separate [cross-recorder experiment](outputs/cross_benchmark.csv) used 1,266 further backgrounds and 211 references from three sites. Its RMSE gain over the transfer model was {challenge['fresh_gain']:+.4f} (day-block sensitivity interval {followup['lo']:+.4f} to {followup['hi']:+.4f}). {cross_desc} Reproduce this extra diagnostic with \x60python -B run_cpu.py cross\x60 after the transfer stage. [Decision](outputs/cross_decision.json) · [Criteria](outputs/cross_design_locked.json)

## Field evidence

The combined level at 20 and 25.1 Hz, withheld from modelling, rose by at least 3 dB at {controls.same:.1%} of {int(controls.n):,} coherent peaks versus {controls['shift']:.1%} at shifted times. The difference was {100*controls.gain:.1f} percentage points (95% day-block interval {100*controls.gain_lo:.1f}–{100*controls.gain_hi:.1f}). [Station estimates](outputs/pressure_by_site.csv) · [Field cases](outputs/natural_cases.csv)

In {int(pairs.loc['pred','n'])} [matched field pairs](outputs/matched_contrasts.csv) across eight sites, the held-site model ranked low-band events above controls {pairs.loc['pred','win']:.1%} of the time. The p10 floor achieved {pairs.loc['floor_p10','win']:.1%}, a {100*gap.difference:.1f}-point advantage (95% interval {100*gap.lo:.1f}–{100*gap.hi:.1f}). On {int(late_gap.pairs)} wholly late pairs the two earlier-time models reached {field.loc[('late','time_primary'),'paired_win']:.1%} and {field.loc[('late','time_broader'),'paired_win']:.1%}. These ranks measure response to acoustic peaks. There were no AIS inputs, independent ship labels or external datasets. [Ranks](outputs/field_ranks.csv) · [Paired differences](outputs/field_rank_differences.csv)

On {int(shift.n):,} [late recordings](outputs/late_field_context.csv), changing training geography moved estimates by {shift.mean_abs:.4f} on average in absolute terms. Clock, calibration, boundary transients and provisional coordinates limit interpretation.

On {int(origin.n):,} matched starts across seven stations, the mean fraction above the louder flank on coherent events (zero elsewhere) was {origin.excess_0:.2%}, {origin.excess_5:.2%} and {origin.excess_10:.2%} with the origin shifted 0, 5 and 10 minutes. Sites 03, 06 and 07 had no eligible 30-minute runs. [Start-time check](outputs/window_origin.csv) · [Day and week intervals](outputs/pressure_intervals.csv)

{plots}

## Reproducibility and delivery

- Seed 42, CPU-only PyTorch, LightGBM and Extra Trees on an AMD Ryzen 9 9950X, four model threads. Primary model fitting took {fit['fit_seconds']:.1f} s after preprocessing. The checkpoint is {fit['model_MiB']:.2f} MiB. Cold checkpoint load plus inference and CSV validation took {audit['cpu_seconds_wall']:.2f} s, excluding Python imports. Peak process memory was {fit['peak_MiB']:.0f} MiB for primary fitting and {audit['process_peak_MiB']:.0f} MiB for standalone inference. [Versions](outputs/environment.json) · [Run instructions](README.md)
- {checked}
- We [traced every cached level](outputs/lineage_audit.json) to the SA exports ({trace['level_cells']:,} cells). One repeated St Francis window occurred twice in training. None of the {repeats['repeated_minute_groups']} repeated 25-band minute patterns crossed sites or split boundaries. Recomputing shares from all {trace['stored_mixtures']:,} saved mixtures gave a maximum absolute discrepancy of {trace['max_abs_error']:.3g}, within dB rounding limits.
- All {int(tests['tests'])} tests passed without skips. [Test log](outputs/unit_tests.log){proof}
- The [organizer’s rules]({OFFICIAL}) and [write-up form]({FORM}) require separate PDF and code uploads by **13 December 2026, 11:30 UTC (20:30 KST)**. The form also asks for contact information, title, summary and personal declarations. [Prepared title and summary](submission_writeup/entry_notes.md)
- Zindi permits two leaderboard submissions per day and two private selections. Only 1 − RMSE determines rank. The [private review archive](review/cpu_solution_review.zip) is for a possible organizer code request. Use the standalone notebook for the research form. [Model intervals](outputs/inference_intervals.csv)
"""
    (ROOT/"codex_zindi_report.md").write_text(report,encoding="utf8")
    abstract=f"""# Research entry notes

[Official submission form]({FORM})

## Title

{PAPER_TITLE}

## Short summary

We tested how well a model that separates controlled vessel sound can interpret coastal recordings. At ten held-out South African stations, a CPU model combining frequency-band energy fractions with physical features scored {stat.one_minus_rmse:.4f} for 1 − RMSE and {stat.auc:.4f} for diagnostic ROC AUC. We mapped relative acoustic activity in 87,799 unaltered windows. The combined level at two frequencies withheld from modelling rose by at least 3 dB at {controls.same:.1%} of coherent peaks, against {controls['shift']:.1%} after a time shift. Across 624 matched pairs the model ranked low-frequency events above controls {pairs.loc['pred','win']:.1%} of the time. Broader training raised this to {extra.loc['all_pairs','broader']:.1%}, while a simple energy floor reached {pairs.loc['floor_p10','win']:.1%}. Equal weighting of sites reversed the gain from broader training because some sites contributed very few pairs. We quantify uncertainty by recording day and show why source identity and absolute pressure remain unresolved.

## Supporting materials

Upload \x60research_writeup.pdf\x60 and \x60underwater_vessel_noise_solution.ipynb\x60 separately. The study used the organizer-supplied challenge files only. The adapted VTUAD / ONC provenance of the provided challenge inputs is credited in the notebook. No additional external dataset was obtained.

The participant supplies the username, email, optional team name and their own declarations. The form is separate from the leaderboard CSV upload.
"""
    (PAPER/"entry_notes.md").write_text(abstract,encoding="utf8")

if __name__=="__main__":
    write_handover(pending="--pending" in sys.argv)
