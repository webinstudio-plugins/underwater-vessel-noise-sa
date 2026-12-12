"""Package readable source cells without project imports, hidden state, embedded data or pickles."""
from common import *
import ast
import nbformat as nbf
import textwrap
import re
NB_NAME = "underwater_vessel_noise_solution.ipynb"
LOCAL_MODULES = {p.stem for p in (ROOT/"src").glob("*.py")}
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))

def code(text, tag="run"):
    src = textwrap.dedent(text).strip()
    compile(src,"notebook_cell","exec")
    cells.append(nbf.v4.new_code_cell(src,metadata={"tags":[tag]}))

def inline(name,omit=()):
    src = (ROOT/"src"/f"{name}.py").read_text(encoding="utf8")
    lines = src.splitlines()
    blocks = []
    for node in ast.parse(src).body:
        if getattr(node,"name",None) in omit:
            continue
        if isinstance(node,ast.If) and "__name__" in ast.unparse(node.test):
            continue
        if isinstance(node,ast.ImportFrom) and node.module in LOCAL_MODULES:
            continue
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            continue
        start = min([node.lineno]+[x.lineno for x in getattr(node,"decorator_list",[])])-1
        lines_of_code = lines[start:node.end_lineno]
        if len(blocks)+len(lines_of_code)>118 and len(blocks)>15:
            code("\n".join(blocks),"definition")
            blocks = []
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and blocks:
            blocks.extend(["",""])
        blocks.extend(lines_of_code)
    if blocks:
        code("\n".join(blocks),"definition")

def build_notebook():
    cells.clear()
    requirements = (ROOT/"requirements.txt").read_text(encoding="utf8").splitlines()
    versions = " ".join(x for x in requirements if "==" in x and not x.startswith("torch=="))
    md(textwrap.dedent("""
    # Separating added vessel sound from coastal background

    **A CPU reproduction of the South African acoustic study and Zindi predictions**

    Run every cell in order in a new Python 3.12.10 environment. This notebook includes all analysis and prediction code. It needs the official [challenge files](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data). No external sound, AIS, model downloads or custom Python packages are needed. Each of two training procedures runs once per distinct held-out recorder set. Allow several hours on a four-thread CPU. No result is read from a previous run.

    1. Use a fresh writable working directory. Place `Test.csv`, `sample_submission.csv` and the extracted `acoustics_raw/` directory inside `data/`. The latter must contain `acoustics/`, both CSV metadata files, both Markdown files and `SHA256SUMS.txt`. The official training ZIP can also be placed in `data/` instead of unzipping it. The data root can be set with `ACOUSTICS_DATA` before launching Jupyter.
    2. Install the versions below, then start a fresh kernel. Leave CUDA hidden. All model inputs are CPU arrays. Package installation does not occur inside the notebook.
    3. Use **Run All**. The five figures go to `figures/`, scores and field evidence to `outputs/`, training artifacts to `cache/` and `models/`, and the prediction file to `submissions/sub1_v1.csv`. Do not distribute the raw recordings, intermediate caches or data extracts.

    """).strip() + "\n\n~~~bash\npython -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu\npython -m pip install "+versions+"\n~~~")
    md("""
    ## 1. Scope and reproducibility

    Seed 42 controls simulation streams, neural initialization, sampling and all estimators. PyTorch uses deterministic CPU operations. LightGBM uses deterministic column-wise histograms. Extra Trees predictions are reduced in a fixed order. Small differences across processor math libraries or package builds remain possible. Runtime and peak process memory are recorded in `outputs/runtime.jsonl`. The reference hardware was an AMD Ryzen 9 9950X with four model threads.

    The scalar target is the fraction of **observed linear energy** added by a controlled reference. A zero label means no reference was added. A measured background can already contain vessels. The second output is evidence of an addition. Its ROC AUC is diagnostic. Neither output has been validated as a probability of natural vessel presence.
    """)
    code("""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    from pathlib import Path
    import zipfile
    from IPython.display import display, Image as NotebookImage
    choices = (Path.cwd()/"data", Path.cwd(), Path.cwd().parent/"data")
    if "ACOUSTICS_DATA" not in os.environ:
        for folder in choices:
            if (folder/"acoustics_raw").is_dir() or (folder/"South_African_Real_Acoustics.zip").is_file():
                os.environ["ACOUSTICS_DATA"] = str(folder)
                break
    ""","definition")
    inline("common")
    code("""
    if not RAW.is_dir():
        archive = DATA/"South_African_Real_Acoustics.zip"
        assert archive.is_file(), "Place the official recording archive in the data directory."
        RAW = ROOT/"cache"/"acoustics_raw"
        RAW.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as f:
            base = next(n[:-len("stations.csv")] for n in f.namelist() if n.endswith("stations.csv"))
            for item in f.infolist():
                if item.is_dir() or not item.filename.startswith(base):
                    continue
                out = (RAW/item.filename[len(base):]).resolve()
                assert out.is_relative_to(RAW.resolve())
                out.parent.mkdir(exist_ok=True,parents=True)
                out.write_bytes(f.read(item))
    print("Input directory", DATA)
    print("CPU only",repr(os.environ["CUDA_VISIBLE_DEVICES"]),"seed",SEED,"threads",THREADS)
    print("Python",platform.python_version())
    for name in ["numpy","scipy","pandas","pyarrow","scikit-learn","lightgbm","torch",
                 "matplotlib","pillow","joblib","psutil","threadpoolctl"]:
        print(name,version(name))
    """)
    md("""
    ## 2. Audit and lock the station chronology

    The archive has 1,715,779 export records. Check every supplied file hash, duration, duplicate time, recorder, band and quality flag. Construct disjoint 15-slot observations with no gap joining. Cape Recife and Riy Banks supply only 13 consecutive minutes at a time. Preserve two unobserved slots at their true times and report separate complete-window results. The export clock has no verified UTC conversion. No site name, timestamp, filename, recorder or absolute gain is a predictor.
    """)
    inline("eda_acoustics")
    code("""
    with timed("sa_eda"):
        metadata = audit_acoustics()
    display(pd.read_csv(OUT/"recorder_audit.csv")[["site","rec_no","rate","rows","qc_minutes",
                     "max_run","complete_15","ship_p50"]])
    display(pd.read_csv(OUT/"split_manifest.csv"))
    """)
    md("""
    ## 3. Reserve independent acoustic checks

    Build the map on candidate coordinates only. Keep 20 and 25.1 Hz outside every model and every training source. Here they check whether coherent shipping-band peaks recur in another frequency range. A second test pairs low-band events with quiet low-band windows from the same recorder and date, within six hours and two shipping-band dB. Pair selection uses no model predictions. Shared noise and common recording artifacts remain possible.
    """)
    inline("real_evidence")
    code("""
    with timed("real_controls"):
        _ = trace_audit()
        make_profiles()
        _ = pair_withheld_events()
    """)
    md(r"""
    ## 4. Controlled mixtures

    For the valid cells $M$, let $B=10^{L/10}$ and let $V$ be a positive reference. To request an energy share $s<1$, set
    $$a=\frac{s}{1-s}\frac{\sum_M B}{\sum_M V},\qquad X=B+aV,\qquad y=\frac{\sum_M aV}{\sum_M X}.$$
    The masked energy identity is checked on each generated window. Missing cells have no weight. A finite background cannot give an exact unit share.

    We screen the three ports for broad peaks above both flanks. These references are acoustic excesses with uncertain identity. They are not verified ship tracks. The alternatives are closest-approach envelopes, machinery harmonics, broadband shoulders, moving surface interference, slow passages and two-reference crossings. The prior deliberately samples zeros, weak and dominant additions. It is a design choice made without using competition inputs. Synthetic 8 and 12 kHz cutoffs are sensitivity tests. Nominal file rates do not certify acquisition settings.
    """)
    inline("mixture_sim")
    code("""
    with timed("simulation"):
        build_mixtures()
    for part in SIZES:
        d = pd.read_parquet(CACHE/f"{part}_design.parquet")
        print(part,len(d),"windows",d.bg.nunique(),"unique measured backgrounds")
        display(pd.crosstab(d.site,d.kind))
    """)
    md("""
    ## 5. Fixed acoustic transforms

    For each band, charge a lower temporal quantile for the actual number of observed cells. The second heuristic weights the excess over a smoothed local floor by simultaneous band support. Ten masked non-negative updates separate a constant spectral background from a rank-one transient. A fixed bank of closest-approach filters, band correlations, power fractions, roughness, symmetry, shape and singular values make up the feature set.

    Every transformation is confined to one window. The checks below change batch boundaries and overall gain to test this property.
    """)
    inline("features")
    code("""
    demo = np.load(CACHE/"fit_mix.npy",mmap_mode="r")[:17].astype(float)
    np.testing.assert_allclose(acoustic_features(demo,5),acoustic_features(demo+17.,7),rtol=1e-5,atol=5e-5)
    with timed("feature_extraction"):
        cache_features()
    """)
    md("""
    ## 6. Estimate a fraction for each band

    A small CPU convolutional network learns a mask and a separate evidence logit. Each time trajectory is pooled three ways, including by linear energy. A spectral network then predicts per-band fractions. We recombine them with the observed band weights. Reversed training windows and smooth shared frequency-response changes are augmentations. The latter require recalculating the total share. The supervised masks come only from known SA training mixtures.

    On an internal **early** pilot, we checked training stability and compared models with and without smooth recorder-response perturbations. Internal sites 02, 04, 06 and 10 were excluded from that pilot fit. The full validation specification, model structure and 14-epoch budget were frozen before any late-period score. The pilot checkpoint is never used in a fold.
    """)
    inline("mask_net")
    md("""
    ## 7. Strict folds, calibration and model controls

    Remove the held site and every recorder token linked to it from both background and donor pools, including calibration. The matching time test uses earlier data from all sites and evaluates exactly the same late cases. The time cuts are local to each station. The all-site earlier model is the submission model.

    Fit the mask network, the regression trees and a separate boosted classifier on early data. The first calibration block estimates a least-squares blend, a two-logit logistic calibration and conditional quantiles. The later block gives asymmetric conformal radii using one draw per base. Overlapping windows are excluded and raw sources are checked for disjointness. Dependence and station shift can still break nominal coverage.

    The controlled evaluations also permute minute order and band order, preserving total energy. The unmodified series has no target. Its responses are recorded in held-site predictions only. Folds 02 and 06 use the same recorder exclusion. All training and calibration hashes must match before they can reuse a checkpoint.
    """)
    inline("train_and_eval")
    code("""
    with timed("fit_00"):
        temporal_model = fit_fold(0)
    with timed("evaluate_00"):
        eval_fold(0,temporal_model)
    del temporal_model
    gc.collect()
    """)
    code("""
    for held in SITES:
        with timed(f"fit_{held:02d}"):
            fitted = fit_fold(held,reuse=2 if held==6 else None)
        with timed(f"evaluate_{held:02d}"):
            eval_fold(held,fitted)
        del fitted
        gc.collect()
    """)
    md("""
    ## 8. Estimate uncertainty and report failures

    Cluster-bootstrap the entire station for pooled validation. Resample entire site-days in the real series. Coverage is empirical. The real-data timing check is a paired acoustic comparison and never a count of identified vessels. The machine-readable output files include every source window ID, sample size, timing and regime.
    """)
    inline("validation")
    code("""
    with timed("validation_summary"):
        summarise_validation()
    with timed("natural_summary"):
        real = summarize_real()
    display(pd.read_csv(OUT/"ablations.csv"))
    display(pd.read_csv(OUT/"error_by_regime.csv").query("scheme == 'LOSO'").round(4))
    display(pd.read_csv(OUT/"timing_controls.csv").round(4))
    display(pd.read_csv(OUT/"matched_contrasts.csv").round(4))
    display(pd.read_csv(OUT/"natural_cases.csv")[["case","wid","lf_span","low_at_peak","floor_p10","pred"]])
    print(read_json(OUT/"site_bootstrap.json"))
    """)
    md("""
    ### Coverage and stability of the pressure maps

    We shift starts by five and ten minutes on the subset of runs that admit two consecutive full windows. The original, +5 and +10 analyses use the same anchors. Each offset uses actual contiguous measurements. Sites 03, 06 and 07 cannot support this comparison. Paired day blocks quantify sensitivity to how the window is placed.

    The separate interval export covers station, station-month and station-hour estimates. Date and week bootstraps each use 2,000 resamples. Fewer than five available blocks suppress the limits. Windows from the same block move together. These intervals describe sampling variation under the recorded coverage. They do not incorporate uncertainty in calibration or geographic position.
    """)
    inline("map_checks")
    code("""
    with timed("origin"):
        origin_table = origin_checks()
    with timed("map_uncertainty"):
        pressure_bands = pressure_intervals()
    display(pressure_bands.query("axis == 'station'")[["site","windows","days","weeks","burden",
                      "burden_day_lo","burden_day_hi","burden_week_lo","burden_week_hi"]].round(4))
    """)
    md("""
    ### Audit of band support and numerical thresholds

    Reconstruct the station distributions and real port examples. Check numerical precision near the rule requiring more than 3 dB of simultaneous rise in six bands. Compare the map screen, made on the original single-precision levels, with the double-precision port search and a check rounding rises to 0.01 dB. The latter checks cannot change the map or the donor bank. The local station summary and boundary cases are saved separately.
    """)
    inline("measurement_audit")
    code("""
    with timed("measurement_audit"):
        station_eda = summarize_measurements()
    display(station_eda[["name","rate_khz","records","qc","windows","longest","export_p10",
                         "export_median","export_p90","days","months_ge5","coherent","donors"]].round(2))
    """)
    md("""
    ### Temporal stability of the real-data response

    Apply the all-station early model to unmodified late windows. Pair these responses with the held-station predictions for the very same recordings. Report prediction disagreement and rank correlation. These checks measure sensitivity to training geography, without assuming any natural vessel label.
    """)
    inline("natural_transfer")
    code("""
    with timed("natural_transfer"):
        _ = predict_late_recordings()
        field_transfer = compare_field_transfers()
    """)
    md("""
    ### Which frequencies account for the estimate?

    The mask network has an exact decomposition. Its estimated proportion in each band multiplied by that band's observed share of all energy is an additive contribution. We group them in four disjoint ranges and check that the results sum to the network prediction. The known terms use the original measured background on the same valid cells. These are properties of the network component, before blending with the trees.

    Next, rotate all valid minutes halfway around the window, then rotate only the 50–160 Hz tracks. Each band keeps the same values, support and integrated energy. The first check moves the event and wrap point. The second also breaks alignment with the other frequencies. The change in error measures the ensemble's sensitivity to these perturbations. It cannot establish source identity or causation.
    """)
    inline("spectral_audit")
    code("""
    with timed("spectral_audit"):
        band_summary, timing_shift = audit_acoustic_dependence()
    """)
    md("""
    ### Does removing suspect support explain a false positive?

    Example A is a stable St Croix background chosen by its measured range. The held-site estimate is large despite no addition. In a follow-up analysis, replay all eligible controlled mixtures with the upper two bands removed and, separately, the first minute removed. Recalculate the true fraction using the surviving energy. An apparent change can otherwise reflect a change in the target itself. This diagnostic cannot change the model or selection of the example.
    """)
    inline("support_stress")
    code("""
    with timed("support_sensitivity"):
        support_table, support_pairs = compare_support()
    first_case = pd.read_csv(OUT/"controlled_cases.csv").iloc[0]
    display(support_pairs[support_pairs.example==first_case.example][
        ["wid","check","y","target_after","pred","after","nmf"]].round(4))
    display(pd.read_csv(OUT/"upper_band_by_month.csv").round(4))
    """)
    md("""
    ## 9. Test sensitivity to reference composition

    Some reference recordings contain other ambient sound. On the same 698 positive late port cases, replace half the known added energy with a stationary bed from the donor flanks. Separately use the untreated reference recording. Keep the measured background, support and true injected fraction fixed. These positive-only checks assess attribution error. The original primary results are unaltered.
    """)
    inline("reference_stress")
    code("""
    with timed("reference_stress"):
        stress_results = stress_reference()
    """)
    md("""
    ### Exploratory transfer check

    The preceding time-only stress result motivated a broader training distribution, separate from the frozen LOSO analysis. Retain 40% of positive training references in expectation. The rest use intact, moving or ambient-rich SA references. Fit a second mask model, regressor and classifier only on early examples and calibrate on middle periods. All modified references come from the same time partition as their backgrounds. Evidence from this follow-up is exploratory because the earlier stress test informed its design.

    Compare the two models on the original late-time examples and two paired versions with the same shares and masks. For the latter we use different ports for source and background, first with native recordings and then with an unseen ripple response and reversed time. A second prediction file is allowed by this analysis only if both measured-reference errors improve, mean squared error across the three views improves, and primary-time RMSE rises by less than 0.05. This predeclared decision uses only SA data.
    """)
    inline("transfer")
    code("""
    with timed("fit_transfer"):
        fit_transfer()
    with timed("transfer_evaluation"):
        transfer_scores = transfer_evaluation()
    print(read_json(OUT/"transfer_decision.json"))
    """)
    md("""
    ### What transfers to the real archive?

    Score the full unaltered late-period sample using both earlier-time models. Return to the exact 624 field pairs chosen before model scoring. The held-site estimates use all pairs. The time-only comparison further requires both members to be late, leaving 134 pairs across seven sites. Count how often the estimate ranks the event higher, giving half credit to ties. Resample paired differences over site-days and examine the effect of excluding one station. This follow-up measures responses to withheld-frequency activity, without treating it as a vessel label. No fit depends on the comparisons.
    """)
    inline("field_contrasts")
    code("""
    with timed("field_contrasts"):
        ranks = field_contrasts()
    display(pd.read_csv(OUT/"field_rank_differences.csv").round(4))
    display(pd.read_csv(OUT/"late_field_context.csv").round(4))
    """)
    md("""
    ### How well do the frozen models follow increasing added energy?

    This exploratory check uses other complete late windows, excluding all previously drawn validation backgrounds and the whole donor bank. The remaining sites are 01, 05 and 13. We take each coherent peak whose unused 20 and 25.1 Hz bands also rise by at least 3 dB and pair its complete untreated recording with a unique background at each other site. This adds every sound in the selected reference. It does not identify a vessel.

    Step the fraction through 0, 2.5%, 10%, 25%, 50%, 75% and 95% with perfect support. Equal weights probe the response curve and do not estimate the competition prior. Evaluate both unchanged earlier-time models and three baselines. Resample station dates together across both recording roles, keeping all levels of a pair together. The sensitivity interval holds the three available sites fixed. These results have no effect on fitting or the prediction-file selection rule.
    """)
    inline("dose_response")
    code("""
    with timed("dose_response"):
        dose_summary, dose_curves = dose_response()
    """)
    md("""
    ### Do the broader references help at previously unseen sites?

    Table 2 asks a different question from the chronological transfer check. Repeat the broader 12-epoch training rule for the same ten held stations with the same time exclusions. Remove every row that might touch a held station or a shared recorder, checking the background, original donor and replacement donor. The calibration subset retains its original row labels. We subtract predictions by position in that subset and check the all-station blend against the previous fit.

    Preserve inputs, selection indices and outputs for each fold. The first check uses all 12,000 original late examples. The second uses the 698 port positives at their original energy shares, once with isolated excess, once with 50% donor ambience and once with the intact recording. These follow-ups were motivated by the measured-reference stress analysis. No selection of a submission file depends on the new results.
    """)
    inline("transfer_loso",omit=("freeze_design",))
    code("""
    def freeze_design():
        # The independent notebook has no project source files. Hash the generated SA inputs
        # and record the role restrictions here. Later stages verify the hashes again.
        for path in (FOLDER, STORE, WEIGHTS):
            path.mkdir(parents=True,exist_ok=True)
        inputs = [CACHE/f"{part}_design.parquet" for part in ("fit","cal","late")]
        inputs += [CACHE/"transfer_sources.parquet",CACHE/"windows.parquet",OUT/"withheld_band_pairs.csv",
                   OUT/"loso_oof.parquet",OUT/"reference_pairs.parquet",OUT/"natural_oof.parquet"]
        spec = dict(seed=SEED,threads=THREADS,epochs=12,folds=list(SITES),roles=list(ROLES),
                    inputs={p.relative_to(ROOT).as_posix():file_sha(p) for p in inputs})
        path = FOLDER/"design.json"
        if not path.is_file():
            save_json(path,spec)
        assert read_json(path)==spec
        return file_sha(path)
    ""","definition")
    code("""
    prepare()
    """)
    code("""
    go()
    display(pd.read_csv(FOLDER/"benchmark.csv").pivot(index="site",columns="method",
                             values="one_minus_rmse").round(4))
    display(pd.read_csv(FOLDER/"references.csv").query("site==0").round(4))
    """)
    md("""
    ### Repeated recordings and field comparisons

    Compare 624 real pairs with both models held out by station. A paired day-block bootstrap uses 5,000 resamples. Changing the unit of averaging changes the question. Equal pair weights describe the observed collection. Equal site weights give one eighth of the total to a site with only one pair. We therefore repeat the comparison on sites with at least five matched dates, following the day-count convention for the map, and show the effect of omitting each station individually. Field observations have no confirmed vessel label.
    """)
    inline("field_weighting")
    code("""
    with timed("field_weighting"):
        field_weights = field_weighting()
    display(pd.read_csv(FOLDER/"matched.csv")[["site","pairs","days","pred","broader","floor_p10",
                          "change","change_lo","change_hi"]].round(4))
    """)
    md("""
    ## 10. Produce the five publication figures

    Each image is saved at 300 dpi. The map uses only the candidate locations in the official metadata. No external basemap or interpolation is used. The clock and monthly summaries use the full screened minute archive. Model and transient maps use eligible windows. Missing time cells are never counted as zero sound.
    """)
    inline("figures")
    code("""
    with timed("figures"):
        generate_figures()
    for file in FIGURE_FILES:
        display(NotebookImage(filename=str(FIG/file),width=820))
    """)
    md("""
    ## 11. Inference only

    The challenge CSVs are opened for the first time here. The schema, availability and individual window ranges are saved in a read-only audit. These files do not feed prediction. Load the frozen all-site checkpoint, apply the same fixed operations and write scores in sample order with no tuning, distribution matching, clipping thresholds or leaderboard feedback.
    """)
    inline("test_io")
    inline("infer")
    code("""
    inspect_layout()
    with timed("inference"):
        submission = infer_submission()
    with timed("transfer_inference"):
        alternative = infer_if_qualified()
    display(submission.head())
    print(read_json(OUT/"submission_audit.json"))
    display(pd.read_json(OUT/"runtime.jsonl",lines=True))
    """)
    md("""
    ## 12. Rebuild the printable paper

    The next cells rebuild the HTML with embedded figures. The supplied PDF was typeset from this HTML with WeasyPrint 70.0 and Georgia / Times New Roman. To print with the same renderer, install WeasyPrint separately with Pango and those fonts, then run `weasyprint submission_writeup/research_writeup.html submission_writeup/research_writeup.pdf`. PDF printing is optional for the notebook and is separate from reproducing all tables, maps, analysis and predictions.
    """)
    inline("paper")
    code("""
    html_file = write_html()
    assert html_file.exists()
    print("Reproduction complete.")
    """)
    md("""
    ## Reading the results

    On the reference run, the ten held sites gave 0.8861 for 1 − RMSE, 0.9614 for diagnostic AUC and 88.65% coverage for nominal 90% intervals. The time split gave 0.9233 and 0.9756 on the same 12,000 controlled mixtures. See `benchmark.csv`, `coverage.csv` and `error_by_regime.csv` in `outputs/` for every comparison.

    Using the entire measured donor raised primary held-site RMSE from 0.181 to 0.381 in 698 matched port cases. Broader training reduced this to 0.276, while increasing RMSE from 0.114 to 0.156 on the original benchmark. In 624 unaltered field pairs the primary model ranked low-band events higher 50.5% of the time, the broader model 63.8% and the p10 floor 78.5%. Equal weighting of all eight sites reversed the two models’ ranking. The reversal disappeared on sites with at least five matched dates. Without vessel labels, these comparisons measure response to frequency-specific peaks only.
    """)
    md("""
    ## Attribution and limits

    The South African acoustic measurements were made available for this challenge through SAEON, SANBI, the South African Underwater Radiated Noise consortium and the data holders. Challenge-only use applies. The release documentation and quality caveats accompany the input files.

    The supplied starter credits Hao Yuan, Wenbo Wang, Tian Li, Guici Chen, Lingjiang Zeng and Sixian Liu, [VTUAD v1.3.2](https://doi.org/10.5281/zenodo.23037895), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with upstream audio from [Ocean Networks Canada, Oceans 3.0](https://doi.org/10.17616/R3RW43). Organizers converted audio into minute-band summaries, varied its trajectory, gain and channel, and mixed it with SA measurements. That licence pertains to the adapted VTUAD content. We used only the supplied challenge inputs and no external recordings. No provider endorsement is implied.

    No AIS, incident labels or independently calibrated pressure measurements are available to this analysis. A field deployment would require independent surveys, recorder calibration and clock validation. The numerical benchmark cannot by itself validate natural vessel identity, count, size or ship-only energy.
    """)
    for index,c in enumerate(cells):
        c["id"] = f"sa-{index:03d}"
    nb = nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3 (CPU)","language":"python","name":"python3"},
         "language_info":{"name":"python","version":platform.python_version()}})
    nbf.validate(nb)
    path = PAPER/NB_NAME
    nbf.write(nb,path)
    assert path.stat().st_size < 10_000_000
    print(path,len(nb.cells),"cells,",path.stat().st_size,"bytes")
    return path

if __name__=="__main__":
    build_notebook()
