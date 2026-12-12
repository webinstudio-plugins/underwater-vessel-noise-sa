"""Independent release gate. None of the checks update model parameters or submitted values."""
from common import *
import ast
import base64
import csv
import re
from scipy.stats import rankdata
from PIL import Image
from pypdf import PdfReader
import nbformat

def check_csv_gate(name,record):
    p=SUB/name
    with p.open("r",encoding="utf8",newline="") as f:
        tab=list(csv.reader(f))
    with (DATA/"sample_submission.csv").open("r",encoding="utf8",newline="") as f:
        expected=list(csv.reader(f))
    assert len(tab)==1501 and tab[0]==expected[0]==["ID",*TARGETS]
    assert all(len(row)==3 for row in tab)
    assert [row[0] for row in tab]==[row[0] for row in expected]
    assert len(set(row[0] for row in tab[1:]))==1500
    pred=np.array([row[1:] for row in tab[1:]],dtype=float)
    assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
    for j,name_col in enumerate(TARGETS):
        a=pred[:,j]
        values=np.array([a.min(),a.mean(),np.median(a),a.std(),a.max()])
        np.testing.assert_allclose(values,[record["stats"][name_col][x] for x in ("min","mean","median","sd","max")],
                        atol=1.e-14,rtol=1.e-12)
    assert record["sha256"]==file_sha(p)
    return dict(name=name,sha256=file_sha(p),n=len(pred),bytes=p.stat().st_size)

def validate_scores():
    board=pd.read_csv(OUT/"benchmark.csv")
    real=pd.read_parquet(OUT/"natural_oof.parquet")
    a=pd.read_parquet(OUT/"loso_oof.parquet")
    b=pd.read_parquet(OUT/"controlled_00.parquet")
    assert len(real)==87799 and real.wid.is_unique and real.pred.between(0,1).all()
    assert len(a)==12000 and a.example.is_unique and a.site.value_counts().eq(1200).all()
    assert a.example.equals(b.example) and a.y.equals(b.y)
    assert a.site.nunique()==10 and a.bg.nunique()==6290
    assert (a.kind.eq("none")==a.y.eq(0)).all()
    assert len(board)==198 and not board.duplicated(["scheme","site","key"]).any()
    assert board.groupby(["scheme","site"]).size().eq(9).all()
    for key,df in (("LOSO",a),("time",b)):
        for site,g in [(0,df),*df.groupby("site")]:
            y=g.y.to_numpy()
            for _,rec in board[(board.site==site)&(board.scheme==key)].iterrows():
                vals=g[rec.key].to_numpy()
                err=math.sqrt(np.mean((y-vals)**2))
                score=g[dict(pred="score",net="net_logit",tree="gb_logit").get(rec.key,rec.key)].to_numpy()
                rows=y>0
                n=int(rows.sum())
                # Some fixed baselines are stored at float32 precision. Half-ranks
                # are exactly representable but a 12,000-row sum needs float64.
                auc=(rankdata(score)[rows].sum(dtype=np.float64)-n*(n+1)/2)/(n*(len(y)-n))
                negatives=np.sort(score[~rows])
                wins=np.searchsorted(negatives,score[rows],"left")+np.searchsorted(negatives,score[rows],"right")
                assert abs(auc-wins.sum(dtype=np.int64)/(2*n*(len(y)-n)))<1e-14
                assert abs(err-rec.rmse)<1e-12 and abs(1-err-rec.one_minus_rmse)<1e-12
                assert abs(rec.auc-auc)<1e-12
        assert (df.lo90<=df.pred).all() and (df.hi90>=df.pred).all()
    for s in (0,*SITES):
        fold=read_json(OUT/f"fold_{s:02d}.json")
        path=MODELS/("submission_cpu.joblib" if not s else f"loso_{s:02d}.joblib")
        assert file_sha(path)==fold["sha256"]
        if s:
            for key in ["fit","tune","conf"]:
                assert s not in fold[key+"_sites"] and s not in fold[key+"_donors"]
    time_grid=pd.read_csv(OUT/"pressure_intervals.csv")
    assert (time_grid.groupby("axis").windows.sum()==len(real)).all()
    for grain,count in (("day","days"),("week","weeks")):
        cols=[n for n in time_grid if f"_{grain}_" in n]
        assert len(cols)==6 and time_grid.loc[time_grid[count]<5,cols].isna().all().all()
        assert time_grid.loc[time_grid[count]>=5,cols].notna().all().all()
    assert pd.read_csv(OUT/"window_origin.csv").query("site==0").n.iloc[0]==68730
    return {"matched_examples":len(a),"held_stations":a.site.nunique(),"recomputed_metrics":len(board),
            "field_grid_cells":len(time_grid),
            "natural":len(real),"unique_late_bases":a.bg.nunique()}

def validate_research():
    book=PAPER/"underwater_vessel_noise_solution.ipynb"
    pdf=PAPER/"research_writeup.pdf"
    html=PAPER/"research_writeup.html"
    h=html.read_text(encoding="utf8")
    assert "@page { size: A4; margin: 2.8cm 3cm; }" in h
    assert 'font-size:10.5pt' in h
    assert len(re.findall('<section class="sheet">',h))==6
    contents=re.findall('src="data:image/png;base64,([^"]+)"',h)
    art=sorted(FIG.glob("fig[1-5]_*.png"))
    assert len(art)==len(contents)==5
    digests=[hashlib.sha256(base64.b64decode(im)).hexdigest() for im in contents]
    for p in art:
        with Image.open(p) as im:
            assert all(abs(x-300)<.1 for x in im.info["dpi"])
            im.verify()
        assert file_sha(p) in digests
    docs=PdfReader(pdf)
    assert len(docs.pages)==6
    for i,p in enumerate(docs.pages,1):
        assert abs(float(p.mediabox.width)-595.28)<.2 and abs(float(p.mediabox.height)-841.89)<.2
        assert f"{i:02d} / 06" in p.extract_text()
    assert pdf.stat().st_size<10_000_000 and book.stat().st_size<10_000_000
    assert read_json(OUT/"paper_audit.json")["sha256"]==file_sha(pdf)
    nb=nbformat.read(book,as_version=4)
    nbformat.validate(nb)
    local={p.stem for p in (ROOT/"src").glob("*.py")}
    count=0
    for c in nb.cells:
        if c.cell_type!="code":
            continue
        count+=1
        assert c.execution_count is None and not c.outputs
        for node in ast.walk(ast.parse(c.source)):
            if isinstance(node,ast.ImportFrom):
                assert node.module not in local
            if isinstance(node,ast.Import):
                assert not any(a.name in local for a in node.names)
    test=read_json(OUT/"notebook_check.json")
    assert test["mode"]=="full" and test["code_cells"]==count
    assert test["notebook_sha256"]==file_sha(book) and test["errors"]==0 and test["missing_cells"]==[]
    assert test["byte_equal"]["submissions/sub1_v1.csv"] and test["byte_equal"]["outputs/benchmark.csv"]
    if read_json(OUT/"transfer_decision.json")["qualifies"]:
        assert test["byte_equal"]["submissions/sub2_transfer.csv"]
    assert all(test["byte_equal"].values()),[k for k,v in test["byte_equal"].items() if not v]
    return {"figures_300_dpi":len(art),"pages":len(docs.pages),"cells":count,"errors":test["errors"],
            "files_identical":sum(test["byte_equal"].values()),"book_bytes":book.stat().st_size,
            "pdf_bytes":pdf.stat().st_size}

def validate_transfer_stations():
    """Check the exploratory estimates and source roles without importing a training module."""
    fol=OUT/"transfer_loso"
    design=read_json(fol/"design.json")
    if (fol/"calibration_alignment.json").is_file():
        change=read_json(fol/"calibration_alignment.json")
        before=read_json(fol/"pre_alignment/design.json")
        assert change["old_design"]==file_sha(fol/"pre_alignment/design.json")
        assert change["new_design"]==file_sha(fol/"design.json")
        assert before["code"]["transfer_loso.py"]==change["prior_source"]
        assert change["source"]==design["code"]["transfer_loso.py"]
        assert change["checks"]==10 and change["same_all_site_alpha"]==read_json(OUT/"transfer_model.json")["alpha"]
        assert file_sha(fol/"pre_alignment/selections.json")==file_sha(fol/"selections.json")==change["selections"]
        before["code"]["transfer_loso.py"]=change["source"]
        assert before==design
    for rel,digest in design["inputs"].items():
        assert file_sha(ROOT/rel)==digest
    for name,digest in design["code"].items():
        assert file_sha(ROOT/"src"/name)==digest
    m,_=read_windows()
    predictions=pd.read_parquet(fol/"predictions.parquet")
    paired=pd.read_parquet(OUT/"loso_oof.parquet")
    for k in ("example","site","y","bg","pred","score"):
        assert predictions[k].equals(paired[k])
    board=pd.read_csv(fol/"benchmark.csv")
    assert len(board)==22 and set(board.method)=={"Broader","Primary"}
    for r in board.itertuples():
        g=predictions if r.site==0 else predictions.loc[predictions.site==r.site]
        u,v=("broader","broader_score") if r.method=="Broader" else ("pred","score")
        assert len(g)==r.n and g[u].between(0,1).all() and g[v].between(0,1).all()
        assert abs(np.sqrt(np.mean((g[u]-g.y)**2))-r.rmse)<1e-12
        s=g[v].to_numpy()
        a=g.y.to_numpy()>0
        neg=np.sort(s[~a])
        wins=np.searchsorted(neg,s[a],"left")+np.searchsorted(neg,s[a],"right")
        assert abs(wins.sum(dtype=np.int64)/(2*a.sum()*len(neg))-r.auc)<1e-12
    arms={k:pd.read_parquet(CACHE/"transfer_loso"/f"{k}_design.parquet") for k in ("fit","cal")}
    assert len(arms["fit"])==80000 and len(arms["cal"])==10000
    for site in SITES:
        record=read_json(fol/f"fold_{site:02d}.json")
        assert record["design"]==file_sha(fol/"design.json")
        assert record["sha256"]==file_sha(MODELS/"transfer_loso"/f"model_{site:02d}.joblib")
        excluded=read_json(OUT/f"fold_{site:02d}.json")["banned_recorders"]
        raw=set(m.index[m.site.eq(site)|m.recorder.isin(excluded)])
        subsets=[]
        for part,table in arms.items():
            roles=table[["bg","source_row","transfer_source"]]
            keep=~roles.isin(raw).any(axis=1)
            ids=table.index[keep].to_numpy(dtype="<i8")
            sources=set(roles[keep].to_numpy().ravel())-{-1}
            assert len(ids)==record[part]["n"] and not (sources&raw)
            assert hashlib.sha256(ids.tobytes()).hexdigest()==record[part]["selection"]
            assert m.part.iloc[sorted(sources)].eq(part).all()
            subsets.append(sources)
        assert not subsets[0]&subsets[1]
    field=pd.concat([pd.read_parquet(fol/f"unaltered_{k:02d}.parquet") for k in SITES],ignore_index=True)
    assert field.row.equals(m.row) and field.broader.between(0,1).all()
    pairs=pd.read_csv(OUT/"withheld_band_pairs.csv")
    ranked=pd.read_csv(fol/"matched.csv").query("site==0").iloc[0]
    dif=field.broader.to_numpy()[pairs.event]-field.broader.to_numpy()[pairs.control]
    assert len(pairs)==ranked.pairs==624 and abs(.5+.5*np.sign(dif).mean()-ranked.broader)<1e-12
    return dict(held_stations=len(SITES),matched_controlled=len(predictions),all_field=len(field),
                real_pairs=len(pairs),recomputed_metrics=len(board))

def verify_release_gates():
    checks=[]
    for name,digest in read_json(OUT/"sa_checksums.json").items():
        assert file_sha(RAW/name)==digest
    source=read_json(OUT/"lineage_audit.json")
    assert source["observed_windows"]==87799 and source["minutes"]==1315439
    assert source["level_cells"]==25*source["minutes"] and source["stored_mixtures"]==192000
    assert source["violations"]==0 and len(source["checks"])==5
    assert not any(count for k,count in source["identity"].items() if "_spanning_" in k)
    for r in source["checks"]:
        part=r["part"]
        broad=r["model"]=="broader"
        folder=CACHE/"transfer_loso" if broad else CACHE
        data=folder/(part+".npy" if broad else part+"_mix.npy")
        assert file_sha(data)==r["sha256_levels"]
        assert file_sha(folder/f"{part}_design.parquet")==r["sha256_design"]
    for p in ["frozen_sources.json","transfer_sources_locked.json"]:
        for name,digest in read_json(OUT/p).items():
            assert file_sha(ROOT/"src"/name)==digest
    checks.append(check_csv_gate("sub1_v1.csv",read_json(OUT/"submission_audit.json")))
    if read_json(OUT/"transfer_decision.json")["qualifies"]:
        checks.append(check_csv_gate("sub2_transfer.csv",read_json(OUT/"transfer_submission_audit.json")))
    if read_json(OUT/"cross_decision.json")["qualifies"]:
        checks.append(check_csv_gate("sub3_cross.csv",read_json(OUT/"cross_submission_audit.json")))
        assert read_json(OUT/"notebook_check.json")["byte_equal"]["submissions/sub3_cross.csv"]
    assert {k["name"] for k in checks}=={p.name for p in SUB.glob("*.csv")}
    review=read_json(OUT/"review_archive.json")
    archive=ROOT/"review/cpu_solution_review.zip"
    assert file_sha(archive)==review["sha256"]
    assert review["exact_csv_replay"]=={r["name"]:True for r in checks}
    report=(ROOT/"codex_zindi_report.md").read_text(encoding="utf8")
    receipt=OUT/"verified_delivery.json"
    local_links=[ROOT/uri for uri in re.findall(r"\]\(([^)]+)\)",report) if not uri.startswith("https://")]
    assert receipt in local_links and "final execution audit is pending" not in report
    for p in local_links:
        assert p.resolve().is_relative_to(ROOT.resolve()),p
        if p!=receipt:
            assert p.is_file(),p
    units=read_json(OUT/"unit_tests.json")
    assert units["ok"] and not units["failures"] and not units["errors"] and not units["skips"]
    parity=read_json(OUT/"reproduction_audit.json")
    assert parity["notebook"]["source_sha256"]==file_sha(PAPER/"underwater_vessel_noise_solution.ipynb")
    assert parity["identical_outputs"]==parity["output_count"] and all(parity["files"].values())
    assert all(v["identical_bytes"] or v["learned_parameters_equal"] for v in parity["models"].values())
    verify=dict(csv=checks,metrics=validate_scores(),research=validate_research(),private_review=review,tests=units)
    verify["source_check"]={k:source[k] for k in ("level_cells","stored_mixtures","max_abs_error","violations")}
    if (OUT/"transfer_loso/design.json").is_file():
        verify["additional_station_check"]=validate_transfer_stations()
    verify["checked_report_links"]=len(local_links)
    save_json(receipt,verify)
    assert all(p.is_file() for p in local_links)
    assert read_json(receipt)==verify
    print(json.dumps(verify,indent=2))
    deliver=[*sorted(SUB.glob("*.csv")),*sorted(PAPER.glob("*.*")),*sorted(FIG.glob("fig*.png")),
             MODELS/"submission_cpu.joblib",MODELS/"transfer_cpu.joblib",ROOT/"codex_zindi_report.md",
             archive,OUT/"notebook_check.json",OUT/"verified_delivery.json",OUT/"benchmark.csv",
             OUT/"unit_tests.json",OUT/"measurement_audit.md",OUT/"station_eda.csv",OUT/"reproduction_audit.json",
             *sorted((OUT/"transfer_loso").glob("*.csv")),OUT/"transfer_loso/interval.json",
             OUT/"field_weighting.csv",OUT/"paper_audit.json",OUT/"review_archive.json",
             ROOT/"requirements.txt",ROOT/"run_cpu.py",*local_links]
    assert all(p.is_file() for p in deliver)
    hashes=OUT/"deliverables.sha256"
    hashes.write_text("".join(f"{file_sha(p)}  {p.relative_to(ROOT).as_posix()}\n"
                for p in dict.fromkeys(deliver)),encoding="utf8")
    for line in hashes.read_text(encoding="utf8").splitlines():
        expected,rel=line.split("  ",1)
        assert file_sha(ROOT/rel)==expected,rel

if __name__=="__main__":
    verify_release_gates()
