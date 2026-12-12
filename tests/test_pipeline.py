"""Provenance and numerical invariants for the released-archive pipeline."""
import os
import sys
from pathlib import Path
import ast
import json
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import *

class BoundaryTests(unittest.TestCase):
    def test_only_csv_reader(self):
        # Fit, calibration and graphics code must not contain even a test path.
        for name in ("common","eda_acoustics","mixture_sim","features","train_and_eval","mask_net",
                     "transfer","reference_stress","real_evidence","validation","figures",
                     "natural_transfer","spectral_audit","dose_response","robust_training","robust_eval",
                     "map_checks","support_stress","field_contrasts","transfer_loso","measurement_audit",
                     "field_weighting"):
            text=(ROOT/"src"/f"{name}.py").read_text(encoding="utf8")
            self.assertNotIn("Test.csv", text)
            self.assertNotIn("test_readonly_window_ranges",text)
            self.assertNotIn("submission_audit.json",text)
            self.assertNotIn("test_schema_only",text)
        for name in ("infer","test_io","features","cross_infer"):
            t=ast.parse((ROOT/"src"/f"{name}.py").read_text(encoding="utf8"))
            wrong=[x.attr for x in ast.walk(t) if isinstance(x,ast.Attribute) and x.attr in
                   ("fit","fit_transform","partial_fit","fit_predict","train","train_model","backward","step")]
            self.assertEqual(wrong,[])

    def test_archive(self):
        from eda_acoustics import verify_release
        stations,rec = verify_release()
        self.assertEqual(stations.minutes.sum(),1715779)
        self.assertEqual(len(rec),17)

    def test_train_state(self):
        for filename in ("frozen_sources.json","transfer_sources_locked.json"):
            if (OUT/filename).is_file():
                manifest=read_json(OUT/filename)
                for name,digest in manifest.items():
                    self.assertEqual(file_sha(ROOT/"src"/name),digest,name)

    def test_fold_roles(self):
        if not (CACHE/"late_design.parquet").exists():
            self.skipTest("Run the simulation first")
        from train_and_eval import fold_keys
        meta,x=read_windows()
        fit,cal,late=(pd.read_parquet(CACHE/f"{p}_design.parquet") for p in ["fit","cal","late"])
        assert (late.source_site.eq(0)|late.source_site.eq(late.site)).all()
        parts=[]
        for df,key in [(fit,"fit"),(cal,"cal"),(late,"late")]:
            original=(set(df.bg)|set(df.source_row))-{-1}
            parts.append(original)
            assert meta.loc[list(original),"part"].eq(key).all()
            self.assertFalse(set(df.bg)&set(df.source_row))
            self.assertTrue(df.example.is_unique)
            self.assertEqual(len(df),len(np.load(CACHE/f"{key}_mix.npy",mmap_mode="r")))
        self.assertFalse(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
        accepted={}
        for s in (0,*SITES):
            tr,a,b,rec=fold_keys(s,meta,fit,cal)
            accepted[s]=tr,a,b
            self.assertTrue(cal.bg.iloc[b].is_unique)
            for df,ind in ((fit,tr),(cal,a),(cal,b)):
                self.assertNotIn(s,set(df.site.iloc[ind]))
                if s:
                    self.assertNotIn(s,set(df.source_site.iloc[ind]))
                rows=(set(df.bg.iloc[ind])|set(df.source_row.iloc[ind]))-{-1}
                self.assertFalse(set(meta.recorder.iloc[list(rows)])&set(rec))
            if (OUT/f"fold_{s:02d}.json").is_file():
                audit=read_json(OUT/f"fold_{s:02d}.json")
                for k,ind in (("fit",tr),("tune",a),("conf",b)):
                    self.assertEqual(hashlib.sha256(ind.astype("<i8").tobytes()).hexdigest(),audit[k+"_hash"])
        for a,b in zip(accepted[2],accepted[6]):
            np.testing.assert_array_equal(a,b)

    def test_saved_predictor_on_sa(self):
        if not (MODELS/"submission_cpu.joblib").exists():
            self.skipTest("Requires an all-station checkpoint")
        from train_and_eval import load_bundle,predict_bundle,model_path
        from features import acoustic_features
        from mask_net import torch
        assert torch.version.cuda is None and os.environ["CUDA_VISIBLE_DEVICES"]==""
        self.assertEqual(read_json(OUT/"fold_00.json")["sha256"],file_sha(model_path(0)))
        model=load_bundle(model_path(0))
        z=np.load(CACHE/"late_mix.npy",mmap_mode="r")[[11,173,523,1314,2643,6904,9675,11001]]
        before = {k:v.detach().clone() for k,v in model["mask"].state_dict().items()}
        res=predict_bundle(model,acoustic_features(z),z)
        one=predict_bundle(model,acoustic_features(z[:1]),z[:1])
        rev=predict_bundle(model,acoustic_features(z[::-1]),z[::-1])
        np.testing.assert_allclose(one,res.iloc[:1],rtol=1.e-5,atol=1.e-5)
        np.testing.assert_allclose(rev,res.iloc[::-1],rtol=1.e-5,atol=1.e-5)
        for k,v in model["mask"].state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
        self.assertFalse(model["mask"].training)
        for a,b in zip([50,70,80,90],[70,80,90,95]):
            self.assertTrue((res[f"lo{a}"]>=res[f"lo{b}"]).all())
            self.assertTrue((res[f"hi{a}"]<=res[f"hi{b}"]).all())
        self.assertTrue(res.score.between(0,1).all())

    def test_response_augmentation(self):
        from mask_net import response_curves, dense_targets
        from mixture_sim import add_reference
        rng=rng_for(113)
        n=48
        base=rng.normal(86.,4,(n,15,25)).astype("f4")
        ref=rng.gamma(2,1,size=base.shape)
        shares=np.linspace(0,.99,n)
        x,y,b,v=add_reference(base,ref,shares)
        gain=response_curves(rng,n).numpy()[:,None,:]
        X=(x+gain).astype("f4")
        df=pd.DataFrame(dict(y=y,bg=np.arange(n)))
        by=dense_targets(x.astype("f4"),df,base)
        py=(energy(X).sum(1)*by).sum(1)/energy(X).sum((1,2))
        truth=(v*energy(gain)).sum((1,2))/((v+b)*energy(gain)).sum((1,2))
        np.testing.assert_allclose(py,truth,atol=5.e-6)

    def test_no_custom_imports_in_notebook(self):
        p=PAPER/"underwater_vessel_noise_solution.ipynb"
        if not p.exists():
            self.skipTest("Build the notebook first")
        local={x.stem for x in (ROOT/"src").glob("*.py")}
        for cell in json.loads(p.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"]=="code":
                t=ast.parse("".join(cell["source"]))
                for node in ast.walk(t):
                    if isinstance(node,ast.ImportFrom):
                        assert node.module not in local
                    if isinstance(node,ast.Import):
                        assert not any(a.name in local for a in node.names)

if __name__=="__main__":
    unittest.main()
