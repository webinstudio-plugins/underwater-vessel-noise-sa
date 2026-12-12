"""Independent checks of paired controls, signal decomposition and supplementary fits."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import *

class SensitivityTests(unittest.TestCase):
    def setUp(self):
        if not (CACHE/"late_design.parquet").exists() or not (OUT/"observed_evidence.parquet").exists():
            self.skipTest("First build the SA derived measurements and mixtures")

    def test_disjoint_held_schedules(self):
        from dose_response import reserved_dose_pairs
        from robust_eval import reserved_cross_design
        trial = reserved_cross_design()
        dose = reserved_dose_pairs()
        d = pd.read_parquet(CACHE/"late_design.parquet")
        groups = [(set(tab.bg)|set(tab[src]))-{-1} for tab,src in
                        [(trial,"source"),(dose,"source"),(d,"source_row")]]
        meta,_ = read_windows()
        for j,ids in enumerate(groups):
            self.assertTrue(meta.loc[sorted(ids),"part"].eq("late").all())
            self.assertFalse(any(ids&other for other in groups[:j]))
        self.assertEqual(dose.source.nunique(),139)
        self.assertEqual(dose.bg.nunique(),278)
        self.assertEqual(trial.source.nunique(),211)
        self.assertEqual(trial.bg.nunique(),1266)

    def test_rotation_integrity(self):
        from spectral_audit import rotate_support
        x = np.load(CACHE/"late_mix.npy",mmap_mode="r")[::29]
        z = rotate_support(x,SHIP)
        np.testing.assert_allclose(np.sort(z,1),np.sort(x,1),equal_nan=True)
        np.testing.assert_equal(z[:,:,:2],x[:,:,:2])
        np.testing.assert_equal(z[:,:,8:],x[:,:,8:])
        self.assertTrue((np.abs(x-z)>1).any())

    def test_decomposition(self):
        from spectral_audit import band_allocations
        from train_and_eval import model_path,load_bundle
        if not model_path(0).exists():
            self.skipTest("Requires the time checkpoint")
        model = load_bundle(model_path(0))
        ix = np.arange(17,12000,81)
        g = pd.read_parquet(OUT/"controlled_00.parquet").iloc[ix]
        mix = np.load(CACHE/"late_mix.npy",mmap_mode="r")[ix]
        _,obs = read_windows()
        parts = band_allocations(model["mask"],mix,obs[g.bg.to_numpy()])
        np.testing.assert_allclose(parts.filter(like="observed_").sum(axis=1),1.,atol=1.e-12)
        np.testing.assert_allclose(parts.filter(like="known_").sum(axis=1),g.y,atol=5e-6)
        np.testing.assert_allclose(parts.filter(like="network_").sum(axis=1),g.net,atol=5e-6)

    def test_low_band_match_rule(self):
        p = pd.read_csv(OUT/"withheld_band_pairs.csv")
        m,_ = read_windows()
        a = m.iloc[p.event]
        b = m.iloc[p.control]
        self.assertEqual(len(p),624)
        self.assertFalse(set(p.event)&set(p.control))
        self.assertTrue(p.event.is_unique and p.control.is_unique)
        self.assertTrue((a.recorder.to_numpy()==b.recorder.to_numpy()).all())
        self.assertTrue((a.start.dt.date.to_numpy()==b.start.dt.date.to_numpy()).all())
        self.assertTrue((np.abs(a.ship_med.to_numpy()-b.ship_med.to_numpy())<=2.).all())
        self.assertTrue((np.abs(a.start.to_numpy()-b.start.to_numpy())<=np.timedelta64(6,"h")).all())

    def test_recorder_intervals_and_time_origins(self):
        meta,_ = read_windows()
        assert (meta.sort_values(["recorder","start"]).groupby("recorder").start.diff().dropna()
                >=pd.Timedelta(minutes=15)).all()
        if (OUT/"window_origin.csv").exists():
            offsets = pd.read_csv(OUT/"window_origin.csv")
            self.assertEqual(set(offsets.site),{0,1,2,4,5,9,10,13})
            self.assertEqual(offsets.n.iloc[0],offsets.n.iloc[1:].sum())
            self.assertEqual(offsets.n.iloc[0],68730)
            for k in (5,10):
                np.testing.assert_allclose(offsets[f"excess_{k}"]-offsets.excess_0,
                                           offsets[f"gap_{k}"],atol=1.e-12)

    def test_transfer_inference_is_fixed(self):
        from train_and_eval import load_bundle
        from transfer import transfer_predict
        from mask_net import torch
        from features import acoustic_features
        if not (MODELS/"transfer_cpu.joblib").exists():
            self.skipTest("Requires the broader-reference checkpoint")
        model=load_bundle(MODELS/"transfer_cpu.joblib")
        z=np.load(CACHE/"late_mix.npy",mmap_mode="r")[[0,141,805,1585,2999,3117,5249,6300,11673]]
        snapshot={k:t.clone() for k,t in model["mask"].state_dict().items()}
        result=transfer_predict(model,acoustic_features(z),z)
        other=transfer_predict(model,acoustic_features(z[::-1]),z[::-1])
        np.testing.assert_allclose(result,other.iloc[::-1],rtol=1.e-5,atol=1.e-5)
        self.assertTrue(result.score.between(0,1).all() and result.pred.between(0,1).all())
        self.assertTrue(all(torch.equal(snapshot[k],t) for k,t in model["mask"].state_dict().items()))
        assert not model["mask"].training

    def test_response_stability(self):
        from robust_training import robust_features
        x = np.load(CACHE/"late_mix.npy",mmap_mode="r")[::119].astype(float)
        f = robust_features(x)
        offset = rng_for(515).normal(0,8,(len(x),1,1))
        a = robust_features((x+offset)[::-1])
        self.assertEqual(f.shape[1],485)
        np.testing.assert_allclose(f,a.iloc[::-1],atol=5e-5,rtol=1.e-5)

    def test_earlier_response_fit(self):
        if not (CACHE/"cross_cal_provenance.parquet").exists():
            self.skipTest("Requires the supplementary model")
        meta,_ = read_windows()
        parts = []
        for stage in ("fit","cal"):
            g = pd.read_parquet(CACHE/f"cross_{stage}_provenance.parquet")
            sel = g[g.source>=0]
            self.assertFalse(set(sel.source)&set(g.bg))
            self.assertFalse((meta.recorder.to_numpy()[sel.source]==meta.recorder.to_numpy()[sel.bg]).any())
            roles = (set(sel.source)|set(g.bg))
            self.assertTrue(meta.loc[sorted(roles),"part"].eq(stage).all())
            parts.append(roles)
        self.assertFalse(parts[0]&parts[1])

    def test_robustness_lock(self):
        if not (OUT/"cross_sources_locked.json").exists():
            self.skipTest("The original pre-score hashes are local validation records")
        design = read_json(OUT/"cross_design_locked.json")
        lock = read_json(OUT/"cross_sources_locked.json")
        self.assertEqual(design["training_sha256"],lock["robust_training.py"])
        if (OUT/"numerical_correction.json").is_file():
            log = read_json(OUT/"numerical_correction.json")
            self.assertEqual(log["original"],lock["robust_training.py"])
            self.assertEqual([r["values"] for r in log["invariant_train_and_calibration"]],[5760000,720000])
            self.assertEqual([r["changes"] for r in log["invariant_train_and_calibration"]],[0,0])
            self.assertFalse(log["release_criteria_changed"])
            lock["robust_training.py"] = log["corrected"]
        for name,digest in lock.items():
            self.assertEqual(file_sha(ROOT/"src"/name),digest)
        if (OUT/"cross_decision.json").exists():
            comp = pd.read_csv(OUT/"cross_benchmark.csv").pivot(index="view",columns="method",values="rmse")
            check = ((comp.loc["fresh","Broader"]-comp.loc["fresh","Cross"]>=design["minimum_new_trial_rmse_gain"]) and
                (comp.loc["original","Cross"]-comp.loc["original","Broader"]<=design["original_rmse_cap_vs_broader"]) and
                (np.mean(comp.drop("fresh").Cross**2)<np.mean(comp.drop("fresh").Broader**2)))
            self.assertEqual(bool(check),read_json(OUT/"cross_decision.json")["qualifies"])

if __name__=="__main__":
    unittest.main()
