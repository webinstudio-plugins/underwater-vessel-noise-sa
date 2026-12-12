"""Recover main numerical claims directly from saved SA observations, mixtures and predictions."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import *

class ResearchChecks(unittest.TestCase):
    def setUp(self):
        if not (OUT/"field_ranks.csv").is_file():
            self.skipTest("Build the research outputs first")

    def test_measured_map(self):
        meta,x = read_windows()
        keys = np.flatnonzero((FREQ>=50)&(FREQ<=160))
        np.testing.assert_array_equal(keys,np.arange(2,8))
        tab = pd.read_csv(OUT/"pressure_by_site.csv").set_index("site")
        signals = np.load(CACHE/"real_traces.npy",mmap_mode="r")
        ev = pd.read_parquet(OUT/"observed_evidence.parquet").set_index("row")
        self.assertEqual(len(tab),len(SITES))
        for s,g in meta.groupby("site"):
            rows = g.index.to_numpy()
            n = int(g.n_min.iloc[0])
            # Recover Figure 1 levels without relying on the plotting or screening code.
            values = x[rows,:n,2:8].astype("float64")
            l = 10*np.log10((10.**(values/10)).sum(axis=2))
            self.assertEqual(l.size,tab.loc[s,"observed_min"])
            self.assertAlmostEqual(np.median(l),tab.loc[s,"median_db"],delta=1.5e-5)
            np.testing.assert_allclose(l,signals[rows,:n,0],atol=1.5e-5,rtol=0.)
            if n<15:
                self.assertTrue(np.isnan(signals[rows,n:]).all())
            level = l.astype("float32")
            flank = np.maximum(np.median(level[:,:3],1),np.median(level[:,-3:],1))
            ratio = 10.**((level.astype(float)-flank[:,None])/10)
            excess = np.clip(ratio-1.,0.,None).sum(1)/ratio.sum(1)
            measured = excess*ev.loc[rows,"pulse"].to_numpy()
            np.testing.assert_allclose(measured,ev.loc[rows,"burden"].to_numpy(),atol=1.e-10)
            self.assertAlmostEqual(measured.mean(),tab.loc[s,"burden"],places=12)

    def test_noncontiguous_calibration_labels(self):
        from transfer_loso import blend_alpha
        table=pd.DataFrame({"net":[.2,.35,.89,.86],"gb":[.02,.73,.82,.95]})
        target=pd.DataFrame({"y":(.61*table.net+.39*table.gb).to_numpy()},index=[1,4,9,15])
        self.assertAlmostEqual(blend_alpha(table,target),.61,places=14)
        self.assertEqual(blend_alpha(table,target),blend_alpha(table,target.reset_index(drop=True)))
        with self.assertRaises(AssertionError):
            blend_alpha(table.iloc[:-1],target)

    def test_field_events_and_ranks(self):
        meta,_ = read_windows()
        sig = np.load(CACHE/"real_traces.npy",mmap_mode="r")
        p = pd.read_csv(OUT/"withheld_band_pairs.csv")
        oof = pd.read_parquet(OUT/"natural_oof.parquet").set_index("row")
        future = pd.read_parquet(OUT/"late_natural_time.parquet").set_index("row")
        values = pd.read_csv(OUT/"field_ranks.csv").set_index(["subset","method"])
        delta = pd.read_csv(OUT/"field_rank_differences.csv")
        for r in p.itertuples():
            event,ctrl = int(r.event),int(r.control)
            self.assertEqual(meta.wid.iat[event],r.event_wid)
            self.assertEqual(meta.wid.iat[ctrl],r.control_wid)
            a = sig[event,:meta.n_min.iat[event],3]
            b = sig[ctrl,:meta.n_min.iat[ctrl],3]
            self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
            t = a.argmax()
            self.assertTrue(3<=t<len(a)-3 and np.ptp(b)<4)
            left,right = np.median(a[:3]),np.median(a[-3:])
            self.assertTrue(abs(left-right)<6 and a[t]-max(left,right)>=6)
            self.assertLess(a[t]-max(a[t-1],a[t+1]),5)
        use = p.event.isin(future.index)&p.control.isin(future.index)
        self.assertEqual(int(use.sum()),134)
        for label,g in (("all",p),("late",p[use])):
            for k in ("pred","floor_p10","smooth","nmf","score"):
                diff = oof.loc[g.event,k].to_numpy()-oof.loc[g.control,k].to_numpy()
                rate = .5+.5*np.sign(diff.astype(float)).mean()
                self.assertAlmostEqual(rate,values.loc[(label,k),"paired_win"],places=12)
        for d in delta.itertuples():
            a = values.loc[(d.subset,d.a),"paired_win"]
            b = values.loc[(d.subset,d.b),"paired_win"]
            self.assertAlmostEqual(a-b,d.difference,places=12)
            self.assertTrue(-1<=d.lo<=d.hi<=1)

    def test_withheld_signal_timing(self):
        meta,_ = read_windows()
        sig = np.load(CACHE/"real_traces.npy",mmap_mode="r")
        e = pd.read_parquet(OUT/"observed_evidence.parquet")
        idx = e.loc[e.pulse&e.paired,"row"].to_numpy()
        rows = pd.read_csv(OUT/"timing_controls.csv").set_index("site")
        data = []
        for i in idx:
            x = sig[i,:meta.n_min.iat[i]]
            k = x[:,0].argmax()
            shifted = (k+len(x)//2)%len(x)
            hot = x[:,3]-np.median(x[:,3])>=3
            other = np.setdiff1d(np.arange(3,len(x)-3),k)
            data.append([int(hot[k]),int(hot[shifted]),hot[other].mean()])
        self.assertEqual(len(data),3611)
        got = np.asarray(data)
        for k in (0,*sorted(meta.site.iloc[idx].unique())):
            batch = got if not k else got[meta.site.iloc[idx].to_numpy()==k]
            ans = rows.loc[k]
            self.assertEqual(len(batch),ans.n)
            np.testing.assert_allclose(batch.mean(0),ans[["same","shift","interior"]],atol=1e-12)
            self.assertAlmostEqual((batch[:,0]-batch[:,1]).mean(),ans.gain,places=12)

    def test_conditional_coverage(self):
        c = pd.read_csv(OUT/"coverage.csv")
        tables = {"LOSO":"loso_oof","time":"controlled_00"}
        for name,stem in tables.items():
            f = pd.read_parquet(OUT/f"{stem}.parquet")
            for site,g in [(0,f),*f.groupby("site")]:
                rows = c[(c.site==site)&(c.scheme==name)].sort_values("nominal")
                self.assertEqual(len(rows),5)
                last = np.zeros(len(g),float)
                for r in rows.itertuples():
                    q = round(100*r.nominal)
                    a,b = g[f"lo{q}"],g[f"hi{q}"]
                    self.assertTrue(((a>=0)&(a<=g.pred)&(b>=g.pred)&(b<=1)).all())
                    self.assertAlmostEqual(r.coverage,g.y.between(a,b).mean(),places=12)
                    self.assertAlmostEqual(r.width,(b-a).mean(),places=12)
                    self.assertTrue(((b-a)>=last-1.e-12).all())
                    last = (b-a).to_numpy()

    def test_support_changes_and_energy_targets(self):
        _,obs = read_windows()
        x = np.load(CACHE/"late_mix.npy",mmap_mode="r")
        design = pd.read_parquet(CACHE/"late_design.parquet")
        stress = pd.read_parquet(OUT/"support_pairs.parquet")
        order = pd.Index(design.example)
        for trial,g in [("original",design),*stress.groupby("check")]:
            pick = order.get_indexer(g.example)
            self.assertTrue((pick>=0).all() and g.example.is_unique)
            for start in range(0,len(pick),512):
                ids = pick[start:start+512]
                view = x[ids].astype(float)
                base = obs[design.bg.to_numpy()[ids]].astype(float)
                gold = g.iloc[start:start+512]
                if trial=="first_minute":
                    view[:,0] = np.nan
                elif trial=="top_bands":
                    view[:,:,23:] = np.nan
                else:
                    self.assertEqual(trial,"original")
                    np.testing.assert_equal(np.isfinite(view).sum((1,2)),gold.n_valid.to_numpy())
                valid = np.isfinite(view)
                self.assertTrue(np.isfinite(base[valid]).all())
                total = np.nansum(10.**(view/10),(1,2))
                original = np.where(valid,10.**(base/10),0.).sum((1,2))
                expected = gold.y if trial=="original" else gold.target_after
                np.testing.assert_allclose(1-original/total,expected,rtol=0.,atol=5.e-6)
                self.assertTrue(expected[gold.y==0].eq(0).all())

    def test_transfer_views(self):
        checks = pd.read_parquet(OUT/"transfer_comparisons.parquet")
        summary = pd.read_csv(OUT/"transfer_benchmark.csv").set_index(["view","method"])
        actual = pd.read_parquet(OUT/"controlled_00.parquet")
        self.assertEqual(set(checks["view"]),{"original","field","channel"})
        m,_ = read_windows()
        for name,g in checks.groupby("view"):
            self.assertEqual(len(g),len(actual))
            np.testing.assert_array_equal(g.example.to_numpy(),actual.example.to_numpy())
            np.testing.assert_array_equal(g.y.to_numpy(),actual.y.to_numpy())
            np.testing.assert_array_equal(g.bg.to_numpy(),actual.bg.to_numpy())
            if name!="original":
                donors = g.loc[g.y>0,"transfer_source"].to_numpy(int)
                self.assertTrue((donors>=0).all() and m.part.iloc[donors].eq("late").all())
                self.assertFalse((m.site.iloc[donors].to_numpy()==g.site[g.y>0].to_numpy()).any())
            for k in ("Primary","Broader"):
                val = np.sqrt(((g[k]-g.y)**2).mean())
                self.assertAlmostEqual(val,summary.loc[(name,k),"rmse"],places=12)
                self.assertTrue(g[k].between(0,1).all() and g[k+"_score"].between(0,1).all())

    def test_field_weighting_and_table_two(self):
        if not (OUT/"field_weighting.csv").exists():
            self.skipTest("Build both sets of held-station estimates first")
        p=OUT/"transfer_loso"
        weights=pd.read_csv(OUT/"field_weighting.csv").set_index("rule")
        station=pd.read_csv(p/"matched.csv").query("site>0")
        self.assertEqual(station.pairs.sum(),624)
        self.assertEqual(station.days.sum(),372)
        self.assertEqual(station.loc[station.site==7,"pairs"].item(),1)
        self.assertEqual(station.loc[station.site==1,"pairs"].item(),310)
        for name,g in (("all",station),("at_least_5_days",station[station.days>=5])):
            q=weights.loc[name+"_pairs"]
            s=weights.loc[name+"_sites"]
            self.assertEqual(int(q.sites),len(g))
            self.assertEqual(int(s.n),g.pairs.sum())
            for k in ("pred","broader","floor_p10","smooth","change"):
                self.assertAlmostEqual(q[k],np.average(g[k],weights=g.pairs),places=12)
                self.assertAlmostEqual(s[k],g[k].mean(),places=12)
        self.assertTrue(weights.loc["all_pairs","change"]>0)
        self.assertTrue(weights.loc["all_sites","change"]<0)
        self.assertTrue(weights.loc["at_least_5_days_sites","change"]>0)
        self.assertTrue((weights.loc[weights.index.str.startswith("omit_site_"),"change"]>0).all())
        old=pd.read_parquet(OUT/"reference_pairs.parquet").query("scheme=='LOSO' and view=='raw_source'")
        new=pd.concat([pd.read_parquet(p/f"stress_{s:02d}.parquet") for s in PORTS]).query("view=='raw_source'")
        joint=old.merge(new,on=["site","view","example","wid","source_wid","y"],validate="1:1")
        self.assertEqual(len(joint),698)
        tab=pd.read_csv(p/"references.csv").query("view=='raw_source'").set_index("site")
        for sid,g in [(0,joint),*joint.groupby("site")]:
            self.assertEqual(int(tab.loc[sid,"donors"]),g.source_wid.nunique())
            for k in ("broader","floor_p10","pred"):
                actual=np.linalg.norm(g[k].to_numpy()-g.y.to_numpy())/np.sqrt(len(g))
                self.assertAlmostEqual(actual,tab.loc[sid,k],places=12)

    def test_release_support_and_screen(self):
        b=pd.read_csv(OUT/"band_coverage.csv")
        original=b[b.challenge]
        self.assertTrue((b.groupby("site").size()==62).all())
        self.assertTrue((original.groupby("site").size()==25).all())
        self.assertEqual(int(original.valid.sum()),25*1715779)
        self.assertTrue((original.missing==0).all())
        self.assertTrue((b.valid+b.missing==b.rows).all())
        if (OUT/"event_boundaries.csv").exists():
            changed=pd.read_csv(OUT/"event_boundaries.csv")
            self.assertEqual(len(changed),2)
            self.assertTrue(changed.site.eq(1).all() and not changed.donor.any())
            self.assertTrue(changed["map"].eq(changed.round_rise).all())
            np.testing.assert_allclose(changed.sixth_rise_db,3.,atol=1e-5,rtol=0.)
            assert not set(changed.wid)&set(pd.read_parquet(CACHE/"donors.parquet").wid)

if __name__=="__main__":
    unittest.main()
