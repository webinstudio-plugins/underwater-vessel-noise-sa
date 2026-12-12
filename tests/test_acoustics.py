"""CPU-only, synthetic and released-SA tests. Does not require either competition CSV."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import unittest
from common import *
from features import feature_block, acoustic_features
from mixture_sim import add_reference, cpa_component, mask_background, planned_shares
from eda_acoustics import extract_runs, assign_blocks

class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.rng = rng_for(912)
        self.x = self.rng.normal(70,9,(24,15,25))
        self.x[::2,5] = np.nan
        self.x[1::3,:,23:] = np.nan
        self.x[2::4,6:9,3] = np.nan

    def test_cpu(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        self.assertEqual(SEED,42)

    def test_bands(self):
        self.assertEqual(len(BANDS),25)
        self.assertEqual(BANDS[2:8],["TOL_50.1","TOL_63.1","TOL_79.4","TOL_100","TOL_125.9","TOL_158.5"])
        self.assertEqual(BANDS[-1],"TOL_7943.3")

    def test_mixing(self):
        p = np.linspace(.0001,.9999,len(self.x))
        p[0] = 0.
        v = self.rng.uniform(0,100,self.x.shape)
        v[~np.isfinite(self.x)] = 1.e100
        mix,y,b,a = add_reference(self.x,v,p)
        np.testing.assert_array_equal(np.isfinite(mix),np.isfinite(self.x))
        np.testing.assert_allclose(mix[0],self.x[0],atol=1e-12)
        np.testing.assert_allclose(np.nan_to_num(energy(mix)),b+a,rtol=1e-11)
        np.testing.assert_allclose(a.sum((1,2))/np.nansum(energy(mix),(1,2)),p,atol=1e-12)
        np.testing.assert_allclose(y,p,atol=1e-12)
        with self.assertRaises(ValueError):
            add_reference(self.x,v,np.ones(len(self.x)))

    def test_baseline_definition(self):
        z = self.x.copy()
        z[1,1:12,5] = np.nan
        out = feature_block(z)
        for i,mat in enumerate(energy(z)):
            valid = np.isfinite(mat)
            for q,name in zip([0,.1,.2],["floor_min","floor_p10","floor_p20"]):
                floor = sum(np.quantile(a[np.isfinite(a)],q)*np.isfinite(a).sum()
                            for a in mat.T if np.isfinite(a).any())
                self.assertAlmostEqual(out[name][i],1-floor/mat[valid].sum(),places=6)

    def test_controlled_rank_one(self):
        e = np.ones((1,15,25))*10.
        e[:,4:11] += np.array([1.,3.,7.,11.,7.,3.,1.])[None,:,None]*np.arange(1,26)
        e[:,1,:] = np.nan
        expected = 1-10*np.isfinite(e).sum()/np.nansum(e)
        out = feature_block(levels(e))
        self.assertAlmostEqual(out.nmf[0],expected,places=4)
        self.assertAlmostEqual(out.floor_min[0],expected,places=6)
        bg,v,m = feature_block(levels(e),components=True)
        np.testing.assert_allclose((bg+v)*energy(m),np.nan_to_num(e),atol=1e-9)
        assert np.min(bg)>=-1e-12 and np.min(v)>=0

    def test_per_window_operations(self):
        a = acoustic_features(self.x,7)
        b = acoustic_features(self.x[::-1],13).iloc[::-1]
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=2.e-6)
        gain = self.rng.normal(0,50,(len(self.x),1,1))
        c = acoustic_features(self.x+gain)
        np.testing.assert_allclose(a,c,rtol=5.e-6,atol=5.e-5)
        z = np.full((4,15,25),75.)
        z[1,:,:20] = np.nan
        z[2,:14] = np.nan
        z[3,5:10,10:] = np.nan
        f = feature_block(z)
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        np.testing.assert_allclose(f[["nmf","smooth","floor_p10"]],0.,atol=1e-6)

    def test_cpa_and_support(self):
        a = rng_for(121)
        b = rng_for(121)
        ref,tau,_,_ = cpa_component(a,60)
        np.testing.assert_array_equal(ref,cpa_component(b,60)[0])
        np.testing.assert_allclose(ref.sum((1,2)),1.)
        assert np.all(ref>=0) and ((tau>14)|(tau<0)).any()
        x,fs,_ = mask_background(a,np.ones((256,15,25)))
        self.assertTrue(np.isnan(x[fs==12000,:,23:]).all())
        self.assertTrue(np.isfinite(x[fs==12000,:,22]).any(1).all())
        self.assertEqual((planned_shares(a,1000)==0).sum(),300)

    def test_never_bridge_a_gap(self):
        t = pd.date_range("2023-03-11",periods=45,freq="min").delete(14)
        g = pd.DataFrame({"t":t,"recorder":"a","sample_rate_hz":48000,"site":"1 test","src_file":"example"})
        ok = np.ones(len(g),dtype=bool)
        x = self.rng.normal(70,9,(len(g),25))
        m,z,lengths = extract_runs(g,x,ok,1,1)
        np.testing.assert_array_equal(lengths,[14,30])
        self.assertEqual(len(m),2)
        np.testing.assert_allclose(z[0],x[14:29],rtol=1e-6)
        ok[29] = False
        m,z,_ = extract_runs(g,x,ok,1,1)
        self.assertEqual(len(m),1)

    def test_partitions(self):
        if not (CACHE/"windows.parquet").exists():
            self.skipTest("Requires audit outputs")
        m,x = read_windows()
        assert m.wid.is_unique
        self.assertEqual(set(m.site),set(SITES))
        self.assertEqual(set(m.loc[m.n_min<15,"site"]),set(SHORT))
        self.assertTrue(np.isnan(x[(m.n_min==13).to_numpy(),13:]).all())
        for s,g in m.groupby("site"):
            self.assertTrue((g.start.diff().dropna()>=pd.Timedelta(minutes=15)).all())
            for a,b in (("fit","cal"),("cal","late")):
                self.assertGreaterEqual(g.start[g.part==b].min()-g.start[g.part==a].max(),pd.Timedelta(minutes=75))

if __name__=="__main__":
    unittest.main()
