import unittest
import numpy as np
from arraycal.core import *
from arraycal.sim import *


class Core(unittest.TestCase):
    def test_manifold_against_analytical_quadrature(self):
        a=manifold(nominal(4),[30])
        np.testing.assert_allclose(a[:,0],[1,1j,-1,-1j],atol=1e-13)

    def test_beacon_complex_ambiguity(self):
        p=np.array([1,-1,1j,-1j])
        g=np.array([1,2j,-.8])
        np.testing.assert_allclose(beacon_response(p[:,None]*g*.2j,p),g,atol=1e-12)

    def test_geometry_and_complex_calibration_exact(self):
        base=nominal(5)
        truth=Model([0,.45,1.06,1.55,1.84],[1,.6j,-.7,1.1,.8-.7j])
        angles=np.array([58.,-58.,0.])
        p=np.array([1,1j,-1,-1j])
        y=[p[:,None]*manifold(truth,[a]).T*complex(2,1+j) for j,a in enumerate(angles)]
        m=fit(base,angles,y,[p]*3)
        np.testing.assert_allclose(m.positions,truth.positions,atol=1e-12)
        np.testing.assert_allclose(m.gain,truth.gain,atol=1e-12)
        one=fit(base,angles[2:],y[2:],[p],geometry=False)
        np.testing.assert_allclose(one.gain,truth.gain,atol=1e-12)
        np.testing.assert_allclose(one.positions,base.positions,atol=1e-12)

    def test_phase_wrap_constant_intercept(self):
        base=nominal(4)
        truth=Model([0,.6,1.19,1.79],np.exp(1j*np.array([0,3.1,-3.,2.9])))
        _,x,p=calibrators(np.random.default_rng(8),truth,120)
        m=fit(base,[-58,0,58],x,p)
        np.testing.assert_allclose(m.gain,truth.gain,atol=1e-6)
        np.testing.assert_allclose(m.positions,truth.positions,atol=1e-6)

    def test_covariance_known_sign_and_estimators(self):
        model=nominal()
        rng=np.random.default_rng(3)
        for theta in (-31.,42.):
            x=capture(rng,model,[theta],pilots(rng,256)[:,None],33)
            r=covariance(x);np.testing.assert_allclose(r,r.T.conj(),atol=1e-12)
            grid=np.arange(-72,72.25,.25)
            for alg in ("music","mvdr","bartlett"):
                self.assertLessEqual(abs(select_angle(x,model,grid,alg)-theta),.25)

    def test_two_independent_sources(self):
        rng=np.random.default_rng(229); mod=nominal()
        p=np.stack([pilots(rng,512),pilots(rng,512)],axis=1)
        r=covariance(capture(rng,mod,[-20,29],p,25))
        grid=np.arange(-72,72.25,.25)
        self.assertEqual(peaks(spectrum(r,manifold(mod,grid),"music",2),grid,count=2),[-20.,29.])

    def test_reference_and_geometry_validation(self):
        p=np.array([1,-1,1j,-1j]); y=np.tile(p[:,None],(1,4)); base=nominal(4)
        with self.assertRaises(ValueError):beacon_response(y,np.zeros(len(p)))
        with self.assertRaises(ValueError):beacon_response(np.c_[np.zeros_like(p),y[:,1:]],p)
        with self.assertRaises(ValueError):fit(base,[-4,0,4],[y]*3,[p]*3)
        with self.assertRaises(ValueError):Model([0,.7,.6],[1,1,1])
        with self.assertRaises(ValueError):iq_matrix([[1,1j],[np.nan,0]])
        with self.assertRaises(ValueError):spectrum(np.eye(4),np.ones((4,2)),"music",4)

    def test_reproducible_rng_and_distinct_stream(self):
        a=device(np.random.default_rng(44));b=device(np.random.default_rng(44));c=device(np.random.default_rng(45))
        np.testing.assert_array_equal(a.positions,b.positions)
        self.assertFalse(np.array_equal(a.positions,c.positions))


if __name__=="__main__":
    unittest.main()
