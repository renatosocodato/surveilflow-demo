import unittest
import numpy as np
from surveilflow import example, system, solve, TOL

class TestDemo(unittest.TestCase):
    def test_manufactured_solution(self):
        for n in (16,64,128):
            for dt in (.1,1.):
                out=example(n,dt)
                self.assertEqual(out['nonzeros'],8*n)
                self.assertLess(out['max_error'],1e-10)
                self.assertLessEqual(out['trace'][-1]['residual'],TOL)

    def test_all_jacobian_columns(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=32)
        f,J=system(x*0.1,x**2,0.3)
        h=1e-5
        fd=np.column_stack([(f(x+h*v)-f(x-h*v))/(2*h) for v in np.eye(len(x))])
        np.testing.assert_allclose(J(x).toarray(),fd,atol=2e-9,rtol=1e-8)

    def test_damping(self):
        t=example()['trace']
        self.assertEqual([r['alpha'] for r in t[:-1]],[.125,.5,1,1,1,1])
        self.assertEqual(sum(r['rejected'] for r in t),4)
        self.assertTrue(all(b['residual']<a['residual'] for a,b in zip(t,t[1:])))

    def test_unforced_energy(self):
        # Periodic forward differences give the same quadratic form as -L.
        def energy(x):
            u,s=x.reshape(2,-1)
            grad=lambda y: len(y)*(np.roll(y,-1)-y)
            return np.mean(.001*grad(u)**2+.003*grad(s)**2+.25*u**4+.5*s**2-.5*u*s)
        old=np.random.default_rng(17).normal(size=128)
        new,_=solve(old,np.zeros_like(old),.1)
        self.assertLess(energy(new),energy(old))

    def test_stop_without_false_success(self):
        with self.assertRaises(RuntimeError):
            solve(np.zeros(16),np.ones(16),.1,max_steps=0)
        with self.assertRaises(ValueError):
            system(np.zeros(16),np.ones(16),0)

if __name__=='__main__':
    unittest.main()
