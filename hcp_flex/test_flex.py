"""Run with python -m unittest -v test_flex.py from this folder."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from numpy.testing import assert_allclose
from pairs import blocks, all_distances, verify_pairs, repair
from verify import verify, T
from optimize import Model

ROOT = Path(__file__).parent


class TestFlex(unittest.TestCase):
    def test_symmetry(self):
        rng = np.random.default_rng(42)
        t = rng.random((2,4000)) * np.pi/2
        a = rng.uniform(-np.pi/6, np.pi/6, size=t.shape)
        v = np.stack([np.cos(t)*np.cos(a), np.cos(t)*np.sin(a), np.sin(t)],axis=-1)
        p,q = v*rng.uniform(.1,.56,size=(*t.shape,1))
        mx = np.zeros(len(p))
        for j in range(3):
            phi = 2*np.pi*j/3
            rot = np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
            ref = np.array([[.5,np.sqrt(.75)],[np.sqrt(.75),-.5]])
            for m in (rot,rot@ref):
                for sign in (-1,1):
                    other = np.c_[q[:,:2]@m.T,sign*q[:,2]]
                    mx = np.maximum(mx,np.linalg.norm(p-other,axis=1))
        assert_allclose(mx,np.linalg.norm(p+q*[1,-1,1],axis=1),atol=1e-14)

    def test_pruning(self):
        rng = np.random.default_rng(489)
        for size in (9,31,128,571,923):
            pts = rng.integers([-1,-1,-1],[2,2,2],size=(size,3),dtype=np.int64)
            pts = pts * 30000000 + rng.integers(-260000000,260000000,size=pts.shape,dtype=np.int64)
            x,y,z = pts.T
            exact = (3*(x[:,None]+x)**2+(y[:,None]-y)**2+3*(z[:,None]+z)**2)
            for threshold in [3*T*T, int(exact.max()), int(exact.max())+1, 1]:
                covered = np.zeros_like(exact,dtype=bool)
                for f,g in blocks(pts, threshold):
                    i,j = f[:,:,None],g[:,None,:]
                    self.assertTrue(np.array_equal(all_distances(pts,f,g),exact[i,j]))
                    covered[i,j] = True
                self.assertFalse(np.any((exact>=threshold)&~(covered|covered.T)))
            _, worst = repair(pts/T)
            assert_allclose(worst,np.maximum(3, exact.max(axis=1)/float(T*T)),rtol=2e-14)

    def test_edge_case(self):
        p = np.array([[0,0,T//2]],dtype=np.int64)
        verify_pairs(p,T)
        p[0,2] += 1
        with self.assertRaisesRegex(ValueError,'diameter'):
            verify_pairs(p,T)

    def test_gradient(self):
        model = Model(19)
        x = model.initial()
        rng = np.random.default_rng(31415)
        x[3:] += rng.normal(scale=.0007,size=len(x)-3)
        g = model.evaluate(x)[1]
        for _ in range(5):
            d = rng.normal(size=len(x))
            h = 1e-7
            fd = (model.evaluate(x+h*d)[0]-model.evaluate(x-h*d)[0])/(2*h)
            self.assertAlmostEqual(fd,g@d,places=6)

    def test_example(self):
        p = ROOT/'example/small.npz'
        fast = verify(p, '0.09949')
        slow = verify(p, exhaustive=True)
        self.assertEqual(fast['rational_density_lower_bound'],slow['rational_density_lower_bound'])
        with self.assertRaisesRegex(ValueError,'does not prove'):
            verify(p, '0.1')

    def test_corruptions(self):
        with np.load(ROOT/'example/small.npz') as s:
            data = dict(s)
        with TemporaryDirectory() as d:
            out = Path(d)/'bad.npz'
            for key, update, msg in [
                ('triangles', lambda a:a[:-1], 'open'),
                ('triangles', lambda a:np.vstack((a,a)), 'degree'),
                ('points', lambda a:np.vstack((a,[-1,0,0])), 'chamber'),
                ('parameters',lambda a:a-[0,0,10000000,0,0,0], 'horizontal'),
                ('parameters',lambda a:a-[0,0,0,10000000,0,0], 'oblique')]:
                modified = dict(data)
                modified[key] = update(data[key])
                np.savez(out, **modified)
                with self.assertRaisesRegex(ValueError,msg):
                    verify(out)


if __name__ == '__main__':
    unittest.main()
