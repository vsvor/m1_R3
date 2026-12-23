"""Construct an integer witness from the relaxed support polytope."""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from pairs import repair
from verify import T, tilt


def build(path, vertices, angle):
    transformed = vertices * [1., np.sqrt(3.), 1.]
    fixed, dist = repair(transformed)
    # The verifier, not this floating correction, decides feasibility.
    pts = np.rint(fixed * (T-2)).astype(np.int64)
    pts[:, 0] = np.maximum(0, pts[:, 0])
    pts[:, 1] = np.clip(pts[:, 1], -pts[:, 0], pts[:, 0])
    pts[:, 2] = np.maximum(0, pts[:, 2])
    pts = np.unique(pts, axis=0)
    hull = ConvexHull(pts / T)
    used, ix = np.unique(hull.simplices.ravel(), return_inverse=True)
    pts = pts[used]
    triangles = ix.reshape(-1, 3).astype(np.int64)
    d = T + 2*int(pts[:,0].max())
    l = 10**9
    k = round(l*np.tan(angle/2)/np.sqrt(3))
    v, c, den = tilt(k, l)
    needed = max(v*(3*x+y) + 2*c*z for x,y,z in pts.tolist()) + den*T - v*d
    h = (needed+c-1)//c
    params = np.array([1,T,d,h,k,l], dtype=np.int64)
    with Path(path).open('wb') as stream:
        np.savez_compressed(stream, points=pts, triangles=triangles, parameters=params)
    return dict(uncorrected_max_distance=float(np.sqrt(dist.max()/3)),
                floating_hull_density=float(hull.volume*8/((d/T)**2*(h/T))))
