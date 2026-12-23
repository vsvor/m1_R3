"""Optional numerical search for the point file. Run check.py on any new output."""
import argparse
import os
from math import asin, cos, isqrt, pi, sin, sqrt, tan
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.interpolate import LinearNDInterpolator

# Search parameters in orthonormal coordinates. The verifier reconstructs
# the actual spacings from the integer data supplied in the output file.
A = 0.45804
F = 0.4525
GAMMA = asin(sqrt(2/3)) - 0.0218


def grid(rows):
    """One solid-angle quadrature node per latitude/longitude patch."""
    step = pi/(2*rows)
    nodes, weights = [], []
    for i in range(rows):
        t = (i + 0.5)*step
        count = max(1, round(cos(t)*pi/3/step*sqrt(0.75)))
        width = pi/(3*count)
        for j in range(count):
            a = (j+0.5)/count*pi/3 - pi/6
            nodes.append((cos(t)*cos(a), cos(t)*sin(a), sin(t)))
            weights.append(width*(sin(t+step/2)-sin(t-step/2)))
    return np.array(nodes), np.array(weights)


def interpolate(p, old_p, old_r):
    """Interpolate radii in a plane after extending the grid by symmetry."""
    images = []
    for i in range(3):
        angle = i*2*pi/3
        c, s = cos(angle), sin(angle)
        q = old_p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        for x in (1, -1):
            for z in (1, -1):
                images.append(q*[x, 1, z])
    v = np.vstack(images)
    e = np.array([sqrt(0.5), 0, sqrt(0.5)])

    def project(d):
        xy = np.column_stack([d[:, 1], (d[:, 0]-d[:, 2])*sqrt(0.5)])
        return xy/(d @ e)[:, None]

    use = v @ e > 0.4
    fit = LinearNDInterpolator(project(v[use]), np.tile(old_r, 12)[use])
    return fit(project(p))


def constraints(p, r, margin):
    """Collect close pairs initially, then add the worst violation per row."""
    q = p*r[:, None]
    opposite = q*[-1, 1, -1]
    edges = []
    excess = -1.
    for start in range(0, len(p), 128):
        d = cdist(q[start:start+128], opposite, metric="sqeuclidean")
        excess = max(excess, d.max()-1)
        if margin:
            i, j = np.where(d > 1-margin)
            i += start
            edges.append((i*len(p)+j)[i <= j])
        else:
            j = d.argmax(axis=1)
            i = np.flatnonzero(d[np.arange(len(j)), j] > 1+1.e-10)
            a, b = i+start, j[i]
            edges.append(np.minimum(a,b)*len(p) + np.maximum(a,b))
    return np.concatenate(edges), excess


def optimize(rows, margin, step, previous):
    """Linearize volume and squared-distance inequalities in radial increments."""
    p, weights = grid(rows)
    n = len(p)
    print(f"{rows} latitude bands, {n} directions", flush=True)
    u = [sqrt(0.75)*cos(GAMMA), 0.5*cos(GAMMA), sin(GAMMA)]
    limits = np.minimum(np.minimum(A/p[:, 0], F/(p @ u)), 0.56)
    start = 0.5 if previous is None else interpolate(p, *previous)
    r = np.minimum(start, limits)
    edges = np.empty(0, dtype=np.int64)
    scale = 100000.
    for it in range(40):
        extra, violation = constraints(p, r, margin if it == 0 else 0)
        print(f"  Iteration {it:2d}   maximum squared excess {violation:.6g}", flush=True)
        if it and violation < 1.e-9:
            return p, r
        edges = np.union1d(edges, extra)
        i, j = divmod(edges, n)
        c = np.einsum("ij,ij->i", p[i], p[j]*[1, -1, 1])
        fi, fj = r[i]+c*r[j], r[j]+c*r[i]
        rhs = 0.5*(1-fi*r[i]-fj*r[j])
        m = len(edges)
        mat = coo_matrix((np.r_[fi, fj],
                          (np.tile(np.arange(m), 2), np.r_[i, j])), shape=(m,n)).tocsr()
        bounds = np.column_stack([np.full(n, -step), np.minimum(limits-r, step)])
        result = linprog(-weights*r**2*n*4, A_ub=mat, b_ub=rhs*scale, bounds=bounds*scale,
                         method="highs-ipm", options={"primal_feasibility_tolerance":1.e-8,
                                                     "dual_feasibility_tolerance":1.e-8,
                                                     "ipm_optimality_tolerance":1.e-9})
        if not result.success:
            raise RuntimeError(result.message)
        r = r + result.x/scale
        keep = 0.003 if previous is None else max(margin/10, 2.5/rows**2)
        edges = edges[result.ineqlin.residual < scale*keep]
    raise RuntimeError("Search did not converge")


def write_body(points, path):
    T = 10**9
    # Round on a coarser grid so projections onto symmetry walls are integral.
    p = np.rint(points*[1, 1/sqrt(3), 1]*(T-8)/4).astype(np.int64)*4
    x, y, z = p.T
    a, b = (x+y)//4, (x-y)//4
    q = np.vstack([p, np.column_stack([3*a, a, z]), np.column_stack([3*b, -b, z]),
                   [0, 0, z.max()]])
    q = np.unique(np.vstack([q, q*[1, 1, 0]]), axis=0)
    q = q[ConvexHull(q/T).vertices]
    x, y, z = q.T

    # Start the incremental triangulation with the three corner rays.
    corners = []
    for sign in (-1, 1):
        side = q[(x == sign*3*y) & (z == 0)]
        corners.append(tuple(side[side[:, 0].argmax()]))
    corners.append((0, 0, z.max()))
    rest = sorted(set(map(tuple, q)) - set(corners) - {(0,0,0)})

    X = T + 2*int(x.max())
    n = 10**8
    m = round(2*tan(GAMMA)/sqrt(3)*n)
    support = int((n*(x+y)+m*z).max())
    gap = isqrt((12*n*n + 9*m*m)*T*T) + 1
    H = (gap + 6*support - 2*n*X + 3*m-1)//(3*m)
    with path.open("x", encoding="ascii") as f:
        print(T, X, H, m, n, file=f)
        for point in corners + rest:
            print(*point, file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new point file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    coarse = optimize(72, 0.0023, 0.006, None)
    medium = optimize(144, 0.00032, 0.00038, coarse)
    directions, radii = optimize(288, 0.000086, 0.00013, medium)
    write_body(directions*radii[:, None], args.output)
