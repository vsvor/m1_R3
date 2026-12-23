#!/usr/bin/env python3
"""Check a wedge certificate using only integers. Requires NumPy, no optimizer."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path
import numpy as np
from pairs import norm2, verify_pairs

# The coordinates are (X/T, Y/(sqrt(3)*T), Z/T). See METHOD.pdf.
T = 500_000_000
BASELINE = '0.09923620624065686226937583466039388153465'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def det(a, b, c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def tilt(k, l):
    # v=sin(theta)/sqrt(3), c=cos(theta), t=k/l=tan(theta/2)/sqrt(3)
    require(0 < k and 2*k < l, 'tilt parameter')
    return 2*k*l, l*l-3*k*k, l*l+3*k*k


def surface(pts, faces):
    """Verify a positive cycle of radial degree one around the chamber point O."""
    t = T // 5
    p = [(x-t, y, z-t) for x, y, z in pts]
    # Orient every triangle from O. Python integers are unbounded.
    tri = faces.copy()
    total = 0
    for r, (i, j, k) in enumerate(faces.tolist()):
        val = det(p[i], p[j], p[k])
        if not val:
            raise ValueError(f'triangle {r} is degenerate or coplanar with O')
        if val < 0:
            tri[r, 1], tri[r, 2] = k, j
        total += abs(val)
    # It suffices that the multiset of directed edges equals its reversal.
    edge = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    n = len(p)
    require(n < 2**31, 'edge index range')
    require(np.array_equal(np.sort(n*edge[:, 0]+edge[:, 1]),
                           np.sort(n*edge[:, 1]+edge[:, 0])), 'open or misoriented surface')
    del edge
    for ray in [(104729, 130363, 155921), (23, -103, 57), (-6331, 2129, -4001)]:
        count = 0
        for i, j, k in tri.tolist():
            a, b, c = p[i], p[j], p[k]
            x = det(ray, b, c)
            if x < 0:
                continue
            y = det(a, ray, c)
            if y < 0:
                continue
            z = det(a, b, ray)
            if z < 0:
                continue
            if min(x, y, z) == 0:
                break  # ambiguous ray. Start over with the next one.
            count += 1
        else:
            require(count == 1, f'radial degree {count} instead of 1')
            return total, list(ray)
    raise ValueError('all test rays met an edge')


def floor_decimal(f, digits=15):
    # Strict, including the case of a terminating decimal.
    m = (f.numerator * 10**digits - 1) // f.denominator
    return f'{m//10**digits}.{m%10**digits:0{digits}d}'


def fixed_bound(pts, total):
    """Optional extra certificate with v2's exact D and ideal HCP height."""
    D = Fraction('1.9141823096')
    den = D.denominator
    rhs = (D.numerator-den)*T
    for x,y,z in pts:
        if 2*x*den > rhs:
            return None
        # (3X+Y)+2 sqrt(6) Z <= 3(D-1) T
        spare = 3*rhs - (3*x+y)*den
        if spare < 0 or spare**2 < 24*(z*den)**2:
            return None
    # rho^2 = (8/3) (sum of determinants)^2 / (T D)^6
    q = Fraction(8*total**2,3) / (T*D)**6
    r = isqrt((q.numerator * 10**30 - 1)//q.denominator)
    return f'{r//10**15}.{r%10**15:015d}'


def verify(path, target=None, exhaustive=False):
    path = Path(path)
    with np.load(path, allow_pickle=False) as s:
        p, f, meta = (s[a] for a in ('points', 'triangles', 'parameters'))
    for a in (p, f, meta):
        require(a.dtype.kind == 'i' and a.dtype.itemsize == 8, 'expected int64')
    p, f = (np.array(a, dtype=np.int64, order='C', copy=True) for a in (p, f))
    require(meta.shape == (6,), 'parameter vector')
    version, scale, d, h, k, l = map(int, meta)
    require(version == 1 and scale == T, 'unknown format or denominator')
    require(185*T <= 100*d <= 205*T and 147*T <= 100*h <= 170*T, 'layer range')
    require(p.ndim == 2 and p.shape[1] == 3 and len(p) >= 4, 'point array')
    require(f.ndim == 2 and f.shape[1] == 3 and len(f) >= 4, 'face array')
    require(f.min() >= 0 and f.max() < len(p), 'face index')
    require(p.min() >= -3*T//5 and p.max() <= 3*T//5, 'coordinate range')
    x, y, z = p.T
    require(np.all(x >= np.abs(y)) and z.min() >= 0, 'point outside fundamental chamber')
    require(int(norm2(p).max()) <= 27*(T//5)**2, 'outer radius exceeds 3/5')
    require(2*int(x.max()) <= d-T, 'horizontal separator')
    v, c, den = tilt(k, l)
    pts = [tuple(row) for row in p.tolist()]
    gap = v*d + c*h - den*T - max(v*(3*a+b)+2*c*w for a, b, w in pts)
    require(gap >= 0, 'oblique separator')
    # Also include the centre used for cones explicitly. No assumption that
    # the triangulation is a genuine convex hull is necessary.
    O = (T//5, 0, T//5)
    require(2*O[0] <= d-T and (3*v+2*c)*O[0] <= v*d+c*h-den*T, 'centre')
    pp = np.vstack([p, np.array(O, dtype=np.int64)])
    if exhaustive:
        # Simple independent option. Quadratic time.
        for a, b, w in pp:
            ds = 3*((a+pp[:,0])**2+(w+pp[:,2])**2)+(b-pp[:,1])**2
            require(int(ds.max()) <= 3*T*T, 'diameter violation')
        tested = len(pp)**2
    else:
        tested = verify_pairs(pp, T)
    total, ray = surface(pts, f)
    lower = Fraction(4*total, 3*d*d*h)
    if target is not None:
        require(lower > Fraction(str(target)), f'does not prove > {target}')
    return dict(valid=True, strict_lower_bound=floor_decimal(lower),
                rational_density_lower_bound=str(lower),
                beats_v2=lower > Fraction(BASELINE)+Fraction(1, 10**41),
                fixed_v2_geometry_bound=fixed_bound(pts+[O], total),
                point_count=len(p), triangles=len(f), determinant_sum=str(total),
                degree_one_ray=ray, pair_mode='full' if exhaustive else 'integer tree',
                leaf_evaluations_including_padding=tested,
                horizontal_spacing=str(Fraction(d,T)), layer_height=str(Fraction(h,T)),
                tilt_parameter=str(Fraction(k,l)), denominator=T,
                certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('certificate', nargs='?', default='example/wedge.npz')
    a.add_argument('--target', help='strict decimal or rational threshold')
    a.add_argument('--exhaustive', action='store_true', help='quadratic pair check')
    args = a.parse_args()
    print(json.dumps(verify(args.certificate, args.target, args.exhaustive), indent=2))
