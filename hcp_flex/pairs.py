"""Find all potentially excessive distances in one reflection chamber.

Both paths use the same exhaustive binary subdivision. The verifier uses
integer inputs only. See METHOD.pdf for the identity and the int64 bounds.
"""
import numpy as np


def norm2(p):
    x, y, z = p.T
    return 3 * (x*x + z*z) + y*y


def blocks(points, cutoff, leaf=16):
    """Yield candidate Cartesian products. Pruning never uses floating point
    on the integer path. Indices can repeat because of padding."""
    p = np.ascontiguousarray(points)
    n = len(p)
    length = 1 << (n - 1).bit_length()
    order = (np.arange(length, dtype=np.int64) * n // length)[None, :]
    levels = 0
    # Produce a balanced tree. Splits affect the work only, not validity.
    while order.shape[1] > leaf:
        k = order.shape[1] // 2
        v = p[order]
        ax = (np.ptp(v, axis=1) * [2, 1, 2]).argmax(axis=1)
        coord = v[np.arange(len(v)), :, ax]
        perm = np.argpartition(coord, k, axis=1)
        order = np.take_along_axis(order, perm, axis=1).reshape(-1, k)
        levels += 1
    order = order.ravel()
    x, y, z = p[order].T.copy()
    r = norm2(p[order])
    i = j = np.zeros(1, dtype=np.int64)
    for level in range(levels):
        # Each unordered parent pair gives three or four child pairs.
        a = np.concatenate((2*i, 2*i, 2*i+1, 2*i+1))
        b = np.concatenate((2*j, 2*j+1, 2*j, 2*j+1))
        i, j = a[a <= b], b[a <= b]
        k = length >> (level + 1)
        X, Y, Z, R = [u.reshape(-1, k) for u in (x, y, z, r)]
        # Any m is valid. Here we choose the difference of box midpoints.
        def mid(t):
            return (t.min(1) + t.max(1)) // 2 if t.dtype.kind == 'i' else (t.min(1) + t.max(1)) * 0.5
        l, u, v = mid(X), mid(Y), mid(Z)
        keep = np.empty(len(i), dtype=bool)
        batch = max(1, 262144 // k)
        for lo in range(0, len(i), batch):
            sl = slice(lo, lo + batch)
            f, g = i[sl], j[sl]
            mx, my, mz = l[f] - l[g], u[f] + u[g], v[f] - v[g]
            mm = 3*(mx*mx + mz*mz) + my*my
            dx, dy, dz = (3*mx)[:, None], my[:, None], (3*mz)[:, None]
            lhs = (R[f] - X[f]*dx - Y[f]*dy - Z[f]*dz).max(axis=1)
            rhs = (R[g] + X[g]*dx - Y[g]*dy + Z[g]*dz).max(axis=1)
            keep[sl] = 2*(lhs + rhs) + mm >= cutoff
        i, j = i[keep], j[keep]
        if not len(i):
            return
    leaves = order.reshape(-1, length >> levels)
    for lo in range(0, len(i), 2048):
        yield leaves[i[lo:lo+2048]], leaves[j[lo:lo+2048]]


def all_distances(p, f, g):
    """Distances squared times three in the units of the input."""
    x, y, z = p.T
    def sq(a):
        return a*a
    i, j = f[:, :, None], g[:, None, :]
    return 3*(sq(x[i]+x[j]) + sq(z[i]+z[j])) + sq(y[i]-y[j])


def verify_pairs(p, scale):
    """Check all orbit pairs, including self-pairs. Input already range-checked."""
    if p.dtype != np.int64 or not 0 < scale <= 500000000:
        raise ValueError('invalid pair arithmetic')
    limit = 3 * scale**2
    count = 0
    for f, g in blocks(p, limit):
        d = all_distances(p, f, g)
        if d.max() > limit:
            a, b, c = np.unravel_index(d.argmax(), d.shape)
            raise ValueError(f'diameter violation at {f[a,b]}, {g[a,c]}')
        count += d.size
    return count


def repair(p):
    """Floating discovery only, p in (x, sqrt(3)*y, z) coordinates."""
    worst = np.full(len(p), 3.0)
    for f, g in blocks(p, 3.0 - 1e-11):
        d = all_distances(p, f, g)
        np.maximum.at(worst, f.ravel(), d.max(axis=2).ravel())
        np.maximum.at(worst, g.ravel(), d.max(axis=1).ravel())
    return p * np.sqrt(3 / worst)[:, None], worst
