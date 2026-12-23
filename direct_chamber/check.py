"""Exact density and unit-distance certificate. Requires only Python 3.9+."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def face(a, b, c):
    """Return the oriented plane n dot p = d through a, b, c, with d = det(a, b, c)."""
    x, y, z = a
    u, v, w = b[0]-x, b[1]-y, b[2]-z
    r, s, t = c[0]-x, c[1]-y, c[2]-z
    i, j, k = v*t-w*s, w*r-u*t, u*s-v*r
    return i, j, k, i*x+j*y+k*z


def surface(vertices):
    """Propose outer triangles by an incremental hull in the chamber."""
    faces, neighbors, waiting = {}, {}, {}

    def attach(triangle):
        a, b, c = triangle
        plane = face(a, b, c)
        if plane[3] > 0:
            faces[triangle] = plane
            for edge in ((a, b), (b, c), (c, a)):
                neighbors[edge] = triangle
            return True
        return False

    def assign(points, candidates):
        for p in points:
            x, y, z = p
            for f in candidates:
                i, j, k, d = faces[f]
                if i*x+j*y+k*z > d:
                    waiting.setdefault(f, []).append(p)
                    break

    initial = tuple(vertices[:3])
    require(attach(initial), "Invalid initial triangle")
    assign(vertices[3:], [initial])
    while waiting:
        first, outside = waiting.popitem()
        i, j, k, _ = faces[first]
        p = max(outside, key=lambda v: i*v[0]+j*v[1]+k*v[2])
        x, y, z = p
        # Walk across edges to find all triangles visible from p.
        stack = [first]
        boundary = set()
        while stack:
            f = stack.pop()
            if f not in faces:
                continue
            i, j, k, d = faces[f]
            if i*x+j*y+k*z <= d:
                continue
            del faces[f]
            outside.extend(waiting.pop(f, ()))
            a, b, c = f
            for u, v in ((a, b), (b, c), (c, a)):
                del neighbors[u, v]
                if (v, u) in boundary:
                    boundary.remove((v, u))
                else:
                    boundary.add((u, v))
                    if (v, u) in neighbors:
                        stack.append(neighbors[v, u])
        created = []
        for u, v in sorted(boundary):
            if attach((u, v, p)):
                created.append((u, v, p))
        assign(outside, created)
    return faces.keys()


def diameter_squared(points):
    """Exact maximum over all pairs using a tree of boxes."""
    def build(rows):
        xs, ys, zs = zip(*rows)
        lo = (min(xs), min(ys), min(zs))
        hi = (max(xs), max(ys), max(zs))
        radius = max(x*x + 3*y*y + z*z for x, y, z in rows)
        children = ()
        if len(rows) > 12:
            axis = max(range(3), key=lambda i: hi[i]-lo[i])
            rows = sorted(rows, key=lambda p: p[axis])
            cut = len(rows)//2
            children = build(rows[:cut]), build(rows[cut:])
        return lo, hi, radius, rows, children

    def visit(left, right):
        nonlocal best
        (x, y, z), (X, Y, Z), r, rows, sub = left
        (a, b, c), (A, B, C), s, cols, branches = right
        # The parallelogram identity gives an upper bound from the
        # smallest possible gap between the first and reflected boxes.
        u, v, w = max(0, x-A, a-X), max(0, y+b, -Y-B), max(0, z-C, c-Z)
        if 2*(r+s)-u*u-3*v*v-w*w <= best:
            return
        if left is right and sub:
            visit(sub[0], sub[0])
            visit(sub[1], sub[1])
            visit(sub[0], sub[1])
        elif sub and len(rows) >= len(cols):
            for child in sub:
                visit(child, right)
        elif branches:
            for child in branches:
                visit(left, child)
        else:
            for x, y, z in rows:
                for a, b, c in cols:
                    u, v, w = x+a, y-b, z+c
                    d = u*u + 3*v*v + w*w
                    if d > best:
                        best = d

    best = max(4*(x*x+z*z) for x, y, z in points)
    root = build(points)
    visit(root, root)
    return best


def on_wall(a, b):
    x, y, z = a
    u, v, w = b
    return (z == w == 0 or (x == 3*y and u == 3*v)
            or (x == -3*y and u == -3*v))


def volume_sum(vertices, triangles):
    """Check a single covering of the chamber directions by positive triangles."""
    allowed = set(vertices)
    ray = (17, 2, 13)  # Strictly inside the chamber.
    edges = Counter()
    total = hits = 0
    for a, b, c in triangles:
        require(a in allowed and b in allowed and c in allowed, "Unknown vertex")
        d = face(a, b, c)[3]
        require(d > 0, "Nonpositive determinant")
        total += d
        edges.update(((a, b), (b, c), (c, a)))

        # Cramer's rule for the coordinates of the ray in the frame (a, b, c).
        minimum = min(face(ray, b, c)[3], face(a, ray, c)[3], face(a, b, ray)[3])
        require(minimum != 0, "Test ray lies on an edge")
        hits += minimum > 0

    require(hits == 1, "Test ray must be covered once")
    for (a, b), count in edges.items():
        require(count == edges[b, a] or on_wall(a, b), "Unmatched interior edge")
    return total


def verify(path, exhaustive=False):
    with path.open(encoding="ascii") as f:
        T, X, H, m, n = map(int, next(f).split())
        points = [tuple(map(int, line.split())) for line in f]
    require(T > 0 and m > 0 and n > 0, "Invalid scale or slope")
    require(10*X > 19*T and 2*H > 3*T, "Period too small for distant layers")
    # (x, y, z) represents the physical point (x, sqrt(3)*y, z)/T.
    support = 0
    for x, y, z in points:
        require(x >= 3*abs(y) and z >= 0 and x+z > 0, "Outside chamber")
        require(25*(x*x+3*y*y+z*z) < 9*T*T, "Radius exceeds 3/5")
        require(2*x + T <= X, "In-layer separation failed")
        support = max(support, n*(x+y)+m*z)
    gap = 2*n*X + 3*m*H - 6*support
    require(gap > 0 and gap*gap >= (12*n*n+9*m*m)*T*T, "Sloping separation failed")

    # The farthest image of (a, b, c) from a point in this chamber
    # is (-a, b, -c). Include pairs of distinct images of one row.
    if exhaustive:
        d2 = max((x+a)**2 + 3*(y-b)**2 + (z+c)**2
                 for i, (x, y, z) in enumerate(points)
                 for a, b, c in points[:i+1])
    else:
        d2 = diameter_squared(points)
    require(d2 < T*T, "Diameter too large")

    triangles = surface(points)
    total = volume_sum(points, triangles)
    # Twelve chambers per body and two bodies per period. The common
    # physical volume scale sqrt(3)/T**3 cancels in the ratio.
    density = Fraction(4*total, X*X*H)
    require(density > Fraction(995, 10000), "Density threshold missed")
    print("Chamber vertices excluding the origin", len(points))
    print("Outer triangles", len(triangles))
    print("Maximum squared vertex distance", Fraction(d2, T*T))
    print("Chamber determinant sum", total)
    print("Exact density", density)
    lower = (10**15 * density.numerator - 1) // density.denominator
    print(f"Strict lower bound 0.{lower:015d}")
    return density


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path(__file__).with_name("body.txt"))
    parser.add_argument("--exhaustive", action="store_true",
                        help="evaluate the diameter formula for every pair of chamber rows")
    args = parser.parse_args()
    verify(args.path, args.exhaustive)
