# A ceiling with fixed spacings and fixed separating directions

This ceiling is for the symmetric construction in the supplied certificate.
It is **not** an upper bound on the unrestricted density problem.
Run `python3 check_upper.py` with `upper.json` beside it. No numerical solver,
original point list or external package is required.

Use coordinates in which (x,y,z) represents the physical point (x,√3 y,z).
Thus the original file's vertex rows are divided by T, and
the squared norm is x²+3y²+z². Put

    T = 10^9, X = 1916079992, H = 1551253300,
    m = 155972305, n = 10^8, M = 87813793542779580.

Let D be the closed convex hull of an arbitrary occupied part of one chamber,
including the origin. Assume that it and its symmetry images together have
diameter ≤ 1, and that the fixed horizontal and sloping normals give
support gaps ≥ 1 as in the supplied construction. D is contained in

    z ≥ 0, x ≥ 3|y|, x ≤ (X−T)/(2T), n(x+y)+mz ≤ M/T.

Indeed, the exact sloping condition with peak support h is
2nX + 3mH − 6Th ≥ T√(12n²+9m²), so h ≤ M/T by the check on M.
M is enlarged by n from the original peak, allowing its rounding slack.
The origin satisfies the inequalities and is within distance one of every
chamber point: comparing (x,y,z) with (−x,y,−z) gives x²+z² ≤ 1/4.
Since |y| ≤ x/3, each coordinate has absolute value at most 1/2.
The original body may have had holes or been nonconvex; taking its convex
hull in this comparison only increases its volume. The physical Jacobian
√3 cancels in the density, so the density is at most 24 T³ vol(D)/(X²H),
where all volumes below use the coordinates stated above.

## Reference polytope and mixed volume

The reference polytope C is the convex hull of 0 and the list of integer
vertices divided by U = scale. The checker validates outward supporting
triangles (a,b,c) of its non-wall surface. The normal-area vector is
s = ((b−a) × (c−a))/(2U²), with integer rows a,b,c. Every listed vertex
and the origin are in the corresponding closed inner half-space.
The triangle cones each have positive determinant. Directed edges cancel
except on chamber walls, and the ray (17,2,13) crosses precisely one cone
interior and no cone edge. Projecting the triangles onto x+z=1, the
coverage is therefore exactly one away from edges, by constancy of
multiplicity across interior edges. These supporting triangles cover the
outer boundary of C up to area zero; other faces are on chamber walls.
In particular vol(C) = Σ det(a,b,c)/(6U³).

Pick a point p_i in D maximizing s_i · p_i for each triangle.
The chamber wall contributions to the mixed-volume integral vanish
because 0 belongs to D. The first Minkowski inequality yields

    Q = Σ s_i · p_i = 3 V(C,C,D) ≥ 3 vol(C)^(2/3) vol(D)^(1/3).

For example this follows by differentiating the Brunn–Minkowski lower
bound for vol(C+tD) at 0: each facet of C contributes its area times
the support of D at the unit outer normal, with edge and vertex terms
of higher order. Hence vol(D) ≤ Q³/(27 vol(C)²).

## Exact dual certificate

Let S = diag(1,−1,1). Reflection of p_j to −S p_j is a symmetry.
For any covector t=(a,b,c) with a²+b²/3+c² ≤ 1, the diameter condition
implies t · (p_i + S p_j) ≤ 1. The rows of pairs are (i,j,w,a,b,c);
the actual covector is (a,b,c)/10¹² and the nonnegative weight is w/10¹⁵.
The rows of planes are (i,j,w), for vertex variable p_i and the indicated
one of the following inequalities, again weighted by w/10¹⁵:

    0  x ≤ (X−T)/(2T)
    1  x + y + (m/n)z ≤ M/(nT)
    2  −x + 3y ≤ 0
    3  −x − 3y ≤ 0
    4  −z ≤ 0.

After summation, write the resulting inequality as Σ u_i · p_i ≤ B.
Then Q ≤ B + Σ ||s_i−u_i||₁/2, using the coordinate bounds.
The checker evaluates all quantities with integers and rational numbers.
The reference vertices, directions and weights came from numerical
optimization, but no approximate feasibility or LP optimality is assumed.
