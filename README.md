# Unit-distance avoidance in three dimensions

[**Read the paper (v5)**](article_v5.pdf) · [LaTeX source](article_v5.tex) · [Supporting-plane search](hcp_flex/README.md) · [Radial search](direct_chamber/README.md)

There is an open periodic subset of $\mathbb{R}^3$ containing no two points at distance one, with density greater than **0.099502216882844**. The [integer certificate](hcp_flex/example/wedge.npz) proves

$$
m_1(\mathbb{R}^3) \ge
\frac{17711541608994996761701549}{178001477392697784017339526} > 0.099502216882844.
$$

Both experiments place a polyhedral body and its central inversion in alternating triangular layers. They exploit the same twelve symmetries and allow the spacings and separating planes to vary.

- **Radial search** ([v4](article_v4.pdf), Sections 3–4 of v5) chooses how far the body extends along sampled rays. The [point list](direct_chamber/improved.txt) gives a density of about 0.09950218394515193.
- **Supporting-plane search** (Section 5 of v5) moves one support limit outward and the opposite limit inward by the same amount. It then corrects any excessive distances and rounds the vertices. The fraction above counts tetrahedra inside the resulting convex hull. It exceeds the radial construction’s exact density by about $3.29377\times10^{-8}$.

## Verify the strongest lower bound

Use Python 3.10 or later with NumPy 1.24 or later. From the repository root, run

```sh
cd hcp_flex
python3 verify.py example/wedge.npz --target 0.099502216882844
```

The [verifier](hcp_flex/verify.py) checks the integer data directly. It should report 602,735 chamber points, 1,205,466 triangles and the fraction above in `rational_density_lower_bound`. The [independent diameter scan](hcp_flex/example/audit.json) covers all 181,645,644,216 unordered pairs, including self-pairs and the cone centre.

### Supporting-plane comparisons

| Certificate | Placement | Strict lower bound |
| --- | --- | ---: |
| [fixed.npz](hcp_flex/example/fixed.npz) | Regular HCP at horizontal spacing 1.9141823096 | 0.099445727592794 |
| [fixed.npz](hcp_flex/example/fixed.npz) | Same body with spacings and tilt fitted after rounding | 0.099445905018691 |
| [small.npz](hcp_flex/example/small.npz) | Small flexible example | 0.099495326254468 |
| [wedge.npz](hcp_flex/example/wedge.npz) | Flexible search with 1,100 latitude bands | **0.099502216882844** |

In `hcp_flex/`, run `python3 verify.py example/fixed.npz` to obtain the first two rows as `fixed_v2_geometry_bound` and `strict_lower_bound`. For the small example, run `python3 verify.py example/small.npz --exhaustive`.

The [method note](hcp_flex/METHOD.pdf) explains the search and proof. The [reproduction instructions](hcp_flex/README.md) cover rebuilding the certificate from the saved supports with SciPy and running the independent C++ diameter check. The main verification requires neither step.

## Radial search and restricted upper bounds

To verify the radial construction and the upper bounds with Python 3.9 or later, start at the repository root and run

```sh
cd direct_chamber
python3 check.py improved.txt
python3 upper/check_both.py
```

Both checks use only the standard library. For a faster lower-bound check on Linux with a C++17 compiler supporting `__int128`, use `python3 fast_check.py improved.txt` in the same directory. Allow several GB of memory. Verification does not require rerunning the numerical search.

The radial check reports 422,779 chamber points, 844,715 outer triangles and the exact density $66674272124561865164205915041 / 670078479496634757817092608000$. The [radial certificate notes](direct_chamber/direct_chamber.pdf) describe the distance and volume checks.

The upper bounds apply only to the two-site arrangements in Section 6 of v5. Each body must have diameter at most one and satisfy the prescribed directional gaps. In the symmetric case the second body is the central inversion of the first, which has all twelve chamber symmetries.

| Parameters | Strict lower bound | Upper bound (symmetric) | Upper bound (two bodies) |
| --- | ---: | ---: | ---: |
| [Original spacings and normals](direct_chamber/body.txt) with the [refined body](direct_chamber/fixed.txt) | 0.099502096091190 | 0.099557016219805 | 0.099594 |
| [Improved parameters](direct_chamber/improved.txt) | 0.099502183945151 | 0.099590900057258 | 0.099630 |

**These upper bounds apply neither to the new `wedge.npz` placement nor to unrestricted $m_1(\mathbb{R}^3)$.**

## Earlier HCP construction

The [original construction (v3)](article_v3.pdf) starts from a truncated ball at each centre of a hexagonal close packing (HCP). Six unpaired neighbour directions leave room for six apices. Adding auxiliary balls gives a [certified density](certificates/) above **0.0990344**. Sweeping the balls along the apex directions gives a further strict increase. The value **0.09903830** for the swept body is a numerical estimate. The appendices of v5 retain the geometric proofs.

![The truncated ball and its convex hull with six apices](figures/truncated_and_hull.png)

*The HCP truncated ball (left) and its convex hull with six apices (right).*

## Higher dimensions

The research note [Unpaired contacts in dense sphere packings](unpaired-contacts.pdf) ([LaTeX source](unpaired-contacts.tex)) explains how a contact without an opposite neighbour can leave room to enlarge a truncated ball. Section 7 of [the paper](article_v5.pdf) summarizes the examples in dimensions 4–24.

## Use of AI

The results presented in this repository were developed with the assistance of GPT-6.3 Astra. 

## Reference

Belova, E., & Voronov, V. (2026). Improving the density of unit-distance-avoiding sets in R^3 via hexagonal close packing. https://doi.org/10.5281/zenodo.25578473
