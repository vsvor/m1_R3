"""Draw the optimized component and its Lambert equal-area radius map.

Run python3 figures/draw_flex.py with NumPy, SciPy and Matplotlib.
All surface calculations are numerical and serve only to illustrate C_f.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.tri import LinearTriInterpolator, Triangulation
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull


OUT = Path(__file__).resolve().parent
INK = "#213B49"
SQ3 = np.sqrt(3)
PI = np.pi


def chamber_radii(points):
    """Sample the radial function every 0.05 degrees in one chamber."""
    # Work in (x, sqrt(3)y, z). Intersecting the orbit hull with the chamber
    # can add vertices on its walls and edges. Include orthogonal projections
    # onto these subspaces. Each is an average over the fixing reflections.
    # Conversely, at a point on a chamber face one can average any supporting
    # normal over its stabilizer, so only projected chamber points are needed.
    x, y, z = points.T
    parts = [points, [[0, 0, z.max()]], [[.2, 0, .2]]]  # Includes O
    for sign in (-1, 1):
        t = (3*x + sign*y)/4
        j = ConvexHull(np.c_[t, z]).vertices
        parts.extend([np.c_[t[j], sign*t[j], z[j]], [[t.max(), sign*t.max(), 0]]])
    j = ConvexHull(points[:, :2]).vertices
    parts.append(np.c_[x[j], y[j], np.zeros_like(x[j])])
    p = np.unique(np.vstack(parts), axis=0)
    hull = ConvexHull(p)
    # Discard the chamber walls through the origin. Central projection onto
    # x+z=1 sends each outer triangle to a triangle on which 1/(x+z) of the
    # original surface point is affine.
    faces = hull.simplices[hull.equations[:, 3] < -1e-8]
    ids, tri = np.unique(faces.ravel(), return_inverse=True)
    x, y, z = p[ids].T
    mesh = Triangulation(y/(x+z), z/(x+z), tri.reshape(-1, 3))
    gauge = LinearTriInterpolator(mesh, 1/(x+z))
    el, az = np.mgrid[0:PI/2:1801j, -PI/6:PI/6:1201j]
    x, y, z = np.cos(az)*np.cos(el), SQ3*np.sin(az)*np.cos(el), np.sin(el)
    # Move query points just inside the mesh to avoid roundoff at the edges.
    eps = 1e-10
    g = gauge((1-eps)*y/(x+z), (1-eps)*z/(x+z) + eps/2)
    if np.ma.is_masked(g) or not np.isfinite(g).all():
        raise ValueError("Incomplete chamber triangulation")
    return 1 / (g.data * (x+z))


def radius(grid, az, el):
    """Fold physical directions into the chamber by its twelve symmetries."""
    a = PI/6 - np.abs((az+PI/6) % (2*PI/3) - PI/3)
    i = np.abs(el)*(grid.shape[0]-1)/(PI/2)
    j = (a+PI/6)*(grid.shape[1]-1)/(PI/3)
    return map_coordinates(grid, [i, j], order=1, mode="nearest")


def render(grid, camera, n=1601):
    """Orthographic depth and shading, with the true silhouette."""
    right, up, view = camera
    # Trace meridians about the viewing axis. Each projected radius grows
    # until the silhouette, so interpolation on this branch gives front depth.
    angle = np.linspace(-PI, PI, 4*n+1)
    s = np.linspace(0, .54, n)
    t = np.linspace(0, PI, 2*n)
    st, ct = np.sin(t), np.cos(t)
    depth = np.empty((len(angle), n))
    edge = np.empty(len(angle))
    for start in range(0, len(angle), 128):
        a = angle[start:start+128, None]
        x, y, z = (v*ct + (b*np.cos(a) + c*np.sin(a))*st
                   for v, b, c in zip(view, right, up))
        radii = radius(grid, np.arctan2(y, x), np.arcsin(z.clip(-1, 1)))
        for i, r in enumerate(radii, start):
            d = r*st
            end = d.argmax()+1
            edge[i] = d[end-1]
            depth[i] = np.interp(s, d[:end], r[:end]*ct[:end])

    x, y = np.meshgrid(*[np.linspace(-.54, .54, n)]*2)
    phi, dist = np.arctan2(y, x), np.hypot(x, y)
    coords = [(phi+PI)*(len(angle)-1)/(2*PI), dist*(n-1)/.54]
    z = map_coordinates(depth, coords, order=1, mode="nearest")
    dy, dx = np.gradient(z, 1.08/(n-1))
    nz = 1 / np.sqrt(1 + dx*dx + dy*dy)
    nx, ny = -dx*nz, -dy*nz
    light = np.clip(-.55*nx + .75*ny + .46*nz, 0, 1)
    highlight = np.maximum(-.31*nx + .44*ny + .84*nz, 0)**36
    shine = .18*highlight + .24*(1-nz)**2.2 + .06*np.maximum(nx, 0)
    color = np.array([.21, .33, .42]) + light[..., None]*[.57, .54, .48]
    color += shine[..., None]
    color[dist > np.interp(phi, angle, edge)] = 1
    return color.clip(0, 1), np.array([np.cos(angle), np.sin(angle)])*edge


def draw_cuts(ax, camera, points, params):
    """Trace the nearly planar patches using vertices close to each cut."""
    _, scale, d, h, k, l = params
    t = k/l
    v, gamma = 2*t/(1+3*t*t), (1-3*t*t)/(1+3*t*t)
    a, b = (d/scale-1)/2, ((v*d+gamma*h)/scale-1)/2
    x, y, z = points.T
    tol = 3e-7
    near = (a-x < tol) | (b-v*(3*x+y)/2-gamma*z < tol)
    p = points[near] / [1, SQ3, 1]
    rot = np.array([[-.5, SQ3/2, 0], [-SQ3/2, -.5, 0], [0, 0, 1]])
    p = np.vstack([p, p*[-1, 1, 1]])
    p = np.vstack([p, p*[1, 1, -1]])
    p = np.vstack([p, p@rot, p@rot.T])
    for sign in (-1, 1):
        for normal in ([sign, 0, 0], [1.5*v, SQ3*v/2, sign*gamma]):
            for u in (normal, rot@normal, rot.T@normal):
                if camera[2]@u > 0:
                    support = p@u
                    proj = p[support > support.max()-tol] @ camera[:2].T
                    j = ConvexHull(proj).vertices
                    ax.plot(*proj[np.r_[j, j[0]]].T, color=INK, lw=.32, alpha=.57)


def draw_map(ax, grid, peak, cmap):
    # Lambert azimuthal equal-area projection, scaled to a unit equator.
    y, x = np.mgrid[-1:1:1401j, -1:1:1401j]
    s = np.hypot(x, y)
    el = PI/2 - 2*np.arcsin(np.minimum(s, 1)/np.sqrt(2))
    field = radius(grid, np.arctan2(y, x), el)
    field[s > 1] = np.nan
    ax.imshow(field, cmap=cmap, vmin=.45, vmax=.53, extent=[-1, 1, -1, 1], origin="lower")
    levels = [v/1000 for v in range(455, 525, 5) if v != 500]
    colors = ["#f8ffff" if v <= .47 or v >= .52 else INK for v in levels]
    ax.contour(x, y, field, levels=levels, colors=colors, linewidths=.32, alpha=.64)
    ax.contour(x, y, field, levels=[.5], colors=INK, linewidths=.7)
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=.55, edgecolor=INK))
    for a in range(0, 360, 30):
        u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        ax.plot(*(u[:, None]*[1, 1.023]), lw=.55, color=INK)
        if a % 90 == 0:
            ax.text(*(u*[1.132, 1.083]), f"{a}°", ha="center", va="center", fontsize=7.6)
    ax.set(xlim=(-1.18, 1.18), ylim=(-1.18, 1.18))
    ax.set_title("(b)  Upper hemisphere", fontsize=10.5, pad=2)
    unit = peak/np.linalg.norm(peak)
    return unit[:2]/np.sqrt(1+unit[2])


def plot(grid, points, params):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "text.color": INK, "xtick.color": INK,
                         "axes.edgecolor": INK, "axes.titlecolor": INK})
    # Place the pale transition exactly at the reference radius 1/2.
    cmap = LinearSegmentedColormap.from_list("relief", [
        (0, "#123367"), (.18, "#21659c"), (.37, "#5ab0c2"), (.51, "#bbe4de"),
        (.625, "#f9f6d9"), (.74, "#f3c06a"), (.85, "#db7435"), (.94, "#a22f20"),
        (1, "#642326")], 1024)
    physical = points/[1, SQ3, 1]
    peak = physical[np.linalg.norm(physical, axis=1).argmax()]
    fig = plt.figure(figsize=(6.5, 3.95))
    left, right = [fig.add_axes([c-3.15/13, .57/3.95, 3.15/6.5, 3.15/3.95])
                   for c in (.25, .75)]
    # Same viewing direction as the truncated ball and the six-apex hull.
    az, el = np.radians([-52, 24])
    view = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
    horizontal = np.array([-np.sin(az), np.cos(az), 0])
    camera = np.stack([horizontal, np.cross(view, horizontal), view])
    body, edge = render(grid, camera)
    left.imshow(body, extent=[-.54, .54, -.54, .54], origin="lower")
    draw_cuts(left, camera, points, params)
    left.plot(*edge, color=INK, lw=.45)
    left.set(xlim=(-.575, .575), ylim=(-.575, .575))
    left.set_title(r"(a)  Optimized body $C_f$", fontsize=10.5, pad=2)
    mapped = draw_map(right, grid, peak, cmap)
    for ax, pos in [(left, camera[:2]@peak), (right, mapped)]:
        ax.plot(*pos, "o", ms=3.7, mec="white", mew=.8, mfc=INK)
        ax.axis("off")

    bar = fig.add_axes([.193, .091, .71, .04])
    bar.imshow(np.linspace(.45, .53, 1024)[None, :], aspect="auto",
               extent=[.45, .53, 0, 1], cmap=cmap)
    bar.set_yticks([])
    ticks = np.arange(45, 54)/100
    bar.set_xticks(ticks, [f"{v:.2f}" for v in ticks])
    bar.tick_params(axis="x", length=2.5, pad=3, width=.6, labelsize=8.7)
    bar.get_xticklabels()[5].set_weight("bold")
    bar.spines[:].set_linewidth(.45)
    bar.axvline(.5, lw=.9, color=INK)
    bar.text(-.04, .5, r"Radius $\rho_f(u)$", transform=bar.transAxes,
             ha="right", va="center", fontsize=9.3)
    fig.savefig(OUT/"flex_radius.pdf", dpi=425, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with np.load(OUT.parent/"hcp_flex/example/wedge.npz") as data:
        params = data["parameters"]
        points = data["points"]/params[1]
    plot(chamber_radii(points), points, params)
