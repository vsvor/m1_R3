"""Support-plane search in a 1/12 chamber. Only verify.py certifies the result."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

R3 = np.sqrt(3.)
THETA0 = np.arcsin(1/R3)
A0 = .4570911548
CENTRE = np.array([.2, 0., .2])


def rows(n):
    # Number of positive azimuths on each latitude. Include chamber edges.
    return np.maximum(1, np.rint((n/3)*np.sin(np.arange(1,n+1)*(np.pi/2/n))).astype(int))


def grid(n):
    sizes = rows(n)
    az = np.concatenate([np.arange(1, m+1)*(np.pi/6/m) for m in sizes])
    theta = np.arange(1,n+1)*(np.pi/2/n)
    t = np.repeat(theta, sizes)
    pairs = np.column_stack([np.sin(t)*np.cos(az), np.sin(t)*np.sin(az), np.cos(t)])
    # x-axis has its own horizontal separating plane, so omit it.
    t = np.r_[0., theta[:-1]]
    middle = np.column_stack([np.sin(t), np.zeros_like(t), np.cos(t)])
    return middle, pairs


def interpolate(old_n, old_offsets, new_n):
    """Prolong a saved solution by interpolating in latitude and azimuth."""
    old_sizes = rows(old_n)
    if sum(old_sizes) != len(old_offsets):
        raise ValueError('offset count does not match saved mesh')
    if old_n == new_n:
        return old_offsets.copy()
    off = np.r_[0, old_sizes.cumsum()]
    bands = [np.array([0., 0.])] + [np.r_[0., old_offsets[a:b]] for a,b in zip(off,off[1:])]
    result = []
    for j,m in enumerate(rows(new_n), 1):
        az = np.arange(1,m+1) / m
        def value(i):
            row = bands[i]
            return np.interp(az, np.linspace(0,1,len(row)), row)
        i, r = divmod(j*old_n, new_n)
        result.append(value(i) if not r else (1-r/new_n)*value(i)+(r/new_n)*value(i+1))
    return np.concatenate(result)


def polytope(normals, heights):
    """Polar hull => primal vertices, face areas and oblique first moment."""
    shifted = heights - normals @ CENTRE
    if shifted.min() <= 0:
        raise ValueError('lost strict polar centre')
    dual = ConvexHull(normals/shifted[:,None])
    vertices = CENTRE - dual.equations[:,:3] / dual.equations[:,3:]
    facets = dual.simplices
    i,k = np.nonzero(dual.neighbors > np.arange(len(vertices))[:,None])
    j = dual.neighbors[i,k]
    a,b = facets[i,(k+1)%3], facets[i,(k+2)%3]
    # An oriented primal edge belongs to face a and its reverse to b.
    left, right = vertices[i], vertices[j]
    sign = np.sign(np.einsum('ij,ij->i', np.cross(normals[a], normals[b]), right-left))
    cnt = np.bincount(facets.ravel(), minlength=len(heights))
    centre = np.column_stack([np.bincount(facets.ravel(), np.repeat(v,3),
                              minlength=len(heights)) for v in vertices.T])
    centre /= np.maximum(cnt, 1)[:,None]
    areas = np.zeros(len(heights))
    moment = np.zeros(3)
    for face, orient in ((a,sign), (b,-sign)):
        p = centre[face]
        ar = orient*.5*np.einsum('ij,ij->i', normals[face], np.cross(left-p, right-p))
        areas += np.bincount(face, ar, minlength=len(heights))
        sel = face == 4
        moment += (ar[sel,None]*(left[sel]+right[sel]+p[sel])).sum(axis=0)/3
    return vertices, areas, moment


class Model:
    def __init__(self, n, geometry='free'):
        middle, pairs = grid(n)
        self.n = n
        self.geometry = geometry
        self.m = len(pairs)
        self.normals = np.vstack(([0,0,-1],[-.5,R3/2,0],[-.5,-R3/2,0],
                                  [1,0,0],[0,0,1],middle,pairs,pairs*[1,-1,1]))
        self.heights = np.r_[0.,0.,0.,0.,0.,np.full(len(middle)+2*self.m,.5)]

    def initial(self, seed=None):
        if seed is None:
            return np.r_[A0, A0, THETA0/4, np.zeros(self.m)]
        return np.r_[float(seed['a']), float(seed['b']), float(seed['theta'])/4,
                     interpolate(int(seed['n']), seed['offsets'], self.n)]

    def bounds(self):
        if self.geometry == 'fixed':
            geom = [(A0,A0), (A0,A0), (THETA0/4,THETA0/4)]
        elif self.geometry == 'equal':
            geom = [(.435,.49), (A0,A0), (THETA0/4,THETA0/4)]
        elif self.geometry == 'free':
            geom = [(.43,.49), (.42,.49), (.13,.185)]
        else:
            raise ValueError('unknown geometry')
        return geom + [(-.08,.08)] * self.m

    def evaluate(self, x, output=False):
        a, b, theta = x[0], x[1], 4*x[2]
        if self.geometry == 'equal':
            b = a
        s, c = np.sin(theta), np.cos(theta)
        N, h, m = self.normals, self.heights, self.m
        N[4] = [R3*s/2, s/2, c]
        h[3:5] = [a,b]
        h[-2*m:-m] = .5+x[3:]
        h[-m:] = .5-x[3:]
        vertices, areas, moment = polytope(N,h)
        vol = h @ areas / 3
        d = 1+2*a
        height = (1+2*b-s*d/R3)/c
        rho = vol*12/(R3/2*d*d*height)
        if output:
            state = dict(n=self.n, a=a, b=b, theta=theta, offsets=x[3:].copy())
            return vertices, state, float(rho)
        ga = areas[3]/vol-4/d+2*s/(R3*c*height)
        gb = areas[4]/vol-2/(c*height)
        gt = -moment @ np.array([R3*c/2, c/2, -s])/vol + d/(R3*height) - s/c
        if self.geometry == 'equal':
            ga, gb = ga+gb, 0.
        gradient = np.r_[ga, gb, 4*gt, (areas[-2*m:-m]-areas[-m:])/vol]
        return -np.log(rho), -gradient

    def solve(self, seed, maxiter, callback=None):
        result = minimize(self.evaluate, self.initial(seed), jac=True, method='L-BFGS-B',
                          bounds=self.bounds(), callback=callback,
                          options=dict(ftol=4e-13, gtol=1e-9, maxiter=maxiter, maxcor=12))
        v, state, rho = self.evaluate(result.x, output=True)
        report = dict(n=self.n, geometry=self.geometry, iterations=int(result.nit),
                      stop_reason=str(result.message), planes=len(self.heights),
                      relaxed_score=rho, a=float(state['a']), b=float(state['b']),
                      angle_degrees=float(np.degrees(state['theta'])))
        return v, state, report
