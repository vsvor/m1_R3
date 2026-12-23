import os
for t in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[t]='1'
import sys, time
from pathlib import Path
from generate import *
from scipy.interpolate import LinearNDInterpolator
from fast import constraints

def start(p,source):
    T=float(source.open().readline().split()[0])
    raw=np.loadtxt(source,skiprows=1)*np.array([1,sqrt(3),1])/T
    def proj(v):return np.column_stack([v[:,1],v[:,2]])/(v[:,0]+v[:,2])[:,None]
    return (p[:,0]+p[:,2])**-1/LinearNDInterpolator(proj(raw),1/(raw[:,0]+raw[:,2]))(proj(p))
def run(args):
    import generate as g
    g.A,g.F,g.GAMMA=args.A,args.F,asin(sqrt(2/3))-args.delta
    started=time.monotonic()
    rows=args.bands
    p,w=grid(rows)
    n=len(w)
    u=[sqrt(.75)*cos(g.GAMMA),.5*cos(g.GAMMA),sin(g.GAMMA)]
    lim=np.minimum(np.minimum(g.A/p[:,0],g.F/(p@u)),.55)
    r=np.minimum(start(p,args.source),lim)
    if not np.isfinite(r).all():raise ValueError('Invalid interpolation')
    print('bands',rows,'n',n,flush=True)
    edge=np.empty(0,dtype=np.int64)
    step=args.step/rows**2
    scale=1.e6
    for it in range(30):
        ext,violation=constraints(p,r,0.)
        print('iteration',it,'worst',violation,'violating',len(ext),'time',time.monotonic()-started,flush=True)
        if it and (violation<1e-9 or it>=args.iterations):
            # Both ends of each length-D violation are contracted by
            # a factor at most 1/D. D at one end uses its worst partner.
            for _ in range(3):
                if violation<1e-9:break
                i,j=divmod(ext,n)
                q=p*r[:,None]
                ds=np.sum((q[i]+q[j]*[1,-1,1])**2,axis=1)
                scales=np.ones(n)
                np.maximum.at(scales,i,ds);np.maximum.at(scales,j,ds)
                r/=np.sqrt(scales)
                ext,violation=constraints(p,r,0.)
            if violation>1.e-9:raise RuntimeError("Residual conflicts")
            print('quadrature',np.dot(w,r**3)*4,flush=True)
            break
        if it==0:ext=constraints(p,r,args.margin/rows**2)[0]
        edge=np.union1d(edge,ext)
        i,j=divmod(edge,n)
        c=np.einsum('ij,ij->i',p[i],p[j]*[1,-1,1])
        ri,rj=r[i],r[j]
        fi,fj=ri+c*rj,rj+c*ri
        rhs=.5*(1.-fi*ri-fj*rj)
        m=len(edge)
        print('edges',m,'time',time.monotonic()-started,flush=True)
        mat=coo_matrix((np.r_[fi,fj],(np.tile(np.arange(m),2),np.r_[i,j])),shape=(m,n)).tocsr()
        bounds=np.column_stack([np.full(n,-step),np.minimum(lim-r,step)])*scale
        res=linprog(-w*r**2*n*4,A_ub=mat,b_ub=rhs*scale,bounds=bounds,method=args.method,options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8,'ipm_optimality_tolerance':1e-9})
        if not res.success:raise RuntimeError(res.message)
        r+=res.x/scale
        edge=edge[res.ineqlin.residual < scale*1.8/rows**2]
    else:raise RuntimeError('LP stalled')
    write_body(p*r[:,None],args.out)
    print('done',args.out,time.monotonic()-started,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--method',default='highs-ipm')
    ap.add_argument('--bands',type=int,default=480)
    ap.add_argument('--iterations',type=int,default=9)
    ap.add_argument('--step',type=float,default=5.)
    ap.add_argument('--margin',type=float,default=3.)
    ap.add_argument('--A',type=float,default=.45804)
    ap.add_argument('--F',type=float,default=.4525)
    ap.add_argument('--delta',type=float,default=.0218)
    args=ap.parse_args()
    if args.out.exists(): ap.error("Choose a fresh output path")
    if not (1<=args.iterations<=29 and args.bands>=8 and args.step>0 and args.margin>0):
        ap.error("Use --iterations 1..29, --bands >=8 and positive step and margin")
    run(args)
