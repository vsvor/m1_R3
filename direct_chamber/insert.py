#!/usr/bin/env python3
"""Insert feasible vertices near hull-facet centres; verify separately with check.py.

This is a floating-point search, not a proof. It maintains the original
periods and separating-plane normal, and does not assume that barycentric
volume proxies are true gains. Needs NumPy, SciPy and a C++17 compiler.
Example: python insert.py body.txt improved.txt --passes 2
"""
import argparse
import ctypes as ct
from math import sqrt
import os
from pathlib import Path
import subprocess
import tempfile
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from scipy.spatial import ConvexHull

dot=lambda x,y:(x*y).sum(axis=1)
norm=lambda x:np.linalg.norm(x,axis=1)

def expand(lib,P,C,D,S,order,update):
    # All candidate base points C are convex averages of previous
    # vertices. Each insertion lies on its prescribed normal segment.
    p=np.ascontiguousarray(np.vstack([P,C]))
    d=np.ascontiguousarray(D)
    s=np.ascontiguousarray(S.copy())
    order=np.ascontiguousarray(order,dtype=np.int32)
    if len(order)!=len(C):raise ValueError('Order must list every insertion.')
    lib.expand(len(p),len(P),p.ctypes.data,d.ctypes.data,s.ctypes.data,
               order.ctypes.data,update,1e-9)
    return s,p[len(P):]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--passes',type=int,default=1)
    parser.add_argument('--min-lift',type=float,default=1e-8,
                        help='Discard normal displacements at or below this threshold')
    parser.add_argument('--max-added',type=int,default=0,
                        help='Per-pass insertion budget, zero for unlimited')
    args=parser.parse_args()
    if args.passes<1 or args.min_lift<0 or args.max_added<0:
        parser.error('Use at least one pass and nonnegative thresholds.')
    if args.output.exists():parser.error('Choose a fresh output path.')
    with args.source.open() as f:
        T,X,H,m,n=map(int,f.readline().split())
    x0=X/T;h0=H/T;A=(x0-1)/2
    P=np.loadtxt(args.source,dtype=np.int64,skiprows=1)*[1,sqrt(3),1]/T
    scale=10**11
    if scale%T:parser.error('Input scale must divide 10**11.')
    u=np.array([n,n/sqrt(3),m],float)
    u/=np.linalg.norm(u)
    F=(2*n*X+3*m*H-sqrt(12*n*n+9*m*m)*T)/(6*T)/np.linalg.norm([n,n/sqrt(3),m])
    planes=np.array([[1,0,0],u,[0,0,-1],[-1,sqrt(3),0],[-1,-sqrt(3),0]])
    offset=np.array([A,F,0.,0.,0.])
    started=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'expand.so'
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-march=native',
            '-fPIC','-shared',str(Path(__file__).with_name('expand.cpp')),'-o',str(file)],check=True)
        lib=ct.CDLL(str(file))
        lib.expand.argtypes=[ct.c_int,ct.c_int]+4*[ct.c_void_p]+[ct.c_int,ct.c_double]
        lib.expand.restype=None

    def hull(P):
        h=ConvexHull(np.vstack([P,[0.,0.,0.]]))
        mask=h.equations[:,3]<-1e-6
        print('floating density',h.volume*12/(sqrt(.75)*x0**2*h0),
              'vertices',len(h.vertices)-1,'elapsed',round(time.monotonic()-started,2),flush=True)
        return h.simplices[mask],h.equations[mask,:3],h.vertices[h.vertices<len(P)]

    for step in range(args.passes):
        f,N,keep=hull(P)
        a,b,c=P[f].transpose(1,0,2)
        C=(a+b+c)/3
        area=norm(np.cross(a-b,a-c))/2
        D=N
        gap=offset-C@planes.T
        deriv=D@planes.T
        S=np.min(np.where(deriv>0,gap/np.maximum(1e-15,deriv),1.),axis=1)
        # Farthest self-image bound: 4*(x**2+z**2) < 1.
        d=D*[1,0,1]
        s=dot(d,C);ss=dot(d,d)
        S=np.minimum(S,(-s+np.sqrt(np.maximum(0,s*s+ss*(.25-1e-9-dot(C,C*[1,0,1])))))
                           /np.maximum(ss,1e-10))
        S=np.maximum(0,np.minimum(S,.002))
        ids=np.flatnonzero(S>1e-9)
        if len(ids)==0:break
        C=C[ids];D=D[ids];area=area[ids];S=S[ids]
        # First compute available normal displacements against old points.
        # Then commit candidates in descending order of predicted volume.
        S,_=expand(lib,P[keep],C,D,S,np.arange(len(C)),0)
        order=np.argsort(-S*area)
        if args.max_added:S[order[args.max_added:]]=0.
        s,p=expand(lib,P[keep],C,D,S,order,1)
        selected=s>args.min_lift
        print('pass',step+1,'inserted',selected.sum(),flush=True)
        if not selected.any():break
        P=np.vstack([P[keep],p[selected]])
    _,_,idx=hull(P)
    q=np.rint(P[idx]*[1,1/sqrt(3),1]*(scale-12)).astype(np.int64)
    x,y,z=q.T
    for sign in (-1,1):
        mask=(np.abs(x-sign*3*y)<6)
        x[mask]=sign*3*y[mask]
    corners=[]
    for sign in (-1,1):
        side=q[(x==sign*3*y)&(z==0)]
        corners.append(tuple(side[side[:,0].argmax()]))
    corners.append((0,0,z[(x==0)&(y==0)].max()))
    rest=sorted(set(map(tuple,q))-set(corners)-{(0,0,0)})
    with args.output.open('x') as out:
        print(scale,X*scale//T,H*scale//T,m,n,file=out)
        for row in corners+rest:print(*row,file=out)
    print('Not certified. Next: python check.py',args.output)

if __name__=='__main__':main()
