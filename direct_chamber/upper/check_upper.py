"""Exact fixed-spacing, fixed-plane chamber ceiling. See upper.md."""
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path
import json,sys

T=10**9; X=1916079992; H=1551253300; M=87813793542779580; m=155972305; n=10**8
L=10**12; W=10**15

def integers(x):
    if type(x) is list:return all(map(integers,x))
    return type(x) is int
def check(x):
    if not x:raise ValueError('Certificate check failed')
def face(a,b,c):
    x,y,z=a
    u,v,w=b[0]-x,b[1]-y,b[2]-z
    r,s,t=c[0]-x,c[1]-y,c[2]-z
    i,j,k=v*t-w*s,w*r-u*t,u*s-v*r
    return i,j,k,i*x+j*y+k*z
def wall(a,b):
    x,y,z=a;u,v,w=b
    return z==w==0 or x==3*y and u==3*v or x==-3*y and u==-3*v

def verify(path):
    gap=2*n*X+3*m*H-6*M
    check(0<gap and gap*gap<(12*n*n+9*m*m)*T*T)
    f=json.loads(path.read_text())
    check(all(map(integers,f.values())))
    U=f['scale'];V=f['vertices'];tri=f['faces'];check(U>0)
    for x,y,z in V:check(x>=3*abs(y) and z>=0)
    ray=(17,2,13);edges=Counter();total=hits=0
    residual=[]
    for i,j,k in tri:
        a,b,c=V[i],V[j],V[k]
        l,o,p,d=face(a,b,c)
        check(d>0)
        check(all(l*x+o*y+p*z<=d for x,y,z in V))
        edges.update(((i,j),(j,k),(k,i)))
        low=min(face(ray,b,c)[3],face(a,ray,c)[3],face(a,b,ray)[3])
        check(low!=0)
        hits+=low>0
        total+=d
        residual.append([t*L*W for t in [l,o,p]])
    for (i,j),v in edges.items():check(v==edges[j,i] or wall(V[i],V[j]))
    check(hits==1)
    vectors=[(1,0,0),(n,n,m),(-1,3,0),(-1,-3,0),(0,0,-1)]
    factors=[L,L//n,L,L,L]
    check(L%n==0)
    base=2*U*U
    budget=0
    for i,j,w,x,y,z in f['pairs']:
        check(w>=0 and 3*x*x+y*y+3*z*z<=3*L*L)
        budget+=w*2*n*T
        for k,component in enumerate((x,y,z)):
            v=base*w*component
            residual[i][k]-=v
            residual[j][k]-=v*(-1 if k==1 else 1)
    for i,j,w in f['planes']:
        check(0<=j<5 and w>=0)
        budget+=w*[(X-T)*n,2*M,0,0,0][j]
        for k,val in enumerate(vectors[j]):residual[i][k]-=base*w*factors[j]*val
    error=Fr(sum(abs(t) for row in residual for t in row),2*base*L*W)
    support=Fr(budget,2*n*T*W)+error
    vol=Fr(total,6*U**3)
    density=24*support**3*T**3/(27*vol**2*X**2*H)
    print('Reference vertices, triangles',len(V),len(tri))
    print('Multipliers (pairs, planes)',len(f['pairs']),len(f['planes']))
    print('Residual cost (float)',float(error))
    print('Ceiling',density)
    print('Strict upper 0.%015d'%(density*10**15//1+1))
    return density

if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('upper.json'))
