from generate import *
from fast import constraints
import generate as g

import sys
g.constraints=constraints
if len(sys.argv)!=2 or sys.argv[1] not in ('old','fresh'):
 raise SystemExit('Usage: python compare.py old|fresh')
if sys.argv[1]=='old':
 g.A=.4580563513
 b=-.0281230628
 a=.0463519476
 g.F=.45432106210978395/sqrt(1+b*b)
 g.GAMMA=asin(sqrt(2/3))-asin((a+b)/sqrt((1+a*a)*(1+b*b)))
print(g.A,g.F,g.GAMMA,flush=True)
s=None
for y,margin,step in [(72,.0023,.006),(144,.00032,.00038),(216,.00015,.00018)]:
 s=g.optimize(y,margin,step,s)
 f=Path('trial-'+sys.argv[1]+str(y)+'.txt')
 g.write_body(s[0]*s[1][:,None],f)
 T,X,H,m,n=map(int,open(f).readline().split())
 P=np.loadtxt(f,skiprows=1)
 P=np.vstack([P,[0,0,0]])/T
 print('result',y,len(P)-1,24*ConvexHull(P).volume/((X/T)**2*(H/T)),X/T,H/T,flush=True)
