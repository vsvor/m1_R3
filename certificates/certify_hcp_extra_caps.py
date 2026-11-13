#!/usr/bin/env python3
"""Arb verification of the exact twelve-cap HCP improvement.
Requires python-flint; input baseline density > 0.0990334 is established by
an independent certificate for H=conv(K, six apices). No numerical optimization
parameters enter this certificate.
"""
import json
from pathlib import Path
from flint import arb,ctx
ctx.prec=256
one=arb(1)
q=(arb(3)/11).sqrt();D=1+7*q/4;t=arb(9)/25
c=arb(5)/6;s=arb(11).sqrt()/6
a=(D-1)/2;b=(one/4-a*a).sqrt()
A=a-q*c;B=q*s-b;N=(A*A+B*B).sqrt()
alpha=(B-A*c/s)/N;beta=(A/s)/N
C=alpha*c+beta
r=1-(q*q+t*t+2*c*q*t).sqrt()
delta=r-(q-t)*C
ndot=alpha*alpha/2+2*alpha*beta*c+beta*beta
volcap=arb.pi()*delta*delta*(r-delta/3)
gain=12*volcap/(D**3/arb(2).sqrt())
checks={
 'a_positive':a,
 't_positive':t,
 'r_positive':r,
 'A_positive':A,
 'B_positive':B,
 'alpha_positive':alpha,
 'beta_positive':beta,
 'base_caps_disjoint':(2*a)**2-arb(3)/4,
 'support_K_Bb_minus_Aa':B*b-A*a,
 'delta_positive':delta,
 'cap_height_smaller_than_radius':r-delta,
 'ball_old_margin':1-(one/4+t*t+2*a*t).sqrt()-r,
 'ball_ball_margin':1-(arb(11)/3).sqrt()*t-2*r,
 'ball_all_planes_margin':a-arb(5)*t/6-r,
 'balls_pairwise_disjoint':t-2*r,
 'ball_outer_radius_below_q':q-t-r,
 'nonnearest_margin':arb(2).sqrt()*D-1-2*q,
 'two_caps_disjoint_margin':(r-delta)**2-r*r*(1+ndot)/2,
 'increment_exceeds_1e_minus_6':gain-arb('0.000001'),
 'total_exceeds_0p0990344':arb('0.0990334')+gain-arb('0.0990344'),
}
# For fixed w and v with w.v=5/6, these are the exact dot-product pairs
# (v.w_j,w.w_j) for the remaining five apices. Check each support separately.
for j,(pv,pw) in enumerate([(-one/2,-one/3),(arb(5)/6,one/2),(-one/2,-arb(5)/6),(one/3,one/2),(-one,-arb(5)/6)]):
 checks[f'other_apex_support_margin_{j+1}']=C-alpha*pv-beta*pw
for name,value in checks.items():
 if not value>0:raise AssertionError(f'Failed positivity: {name}: {value}')
# Saturated ball/apex diameter is algebraically 1 by the definition of r;
# interval arithmetic is not asked to prove a strict inequality at equality.
result={
 'arithmetic':'python-flint Arb, 256-bit precision',
 'exact_parameters':{'q':'sqrt(3/11)','D':'1+7q/4','t':'9/25'},
 'baseline_assumption':'The independent full-hull certificate proves density(H)>0.0990334.',
 'all_checks_passed':True,
 'values':{name:value.str(65) for name,value in {'D':D,'q':q,'t':t,'r':r,'delta':delta,'cap_volume':volcap,'increment':gain,'coarse_certified_total':arb('0.0990334')+gain}.items()},
 'positive_margins':{name:value.str(45) for name,value in checks.items()}}
print(json.dumps(result,indent=2))
Path(__file__).with_name('hcp_extra_caps_certificate.json').write_text(json.dumps(result,indent=2)+'\n')
