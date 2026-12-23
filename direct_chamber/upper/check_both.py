"""Transfer the exact dual bound and verify the two-body comparison. See PDF."""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
from check_upper import verify

def test(condition):
    if not condition: raise ValueError('Inequality failed')
def ceil15(x):
    return '0.%015d' % (int(x*10**15)+1)

U=verify(Path(__file__).with_name('upper.json'))
T=10**9
n=10**8
X,H,m=1916079992,1551253300,155972305
def slope(x,h,v,direction):
    # support limit for x'+y'+(v/n) z', in normalized file coordinates
    rad=(12*n*n+9*v*v)*T*T
    return Q(2*n*x+3*v*h-isqrt(rad)-int(direction=='lower'),6*n*T)

for label,x,h,v,L,r in [
    ('supplied',X,H,m,Q(1),Q(463473,10**6)),
    ('improved',1916199992,1551182612,155929912,Q('1.00014'),Q(463530,10**6))]:
    if L>1:
        test(x-T<=L*(X-T))
        test(m>=v and slope(x,h,v,'upper')+Q(m-v,2*n)<=L*slope(X,H,m,'lower'))
    B=U*L**3*Q(X**2*H,x**2*h)
    test(B<r**3)
    # W in physical coordinates; pi < 3.1416 and sqrt(3) > 1.73205.
    W=Q('1.73205')*Q(x*x*h,2*T**3)
    a=Q(x-T,2*T)
    test(16*a*a>3 and 2*a<1)
    t=Q(1,2)-a
    single=Q('3.1416')*(Q(1,6)-6*t**2*(Q(1,2)-t/3))/W
    k=Q('0.46859')
    test(single<k**3 and r<k<2*r)
    two=(k**3+(2*r-k)**3)/2
    print(label, 'symmetric <',ceil15(B),'two arbitrary bodies <',ceil15(two))

