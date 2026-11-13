#!/usr/bin/env python3
"""Rigorous Arb enclosure for the HCP convex-body construction.

Dependencies: python-flint. No floating-point quadrature is used.
The proof of the geometry and the monotone Riemann sums is in hcp_lower_bound.tex.
"""
import argparse
import json
from flint import arb, ctx


def certify(n=10000, bits=192):
    ctx.prec = bits
    R = arb(1) / 2
    q = (arb(3) / 11).sqrt()
    D = 1 + (arb(3) / 4 - q*q) / q
    a = (D - 1) / 2
    c = 2*a
    s = arb(5) / 6
    t = arb(11).sqrt() / 6
    # cos(alpha-beta), alpha=acos(5/6), beta=acos(D-1).
    z0 = R/q
    z1 = s*c + t*(1-c*c).sqrt()
    width = z1-z0
    assert 0 < z0 < z1 < 1
    assert z0 > s/c  # phi is decreasing as a function of z
    assert D > 1 + arb(3).sqrt()/2  # disjoint original caps
    assert q*s < a  # every apex lies inside all twelve planes
    assert arb(2).sqrt()*D - 2*q > 1  # all other HCP components
    assert q*arb(3).sqrt()/2 < R  # segments between apex pairs meet K
    # Only the two nearest cap directions can overlap a visibility cap:
    cos_sum = c*z0 - (1-c*c).sqrt()*(1-z0*z0).sqrt()
    assert cos_sum > arb(1)/2
    cap_h = R-a
    base = 4*arb.pi()*R**3/3 - 12*arb.pi()*cap_h**2*(R-cap_h/3)
    full_cone = arb.pi()*R**2*(q-R)**2/(3*q)
    lower_I, upper_I = arb(0), arb(0)

    def phi(z):
        return ((c-s*z)/(t*(1-z*z).sqrt())).acos()

    prev_phi = phi(z0)
    for i in range(n):
        lo = z0 + width*i/n
        hi = z0 + width*(i+1)/n
        # Integral of q*z-R over this exact interval.
        w = (hi-lo)*(q*(hi+lo)/2-R)
        next_phi = arb(0) if i+1 == n else phi(hi)
        upper_I += prev_phi*w
        lower_I += next_phi*w
        prev_phi = next_phi
    covol = D**3/arb(2).sqrt()
    density_lower = (base+6*(full_cone-4*R**2*upper_I/3))/covol
    density_upper = (base+6*(full_cone-4*R**2*lower_I/3))/covol
    target = arb(990334)/10000000  # exactly 0.0990334
    proved = bool(density_lower > target)
    result = {
        'cells': n, 'precision_bits': bits,
        'D': str(D), 'q': str(q),
        'density_lower_enclosure': str(density_lower),
        'density_upper_enclosure': str(density_upper),
        'target_exact': '990334/10000000', 'target_proved': proved,
        'remarks': 'Enclosures use monotone left/right Riemann sums, not ordinary numerical quadrature.'
    }
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cells', type=int, default=10000)
    p.add_argument('--bits', type=int, default=192)
    p.add_argument('--output')
    args = p.parse_args()
    if args.cells < 1 or args.bits < 64:
        p.error('need cells >= 1 and bits >= 64')
    out = certify(args.cells, args.bits)
    print(json.dumps(out, indent=2))
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(out, f, indent=2)
            f.write('\n')
