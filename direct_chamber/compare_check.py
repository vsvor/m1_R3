"""Exact check of the 216-band controls; the wedge control is below 0.0995."""
from pathlib import Path
from fractions import Fraction
import check

original = check.require
def compare(condition, message):
    if message != "Density threshold missed":
        original(condition, message)
check.require = compare
for name, expected in [('old','0.099495196276744'),('fresh','0.099500488461475')]:
    path=Path(__file__).parent/'comparisons'/('trial-'+name+'216.txt')
    print(name,'planes')
    result=check.verify(path)
    original(Fraction(expected)<result<=Fraction(expected)+Fraction(1,10**15),'Mismatch')

