"""Optional C++17 acceleration of the exact diameter calculation in check.py.

The remaining checks, including triangulation and volume, use check.py unchanged.
Usage: python3 fast_check.py body.txt
"""
from argparse import ArgumentParser
import ctypes as ct
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import check


def diameter_squared(points):
    i64 = ct.c_int64
    u64 = ct.c_uint64
    n = len(points)
    if not 0 < n <= 10_000_000:
        raise ValueError("Unsupported number of points")
    if any(abs(v) > 10**13 for p in points for v in p):
        raise ValueError("Coordinates too large for the optional accelerator")
    data = (i64*(3*n))(*(v for p in points for v in p))
    out = (u64*2)()
    with TemporaryDirectory() as folder:
        target = Path(folder)/'verify_distance.so'
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(__file__).with_name('verify_distance.cpp')),
                        '-o',str(target)],check=True)
        f = ct.CDLL(str(target)).exact_chamber
        f.argtypes = (ct.c_int,ct.POINTER(i64),ct.POINTER(u64))
        f.restype = ct.c_int
        if f(n,data,out) != 0:
            raise ValueError('Invalid accelerator input')
    return out[0] + (out[1] << 64)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path,nargs='?',default=Path(__file__).with_name('body.txt'))
    args = parser.parse_args()
    check.diameter_squared = diameter_squared
    check.verify(args.path)
