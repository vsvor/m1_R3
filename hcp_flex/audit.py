#!/usr/bin/env python3
"""Optional exhaustive, independent diameter check with the compiled scanner."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', nargs='?', default='example/wedge.npz')
    p.add_argument('--binary', default='./audit')
    args = p.parse_args()
    with np.load(args.file, allow_pickle=False) as data:
        points = data['points']
        if points.dtype != np.int64 or points.ndim != 2 or points.shape[1] != 3 or int(data['parameters'][1]) != 500000000:
            raise ValueError('bad format')
    raw = ''.join('%d %d %d\n' % tuple(p) for p in points).encode('ascii')
    result = subprocess.run([str(Path(args.binary).resolve())], input=raw, stdout=subprocess.PIPE, check=True)
    n, count, best, denom = map(int, result.stdout.split())
    if n != len(points)+1 or count != n*(n+1)//2 or not 0 < best <= denom == 3*500000000**2:
        raise ValueError('inconsistent result')
    print(json.dumps(dict(points_including_centre=n, pairs=count,
                          maximum_squared_distance=f'{best}/{denom}', passed=True), indent=2))
