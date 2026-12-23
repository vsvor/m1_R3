#!/usr/bin/env python3
"""Optimize, round and certify flexible HCP bodies. Run from the package directory."""
import os
# Large BLAS thread pools add overhead to the narrow matrices used here.
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import scipy

from build import build
from optimize import Model
from verify import verify, BASELINE

HERE = Path(__file__).resolve().parent
VERSION = 'flex-1.0'


def load_state(path):
    with np.load(path, allow_pickle=False) as p:
        state = {key:p[key] for key in ('n','offsets','a','b','theta')}
    if not all(np.isfinite(a).all() for a in state.values()) or not 4 <= int(state['n']) <= 10000:
        raise ValueError('invalid input state')
    return state


def write_json(path, data):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_state(path, data):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def package(out, history):
    best = max(history, key=lambda r: Fraction(r['certificate']['rational_density_lower_bound']))
    path = out / ('level_%d'%best['n'])
    summary = dict(version=VERSION, best_level=best['n'],
                   best_bound=best['certificate']['strict_lower_bound'],
                   v2_reference=BASELINE, trials=history)
    write_json(out/'results.json', summary)
    tmp = out/'share.zip.tmp'
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=3) as z:
        z.write(out/'results.json', 'results.json')
        for name in ('wedge.npz','state.npz','result.json'):
            z.write(path/name, name)
        for name in ('search.py','build.py','verify.py','optimize.py','pairs.py','audit.py','rebuild.py','test_flex.py','example/small.npz'):
            if (HERE/name).is_file():
                z.write(HERE/name, 'code/'+name)
        for name in ('requirements.txt','audit.cpp','METHOD.pdf','README.md'):
            if (HERE/name).is_file():
                z.write(HERE/name, 'code/'+name)
    tmp.replace(out/'share.zip')
    print(f"Best verified in this run > {summary['best_bound']}   |   {out/'share.zip'}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels', default='24,48,90,150,240',
                        help='strictly increasing, comma-separated latitude counts')
    parser.add_argument('--geometry', choices=['free','fixed','equal'], default='free',
                        help='fixed uses v2 parameters, equal uses regular HCP with one spacing')
    parser.add_argument('--out', type=Path, default=Path('run'))
    parser.add_argument('--start', type=Path, help='saved state.npz used to initialize the first level')
    parser.add_argument('--iterations', default='95', help='max steps per level, or a comma-separated list')
    parser.add_argument('--resume', action='store_true', help='check previous levels and continue')
    args = parser.parse_args()
    levels = [int(i) for i in args.levels.split(',')]
    caps = [int(i) for i in args.iterations.split(',')]
    if len(caps) == 1:
        caps *= len(levels)
    if not (4 <= levels[0] and levels == sorted(set(levels)) and levels[-1] <= 10000
            and len(caps) == len(levels) and min(caps) >= 1):
        parser.error('use increasing levels, starting at 4 or higher, and positive iteration caps')
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    config = out/'config.json'
    if not config.exists() and any(out.iterdir()):
        parser.error('choose a new or empty output directory')
    if config.exists() and not args.resume:
        parser.error('output already used. Select a new --out directory or use --resume')
    seed = load_state(args.start) if args.start else None
    setup = dict(version=VERSION, geometry=args.geometry, levels=levels, caps=caps,
                 start_sha256=hashlib.sha256(args.start.read_bytes()).hexdigest() if args.start else None)
    if config.exists():
        old = json.loads(config.read_text())
        if (any(old[k]!=setup[k] for k in ['version','geometry','start_sha256'])
            or any(setup[k][:len(old[k])] != old[k] for k in ['levels','caps'])):
            parser.error('resume requires matching options. You may append levels and caps')
    write_json(config,setup)
    print(f'v2 reference = {BASELINE[:17]}...  |  Only verified scores are bounds.',flush=True)
    history = []
    for n, cap in zip(levels, caps):
        folder = out/f'level_{n}'
        folder.mkdir(exist_ok=True)
        statepath = folder/'state.npz'
        witness = folder/'wedge.npz'
        checkpoint = folder/'pending.npz'
        marker = folder/'result.json'
        if marker.exists():
            result = json.loads(marker.read_text())
            checked = verify(witness)
            if checked != result['certificate'] or hashlib.sha256(statepath.read_bytes()).hexdigest() != result['state_sha256']:
                raise RuntimeError(f'changed files at level {n}')
            history.append(result)
            seed = load_state(statepath)
            print(f"n={n} rechecked > {checked['strict_lower_bound']}",flush=True)
            if n == levels[-1] or not (out/f'level_{levels[len(history)]}'/'result.json').exists():
                package(out,history)
            continue
        started = time.monotonic()
        model = Model(n,args.geometry)
        if checkpoint.exists():
            seed = load_state(checkpoint)
            print(f'n={n} restarting optimizer from partial state',flush=True)
        print(f'n={n}   planes={len(model.heights)}   optimizing...',flush=True)
        iteration = 0
        def snapshot(xk):
            nonlocal iteration
            iteration += 1
            if iteration % 20 == 0:
                write_state(checkpoint,dict(n=n, a=xk[0], b=xk[0] if args.geometry=='equal' else xk[1],
                                             theta=4*xk[2], offsets=xk[3:]))
                print(f'  step {iteration}/{cap}   {time.monotonic()-started:.1f}s',flush=True)
        vertices, state, log = model.solve(seed,cap,snapshot)
        write_state(checkpoint,state)
        print('  correcting vertices and checking integer certificate...',flush=True)
        tmp = folder/'pending-wedge.npz'
        details = build(tmp,vertices,state['theta'])
        cert = verify(tmp)
        result = dict(**log, **details, certificate=cert,
                      elapsed_seconds=round(time.monotonic()-started,3),
                      state_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
                      max_iterations=cap)
        tmp.replace(witness)
        checkpoint.replace(statepath)
        write_json(marker,result)
        history.append(result)
        seed = state
        print(f"  VERIFIED > {cert['strict_lower_bound']}   ({result['elapsed_seconds']}s)",flush=True)
        if args.geometry == 'fixed' and cert['fixed_v2_geometry_bound']:
            print('  exact v2 placement >',cert['fixed_v2_geometry_bound'],flush=True)
        package(out,history)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Repeat with --resume. Completed levels remain verified.')
