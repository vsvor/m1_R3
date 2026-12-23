#!/usr/bin/env python3
"""Recreate a rational witness from floating support offsets, without optimizing."""
import argparse
import json
from pathlib import Path

from search import Model, build, load_state, verify

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state', type=Path, nargs='?', default=Path('example/state.npz'))
    p.add_argument('--out', type=Path, default=Path('rebuilt.npz'))
    a = p.parse_args()
    if a.out.exists():
        p.error('choose a new --out file')
    state = load_state(a.state)
    model = Model(int(state['n']))
    vertices, _, score = model.evaluate(model.initial(state), output=True)
    details = build(a.out, vertices, float(state['theta']))
    print(json.dumps(dict(relaxed_score=score, **details, certificate=verify(a.out)), indent=2))
