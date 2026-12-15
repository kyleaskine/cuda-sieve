#!/usr/bin/env python3
"""yield.py with psel.number() resolved from research/polysel/data/composites.tsv (names like T0c110_03)."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t0lib
psel = t0lib.psel
psel.number = lambda name: t0lib.get(name)['N']
sys.argv[0] = os.path.join(t0lib.REPO, 'bench', 'polysel', 'yield.py')
runpy.run_path(sys.argv[0], run_name='__main__')
