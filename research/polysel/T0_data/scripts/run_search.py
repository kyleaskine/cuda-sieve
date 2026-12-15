#!/usr/bin/env python3
import sys, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import t0lib
c = t0lib.get(sys.argv[1])
t = time.time()
r = t0lib.phase_search(c)
print({k: v for k, v in r.items() if k not in ('driver_poly',)}, 'elapsed %.1f' % (time.time() - t))
