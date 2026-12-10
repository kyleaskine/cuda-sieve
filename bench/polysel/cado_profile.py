#!/usr/bin/env python3
"""Where CADO's polynomial-selection time goes, from the finished runs: per work unit 'total phase took' (stage 1: the
collision search incl. size-optimisation) and 'size-optimization took' (sopt), summed over the work units (thread-seconds
at -t 2 per client), then the root-opt wall from gpunfs' log.  usage: cado_profile.py CELLDIR..."""
import glob, os, re, sys
for cell in sys.argv[1:]:
    tot = sopt = 0.0; nwu = nad = 0; cand = 0
    for f in glob.glob(os.path.join(cell, 'cado', 'cado', '*.upload', '*.polyselect1.*')):
        if not re.search(r'\.polyselect1\.\d+-\d+$', f):
            continue
        t = open(f, errors='replace').read()
        m = re.search(r'total phase took ([\d.]+)s', t); s = re.search(r'size-optimization took ([\d.]+)s', t)
        k = re.search(r'tried (\d+) ad-value\(s\), (\d+) size-optimized polynomials', t)
        if m and s:
            tot += float(m.group(1)); sopt += float(s.group(1)); nwu += 1
            if k:
                nad += int(k.group(1)); cand += int(k.group(2))
    log = open(os.path.join(cell, 'cado.stdout')).read()
    ro = re.search(r'root-opt: (\d+) candidates in (?:([\d.]+) s|(\d+)m(\d+)s)', log)
    so = re.search(r'size-opt stopped after ([\d.]+) s', log)
    so_m = re.search(r'size-opt stopped after (?:(\d+)m)?([\d.]+)s?', log)
    print('%-12s wu %3d ad %4d cand %6d | stage1 total thread-s %8.1f of which sopt %8.1f (%.0f%%) | ropt %s s for %s cands | size-opt phase wall %s' % (
        os.path.basename(cell), nwu, nad, cand, tot, sopt, 100 * sopt / tot if tot else 0,
        ('%.0f' % (float(ro.group(2)) if ro.group(2) else int(ro.group(3)) * 60 + int(ro.group(4)))) if ro else '-', ro.group(1) if ro else '-', so_m.group(0).split('after ')[1] if so_m else '-'))
