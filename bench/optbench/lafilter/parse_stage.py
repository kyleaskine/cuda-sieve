#!/usr/bin/env python3
"""parse_stage.py DIR  -- summarise every log.<stage>[.<tag>].txt (msieve.log slice of one run) in DIR.
Prints one line per run: stage/tag, wall split (from msieve.log timestamps) and the counts msieve printed."""
import sys, re, glob, os, datetime
def ts(line):
    m = re.match(r'^(\w{3} \w{3} +\d+ \d+:\d+:\d+ \d{4})\s+(.*)$', line)
    if not m: return None, line
    return datetime.datetime.strptime(re.sub(r' +', ' ', m.group(1)), '%a %b %d %H:%M:%S %Y'), m.group(2)
def first(L, pat, last=False):
    hit = None
    for t, s in L:
        if re.search(pat, s):
            if not last: return t, s
            hit = (t, s)
    return hit if hit else (None, '')
def dt(a, b): return (b - a).total_seconds() if a and b else float('nan')
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'log.nc*.txt'))):
    L = [ts(l.rstrip('\n')) for l in open(f)]
    name = os.path.basename(f)[4:-4]
    out = [name]
    st = name.split('.')[0]
    t_all0 = L[0][0]; t_all1 = L[-1][0]
    if st == 'nc1':
        t0, _ = first(L, 'commencing relation filtering')
        t1, s1 = first(L, r'found \d+ duplicates')
        t2, _ = first(L, 'commencing singleton removal, initial')
        t3, _ = first(L, 'commencing 2-way merge')
        t4, s4 = first(L, r'found \d+ cycles')
        m = re.search(r'found (\d+) hash collisions in (\d+) relations', ' '.join(s for _, s in L))
        d = re.search(r'found (\d+) duplicates and (\d+) unique', s1)
        out += ['dedup=%.0fs' % dt(t0, t1), 'singleton=%.0fs' % dt(t2, t3), 'merge+cyc=%.0fs' % dt(t3, t_all1),
                'total_filter=%.0fs' % dt(t0, t_all1)]
        if m: out.append('raw_in=%s' % m.group(2))
        if d: out.append('dups=%s (%.1f%%) uniq=%s' % (d.group(1), 100*int(d.group(1))/(int(d.group(1))+int(d.group(2))), d.group(2)))
        out.append(s4.strip() if s4 else 'NO CYCLES: ' + ' | '.join(s.strip() for _, s in L if 'wants' in s))
    elif st == 'nc2':
        t0, _ = first(L, 'commencing linear algebra')
        t1, _ = first(L, 'commencing Lanczos')
        t2, s2 = first(L, 'lanczos halted')
        _, mm = first(L, r'^matrix is \d+ x \d+ \(.*MB\)', last=True)
        # the largest "matrix is" line before packing is the pre-pack; take the last one with "(... MB)"
        out += ['matbuild=%.0fs' % dt(t0, t1), 'lanczos=%.0fs' % dt(t1, t2), 'total=%.0fs' % dt(t0, t_all1), mm.strip(), s2.strip()]
        _, dd = first(L, r'recovered \d+ nontrivial')
        out.append(dd.strip())
        _, g = first(L, 'using GPU')
        if g: out.append(g.strip())
    elif st == 'nc3':
        out += ['total=%.0fs' % dt(L[0][0], t_all1)] + [s.strip() for _, s in L if re.search(r'factor|prp|p\d+', s) and 'commencing' not in s][:3]
    print('\t'.join(out))
