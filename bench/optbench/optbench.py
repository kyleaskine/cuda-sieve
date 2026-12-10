#!/usr/bin/env python3
"""bench/optbench harness: fixed-suite timing and A/B comparison of bench binaries.

Driven by run.sh; see README.md in this directory. Every GPU use is wrapped in
`flock -o $GPU_LOCK` so several processes can share one card.
"""
import argparse, datetime, math, os, random, re, shlex, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN_TIMEOUT = os.environ.get("RUN_TIMEOUT", "900")  # s; a hung run must not hold the GPU lock forever
OUTROOT_DEFAULT = os.path.join(HERE, "out")
GPU_LOCK = os.environ.get("GPU_LOCK", os.path.join(OUTROOT_DEFAULT, ".gpu.lock"))
os.makedirs(os.path.dirname(os.path.abspath(GPU_LOCK)), exist_ok=True)
SUITE = os.environ.get("SUITE", os.path.join(HERE, "suite.tsv"))
OUTROOT = os.environ.get("OPTBENCH_OUT", OUTROOT_DEFAULT)
PARAM_FLAGS = {"--rlim", "--alim", "--lpb", "--lpb0", "--mfb", "--mfb0"}

SUMMARY_COLS = ["job", "arm", "rep", "bin", "rc", "wall_s", "startup_s", "steady_s", "nq",
                "rels", "uniq", "sec_per_urel", "steady_sec_per_urel", "rels_per_q",
                "ms_per_q", "peak_vram_mib", "steady_vram_gb", "rel_sha", "load1_start", "load1_end",
                "gpu_temp_end", "outdir"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def read_suite():
    jobs = []
    for ln in open(SUITE):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7:
            sys.exit(f"suite.tsv: need 7 tab-separated columns: {ln!r}")
        name, job, logI, flags, qstart, qspec, fb = [x.strip() for x in f[:7]]
        jobs.append(dict(name=name, job=job, logI=int(logI),
                         flags=[] if flags in ("", "-") else shlex.split(flags),
                         qstart=qstart, qspec=qspec, fb=None if fb in ("", "-") else fb))
    return jobs


def select(jobs, spec):
    if not spec:
        return jobs
    want = spec.split(",")
    bad = [w for w in want if w not in {j["name"] for j in jobs}]
    if bad:
        sys.exit(f"unknown job(s): {bad}; suite has {[j['name'] for j in jobs]}")
    return [j for j in jobs if j["name"] in want]


def resolve_bin(b):
    for cand in (b, os.path.join(HERE, "bin", b), os.path.join(REPO, b)):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    sys.exit(f"binary not found: {b} (looked as given, in {HERE}/bin, in repo root)")


def flag_val(flags, name):
    for i, f in enumerate(flags[:-1]):
        if f == name:
            return flags[i + 1]
    return None


def job_key(path, key):
    for ln in open(os.path.join(REPO, path)):
        m = re.match(r"\s*%s:\s*(\S+)" % re.escape(key), ln)
        if m:
            return m.group(1)
    return None


def bench_args(j, rel):
    a = ["--pipeline", "--cofactor", "--no-tuned", "--poly", os.path.join(REPO, j["job"]),
         "--logI", str(j["logI"])] + j["flags"]
    if j["fb"]:
        a += ["--fb1", os.path.join(REPO, j["fb"])]
    if ":" in j["qspec"]:
        a += ["--qrange", j["qspec"]]
    else:
        a += ["--qrange", f"{j['qstart']}:", "--nq", j["qspec"]]
    return a + ["--relations", rel]


def gpu_run(cmd, stdout_path, poll_vram=True, kill_pat=None):
    """Run cmd under the GPU lock; return (rc, wall_s, peak_vram_mib, lock_wait_s)."""
    inner = []
    if poll_vram:
        inner.append("( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits "
                     ">> %s.vram 2>/dev/null; sleep 0.5; done ) & P=$!" % shlex.quote(stdout_path))
    inner.append("l0=$(cut -d' ' -f1 /proc/loadavg)")
    inner.append("t0=$(date +%s.%N)")
    inner.append("timeout -k 30 %s " % RUN_TIMEOUT + " ".join(shlex.quote(c) for c in cmd)
                 + " > %s 2>&1; rc=$?" % shlex.quote(stdout_path))
    inner.append("t1=$(date +%s.%N)")
    if kill_pat:  # nsys re-parents the target into its own session: timeout alone leaves it on the GPU
        inner.append('if [ $rc -ge 124 ]; then pkill -9 -f %s; sleep 2; fi' % shlex.quote(kill_pat))
    if poll_vram:
        inner.append("kill $P 2>/dev/null; wait $P 2>/dev/null")
    inner.append("l1=$(cut -d' ' -f1 /proc/loadavg)")
    inner.append("tg=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)")
    inner.append('echo "$rc $t0 $t1 $l0 $l1 ${tg:-NA}" > %s.rc' % shlex.quote(stdout_path))
    t_req = time.time()
    subprocess.run(["flock", "-o", GPU_LOCK, "bash", "-c", "; ".join(inner)])
    rc, t0, t1 = open(stdout_path + ".rc").read().split()[:3]
    peak = None
    if poll_vram and os.path.exists(stdout_path + ".vram"):
        v = [int(x) for x in open(stdout_path + ".vram").read().split() if x.isdigit()]
        peak = max(v) if v else None
    return int(rc), float(t1) - float(t0), peak, float(t0) - t_req


def parse_out(path):
    txt = open(path, errors="replace").read()
    r = {}
    m = re.findall(r"--- band of (\d+) special-q", txt)
    r["nq"] = int(m[-1]) if m else None
    m = re.findall(r"wall clock per q, COMPLETE\s+([\d.]+) ms", txt)
    r["ms_per_q"] = float(m[-1]) if m else None
    m = re.findall(r"device memory, steady state: ([\d.]+) GB", txt)
    r["steady_vram_gb"] = float(m[-1]) if m else None
    m = re.findall(r"total relations\s+(\d+)", txt)
    r["rels_reported"] = int(m[-1]) if m else None
    return r


def rel_keys(path):
    keys, n = set(), 0
    with open(path, "rb") as f:
        for ln in f:
            if ln[:1] in (b"#", b"\n"):
                continue
            n += 1
            keys.add(ln.split(b":", 1)[0])
    return n, keys


def sha(path):
    return subprocess.run(["sha256sum", path], capture_output=True, text=True).stdout.split()[0][:16]


def run_one(binp, j, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    rel = os.path.join(outdir, f"{tag}.rel")
    out = os.path.join(outdir, f"{tag}.out")
    for p in (rel, rel + ".part", rel + ".part.ckpt", rel + ".lock"):
        if os.path.exists(p):
            os.remove(p)
    rc, wall, peak, waited = gpu_run([binp] + bench_args(j, rel), out, kill_pat=f"^{binp} .*{rel}")
    extra = open(out + ".rc").read().split()[3:]
    if os.path.exists(rel + ".lock"):
        os.remove(rel + ".lock")
    p = parse_out(out)
    res = dict(job=j["name"], bin=os.path.basename(binp), rc=rc, wall_s=round(wall, 3),
               peak_vram_mib=peak, steady_vram_gb=p["steady_vram_gb"], nq=p["nq"], outdir=out,
               load1_start=extra[0] if extra else None, load1_end=extra[1] if len(extra) > 1 else None,
               gpu_temp_end=extra[2] if len(extra) > 2 else None)
    if rc == 0 and os.path.exists(rel) and p["nq"] and p["ms_per_q"]:
        n, keys = rel_keys(rel)
        steady = p["ms_per_q"] * p["nq"] / 1000.0
        res.update(rels=n, uniq=len(keys), steady_s=round(steady, 3),
                   startup_s=round(wall - steady, 3), ms_per_q=p["ms_per_q"],
                   sec_per_urel=wall / max(len(keys), 1),
                   steady_sec_per_urel=steady / max(len(keys), 1),
                   rels_per_q=round(n / p["nq"], 3), rel_sha=sha(rel))
    else:
        log(f"  !! {j['name']} {tag}: rc={rc}, see {out}")
    if waited > 1:
        log(f"  (waited {waited:.0f} s for the GPU lock)")
    log(f"  {j['name']:8s} {tag:10s} wall {res['wall_s']:8.2f} s  startup {res.get('startup_s','-')}  "
        f"ms/q {res.get('ms_per_q','-')}  rels {res.get('rels','-')} uniq {res.get('uniq','-')}  "
        f"peak {peak} MiB")
    return res


def write_row(fh, d):
    def fmt(v):
        if v is None:
            return "NA"
        if isinstance(v, float):
            return "%.6g" % v
        return str(v)
    fh.write("\t".join(fmt(d.get(c)) for c in SUMMARY_COLS) + "\n")
    fh.flush()


def new_outdir(label):
    d = os.path.join(OUTROOT, datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + label)
    os.makedirs(d, exist_ok=True)
    return d


def cmd_prep(a):
    fbgen = os.path.join(REPO, "bench", "fbgen_gpu")
    if not os.access(fbgen, os.X_OK):
        sys.exit("bench/fbgen_gpu missing: make -C bench GPU_ARCH=native fbgen_gpu")
    for j in select(read_suite(), a.jobs):
        if not j["fb"]:
            continue
        dst = os.path.join(REPO, j["fb"])
        if os.path.exists(dst):
            log(f"  {j['name']}: {j['fb']} present")
            continue
        lim = flag_val(j["flags"], "--alim") or job_key(j["job"], "alim")
        mb = flag_val(j["flags"], "--maxbits") or str(j["logI"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        log(f"  {j['name']}: building {j['fb']} (lim {lim}, maxbits {mb})")
        r = subprocess.run(["flock", "-o", GPU_LOCK, fbgen, "--poly", os.path.join(REPO, j["job"]),
                            "--lim", lim, "--maxbits", mb, "--out", dst])
        if r.returncode:
            sys.exit(f"fbgen_gpu failed for {j['name']}")


def cmd_run(a):
    binp = resolve_bin(a.bin)
    od = new_outdir("run")
    log(f"output: {od}")
    with open(os.path.join(od, "summary.tsv"), "w") as fh:
        fh.write("\t".join(SUMMARY_COLS) + "\n")
        for rep in range(a.reps):
            for j in select(read_suite(), a.jobs):
                r = run_one(binp, j, os.path.join(od, j["name"]), f"A.r{rep}")
                r.update(arm="A", rep=rep)
                write_row(fh, r)
    print(os.path.join(od, "summary.tsv"))


def check_rel(verifier, j, relpath, sample, outpath):
    """CPU-verify a (sample of a) relation file with --check-relations. Returns (ok, checked, msg)."""
    lines = [ln for ln in open(relpath, errors="replace") if ln.strip() and not ln.startswith("#")]
    if sample and len(lines) > sample:
        random.seed(12345)
        lines = random.sample(lines, sample)
    sp = outpath + ".sample"
    with open(sp, "w") as f:
        f.writelines(lines)
    extra = []
    for i, f in enumerate(j["flags"][:-1]):
        if f in PARAM_FLAGS:
            extra += [f, j["flags"][i + 1]]
    r = subprocess.run([verifier, "--check-relations", sp, "--poly", os.path.join(REPO, j["job"])] + extra,
                       capture_output=True, text=True)
    txt = r.stdout + r.stderr
    open(outpath, "w").write(txt)
    ok = r.returncode == 0 and "PASS" in txt and "FAIL" not in txt
    return ok, len(lines), (txt.strip().splitlines() or ["(no output)"])[-1]


def compare_sets(pa, pb):
    if open(pa, "rb").read() == open(pb, "rb").read():
        return "identical", 0, 0
    la = {ln for ln in open(pa, "rb") if not ln.startswith(b"#")}
    lb = {ln for ln in open(pb, "rb") if not ln.startswith(b"#")}
    if la == lb:
        return "same-set", 0, 0
    ka = {ln.split(b":", 1)[0] for ln in la}
    kb = {ln.split(b":", 1)[0] for ln in lb}
    return "differ", len(ka - kb), len(kb - ka)


def pct(b, a):
    return 100.0 * (b / a - 1.0)


def cmd_ab(a):
    A, B = resolve_bin(a.binA), resolve_bin(a.binB)
    verifier = resolve_bin(a.verifier)
    jobs = select(read_suite(), a.jobs)
    od = new_outdir("ab")
    log(f"output: {od}\nA = {A}\nB = {B}\njobs: {[j['name'] for j in jobs]}, reps {a.reps}, "
        f"warmup {a.warmup}, ABBA order")
    with open(os.path.join(od, "meta.txt"), "w") as f:
        f.write(f"A\t{A}\t{sha(A)}\nB\t{B}\t{sha(B)}\nreps\t{a.reps}\nwarmup\t{a.warmup}\n"
                f"jobs\t{','.join(j['name'] for j in jobs)}\ncmdline\t{' '.join(sys.argv)}\n")
    results = {j["name"]: {"A": [], "B": []} for j in jobs}
    with open(os.path.join(od, "summary.tsv"), "w") as fh:
        fh.write("\t".join(SUMMARY_COLS) + "\n")
        for j in jobs:
            for w in range(a.warmup):
                run_one(A, j, os.path.join(od, j["name"]), f"warm{w}")
        for rep in range(a.reps):
            order = ("A", "B") if rep % 2 == 0 else ("B", "A")
            for j in jobs:
                for arm in order:
                    r = run_one(A if arm == "A" else B, j, os.path.join(od, j["name"]), f"{arm}.r{rep}")
                    r.update(arm=arm, rep=rep)
                    write_row(fh, r)
                    prev = results[j["name"]][arm]
                    if (not a.keep_rels and prev and r.get("rel_sha")
                            and r["rel_sha"] == prev[0].get("rel_sha")):
                        os.remove(r["outdir"][:-4] + ".rel")
                    prev.append(r)
    report(od, jobs, results, verifier, a)


def report(od, jobs, results, verifier, a):
    lines = []
    P = lines.append
    P(f"{'job':8s} {'metric (ms/urel)':14s} {'A med':>10s} {'B med':>10s} {'delta%':>8s} "
      f"{'A spread%':>9s} {'B spread%':>9s}  correctness")
    ratios, sratios = [], []
    for j in jobs:
        name = j["name"]
        ra = [r for r in results[name]["A"] if r.get("sec_per_urel")]
        rb = [r for r in results[name]["B"] if r.get("sec_per_urel")]
        if not ra or not rb:
            P(f"{name:8s} FAILED runs (A ok {len(ra)}, B ok {len(rb)})")
            continue
        corr = []
        st, onlyA, onlyB = compare_sets(ra[0]["outdir"][:-4] + ".rel", rb[0]["outdir"][:-4] + ".rel")
        corr.append(st if st != "differ" else f"DIFFER only-A {onlyA} only-B {onlyB}")
        shasA = {r["rel_sha"] for r in ra}
        shasB = {r["rel_sha"] for r in rb}
        if len(shasA) > 1 or len(shasB) > 1:
            corr.append(f"NONDETERMINISTIC (A {len(shasA)} / B {len(shasB)} distinct files)")
        relB = rb[0]["outdir"][:-4] + ".rel"
        ok, n, msg = check_rel(verifier, j, relB, a.verify_sample, relB + ".check")
        corr.append(f"verify B {'PASS' if ok else 'FAIL'} ({n} rels)")
        for metric, lst in (("sec/urel", ratios), ("steady s/urel", sratios)):
            key = "sec_per_urel" if metric == "sec/urel" else "steady_sec_per_urel"
            va = [r[key] for r in ra]
            vb = [r[key] for r in rb]
            ma, mb = statistics.median(va), statistics.median(vb)
            spa = 100.0 * (max(va) - min(va)) / ma
            spb = 100.0 * (max(vb) - min(vb)) / mb
            lst.append(mb / ma)
            P(f"{name:8s} {metric:14s} {ma*1e3:10.4f} {mb*1e3:10.4f} {pct(mb, ma):+7.2f}% "
              f"{spa:8.2f}% {spb:8.2f}%  {'; '.join(corr) if metric == 'sec/urel' else ''}")
        wa = statistics.median([r["wall_s"] for r in ra])
        wb = statistics.median([r["wall_s"] for r in rb])
        sa = statistics.median([r["startup_s"] for r in ra])
        sb = statistics.median([r["startup_s"] for r in rb])
        P(f"{'':8s} {'wall s':14s} {wa:10.2f} {wb:10.2f} {pct(wb, wa):+7.2f}%   startup A {sa:.2f} s B {sb:.2f} s, "
          f"uniq A {ra[0]['uniq']} B {rb[0]['uniq']}, peak VRAM A {ra[0]['peak_vram_mib']} B {rb[0]['peak_vram_mib']} MiB")
    if ratios:
        g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        gs = math.exp(sum(math.log(x) for x in sratios) / len(sratios))
        P(f"SUITE geomean delta (B vs A): sec/urel {100*(g-1):+.2f}%   steady s/urel {100*(gs-1):+.2f}%   "
          f"over {len(ratios)} jobs  (negative = B faster; spread = (max-min)/median)")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(od, "report.txt"), "w").write(txt + "\n")
    print(f"\nsummary: {os.path.join(od, 'summary.tsv')}")


def cmd_list(a):
    for j in read_suite():
        print(f"{j['name']:8s} {j['job']:36s} I{j['logI']} q {j['qstart']} {j['qspec']:>8s}  "
              f"fb {j['fb'] or '(in-process)'}  {' '.join(j['flags'])}")


def cmd_cmdline(a):
    for j in select(read_suite(), a.jobs):
        print(" ".join(shlex.quote(x) for x in [resolve_bin(a.bin)] + bench_args(j, f"/tmp/{j['name']}.rel")))


STAGES = [  # (stage, regex on the kernel's short name); first match wins
    ("cofactorisation", r"^k_cof"),
    ("transform", r"^k_(transform|xf)"),
    ("fill", r"^k_(fill|rows_walk)"),
    ("apply (+norm)", r"^k_(apply|gate_fold)"),
    ("intersect/compact", r"^k_(intersect|scan_pass|group_counts)"),
    ("side-0 record scan", r"^k_record_scan"),
    ("resieve", r"^k_(resieve|build_summary|pair_scatter|scatter_sel)"),
    ("TD/classify/emit", r"^k_(td|emit|classify|accept|cand_stats|snapshot|gather_ab|tdsmall)"),
    ("relation pack/out", r"^k_rel_"),
]


def nsys_summary(sqlite, ms_per_q):
    import sqlite3
    db = sqlite3.connect(sqlite)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ks = sorted((s, e, names.get(n, str(n))) for s, e, n in
                db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"))
    mem = []
    for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        try:
            mem += list(db.execute(f"SELECT start, end FROM {t}"))
        except sqlite3.OperationalError:
            pass
    n = len(ks)
    lo, hi = ks[n // 10][0], ks[(9 * n) // 10][0]
    win = hi - lo

    def union(iv):
        busy, cur_s, cur_e = 0, None, None
        for s, e in sorted(iv):
            s, e = max(s, lo), min(e, hi)
            if e <= s:
                continue
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        return busy + (cur_e - cur_s if cur_e is not None else 0)

    kb = union([(s, e) for s, e, _ in ks])
    ab = union([(s, e) for s, e, _ in ks] + mem)
    per_k, per_stage = {}, {}
    for s, e, nm in ks:
        t = min(e, hi) - max(s, lo)
        if t <= 0:
            continue
        per_k[nm] = per_k.get(nm, 0) + t
        st = next((st for st, rx in STAGES if re.match(rx, nm)), "other")
        per_stage[st] = per_stage.get(st, 0) + t
    nq = win / 1e6 / ms_per_q if ms_per_q else float("nan")
    out = [f"steady window (middle 80% of {n} kernel launches): {win/1e9:.2f} s ~ {nq:.0f} q at "
           f"{ms_per_q} ms/q (profiled run's own wall/q)",
           f"GPU busy (>=1 kernel): {100*kb/win:.1f}%   kernels+copies: {100*ab/win:.1f}%   "
           f"IDLE: {100*(1-ab/win):.1f}%   summed kernel time / window: {100*sum(per_k.values())/win:.1f}% "
           f"(>100% = kernels overlap)",
           f"{'stage (summed kernel time)':28s} {'ms/q':>8s} {'% of wall':>9s}"]
    for st, t in sorted(per_stage.items(), key=lambda x: -x[1]):
        out.append(f"{st:28s} {t/1e6/nq:8.3f} {100*t/win:8.1f}%")
    out.append("top kernels:")
    for nm, t in sorted(per_k.items(), key=lambda x: -x[1])[:12]:
        out.append(f"  {nm[:40]:40s} {t/1e6/nq:8.3f} ms/q {100*t/win:6.1f}%")
    return "\n".join(out)


def cmd_profile(a):
    binp = resolve_bin(a.bin)
    nsys = os.environ.get("NSYS", "nsys")
    od = new_outdir("profile")
    log(f"output: {od}")
    for j in select(read_suite(), a.jobs):
        if ":" not in j["qspec"]:
            j = dict(j, qspec=str(max(10, int(int(j["qspec"]) * a.frac))))
        d = os.path.join(od, j["name"])
        os.makedirs(d, exist_ok=True)
        rel, out, rep = os.path.join(d, "p.rel"), os.path.join(d, "p.out"), os.path.join(d, "nsys")
        cmd = [nsys, "profile", "-t", "cuda", "--sample=none", "--cpuctxsw=none", "--export=sqlite",
               "--force-overwrite=true", "-o", rep, binp] + bench_args(j, rel)
        rc, wall, peak, _ = gpu_run(cmd, out, poll_vram=False, kill_pat=f"^{binp} .*{rel}")
        txt = open(out, errors="replace").read()
        p = parse_out(out)
        m = re.search(r"--- band of .*?(?=\n  two-sided primitive)", txt, re.S)
        block = m.group(0) if m else "(no band summary)"
        summ = nsys_summary(rep + ".sqlite", p["ms_per_q"]) if os.path.exists(rep + ".sqlite") else "(no sqlite)"
        res = (f"=== {j['name']}  rc={rc} wall {wall:.1f} s under nsys, nq {p['nq']}\n"
               f"--- nsys ---\n{summ}\n--- bench band summary ---\n{block}\n")
        open(os.path.join(d, "profile.txt"), "w").write(res)
        print(res, flush=True)
        if os.path.exists(rel):
            os.remove(rel)


def main():
    ap = argparse.ArgumentParser(prog="run.sh")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep", help="build missing factor-base caches (GPU)")
    p.add_argument("--jobs")
    p.set_defaults(fn=cmd_prep)
    p = sp.add_parser("run", help="time one binary over the suite")
    p.add_argument("bin")
    p.add_argument("--jobs")
    p.add_argument("--reps", type=int, default=1)
    p.set_defaults(fn=cmd_run)
    p = sp.add_parser("ab", help="interleaved ABBA comparison of two binaries")
    p.add_argument("binA")
    p.add_argument("binB")
    p.add_argument("--jobs")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=0, help="untimed A runs per job before timing")
    p.add_argument("--verify-sample", type=int, default=200000, help="0 = verify all of B's relations")
    p.add_argument("--keep-rels", action="store_true", help="keep every relation file (default: drop a rep's file when it is identical to rep 0 of the same arm)")
    p.add_argument("--verifier", default="bench.base", help="binary whose --check-relations is trusted")
    p.set_defaults(fn=cmd_ab)
    p = sp.add_parser("profile", help="nsys trace per job + per-stage breakdown")
    p.add_argument("bin")
    p.add_argument("--jobs")
    p.add_argument("--frac", type=float, default=0.25, help="fraction of the suite nq to run (c135 hangs under nsys past ~8.5k q)")
    p.set_defaults(fn=cmd_profile)
    p = sp.add_parser("list")
    p.set_defaults(fn=cmd_list)
    p = sp.add_parser("cmdline", help="print the bench command for each job")
    p.add_argument("bin")
    p.add_argument("--jobs")
    p.set_defaults(fn=cmd_cmdline)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
