#!/usr/bin/env python3
"""Temporary 4-round interleaved A/B script for Rows 60 + 61 on Ada/Ampere/Blackwell.

Usage (from repo root or bench/):
    python3 bench/ab_r6061.py [OLD_BENCH]

If OLD_BENCH is omitted, automatically builds HEAD~1 (pre-Rows-60/61, native arch)
into /tmp/bench_pre_r6061 via a temporary git worktree (and builds bench/bench
native if missing), then compares:
    OLD: HEAD~1 with explicit --norm interp (apples-to-apples w/ Row 57+58)
    NEW: bench/bench default (Rows 57+58+60+61; --norm interp default on sm_86/89/120)

Remove this file in the next commit after Ada/Ampere confirmation is logged.
"""
import argparse
import hashlib
import os
import re
import shutil
import statistics
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
BENCH_DIR = SCRIPT_DIR


def sha256_short(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def build_native(bdir):
    nproc = str(os.cpu_count() or 8)
    cmd = ["make", "-C", bdir, f"-j{nproc}", "GPU_ARCH=native", "CF_LMAX=4", "bench"]
    print("Building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ensure_old_bench(explicit_old, rev):
    if explicit_old:
        p = os.path.abspath(explicit_old)
        if not os.path.isfile(p):
            sys.exit(f"OLD binary not found: {p}")
        return p

    rev_sha = subprocess.check_output(
        ["git", "-C", REPO_ROOT, "rev-parse", "--short", rev], text=True
    ).strip()
    cached = f"/tmp/bench_r6061_base_{rev_sha}"
    if os.path.isfile(cached) and os.access(cached, os.X_OK):
        print(f"Reusing cached {rev} ({rev_sha}) binary: {cached}", flush=True)
        return cached

    wt = f"/tmp/r6061_wt_{rev_sha}_{os.getpid()}"
    print(f"Checking out {rev} ({rev_sha}) in {wt} to build baseline...", flush=True)
    try:
        subprocess.run(
            ["git", "-C", REPO_ROOT, "worktree", "add", "--detach", wt, rev],
            check=True,
        )
        build_native(os.path.join(wt, "bench"))
        shutil.copy2(os.path.join(wt, "bench", "bench"), cached)
    finally:
        subprocess.run(
            ["git", "-C", REPO_ROOT, "worktree", "remove", "--force", wt],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(wt, ignore_errors=True)
    return cached


def discover_jobs(want):
    jobs = []
    de_poly = "/tmp/ggnfs-client/files/de222b731c31184da38eb05f5eb8276c1789e16fa18e25b4cb1e00ed44fbd7f4"
    de_fb1 = "/tmp/ggnfs-client/files/de222b731c31184d.roots1.m16"
    if os.path.isfile(de_poly) and os.path.isfile(de_fb1):
        jobs.append((
            "de222b73",
            [
                "--pipeline", "--cofactor", "--no-tuned",
                "--poly", de_poly, "--fb1", de_fb1,
                "--sq-side", "0", "--qrange", "40000000:40003256",
                "--device", "0", "--logI", "16", "--J", "16384",
            ],
        ))

    c194_poly = os.path.join(REPO_ROOT, "oracle", "c194.job")
    c194_fb1 = os.path.join(REPO_ROOT, "oracle", "c194.roots1.m16")
    if os.path.isfile(c194_poly):
        args = [
            "--pipeline", "--cofactor", "--no-tuned",
            "--poly", c194_poly,
            "--logI", "16", "--J", "32768", "--qrange", "80000000:", "--nq", "30",
        ]
        if os.path.isfile(c194_fb1):
            args += ["--fb1", c194_fb1]
        jobs.append(("c194", args))

    c135_poly = os.path.join(REPO_ROOT, "oracle", "c135.job")
    c135_fb1 = os.path.join(REPO_ROOT, "work", "c135", "c135.roots1.m13")
    if os.path.isfile(c135_poly):
        args = [
            "--pipeline", "--cofactor", "--no-tuned",
            "--poly", c135_poly,
            "--sq-side", "1", "--logI", "13", "--region", "13", "--J", "4096",
            "--qrange", "1500000:1510000",
        ]
        if os.path.isfile(c135_fb1):
            args += ["--fb1", c135_fb1]
        jobs.append(("c135", args))

    if want:
        allowed = set(want.split(","))
        jobs = [j for j in jobs if j[0] in allowed]
    if not jobs:
        sys.exit("No benchmark jobs found on disk.")
    return jobs


def run_one(job, arm, prefix, job_args, keep_rel):
    rel = f"/tmp/ab_r6061_{job}_{arm}.rel"
    for p in (rel, rel + ".part", rel + ".ckpt", rel + ".ckpt.tmp"):
        if os.path.exists(p):
            os.remove(p)
    cmd = prefix + job_args + (["--relations", rel] if keep_rel else [])
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print("FAILED:", " ".join(cmd), "\n", p.stdout[-2000:], file=sys.stderr)
        sys.exit(p.returncode)
    out = p.stdout
    return {
        "wall": float(re.search(r"wall clock per q, COMPLETE\s+([0-9.]+)\s+ms", out).group(1)),
        "app":  float(re.search(r"^\s+apply\s+([0-9.]+)\s+ms", out, re.M).group(1)),
        "tdw":  float(re.search(r"TD \+ classify, wall\s+([0-9.]+)\s+ms", out).group(1)),
        "td":   float(re.search(r"norms \+ trial division, both sides\s+([0-9.]+)\s+ms", out).group(1)),
        "rec":  float(re.search(r"record candidate factorisations\s+([0-9.]+)\s+ms", out).group(1)),
        "rel":  int(re.findall(r"total relations\s+(\d+)", out)[-1]),
        "file": rel if keep_rel else None,
    }


def main():
    ap = argparse.ArgumentParser(description="Row 60+61 interleaved A/B benchmark")
    ap.add_argument("old_bench", nargs="?", default=None, help="Path to pre-Row-60/61 binary (default: auto-build HEAD~1)")
    ap.add_argument("--rev", default="HEAD~1", help="Git rev for auto-built baseline (default: HEAD~1)")
    ap.add_argument("--rounds", type=int, default=4, help="Interleaved rounds (default: 4)")
    ap.add_argument("--jobs", default=None, help="Comma-separated job subset (e.g. de222b73,c194)")
    ap.add_argument("--rebuild-new", action="store_true", help="Rebuild bench/bench native before running")
    args = ap.parse_args()

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0]

    new_bin = os.path.join(BENCH_DIR, "bench")
    if args.rebuild_new or not os.path.isfile(new_bin):
        build_native(BENCH_DIR)
    old_bin = ensure_old_bench(args.old_bench, args.rev)

    print(f"GPU: {gpu}", flush=True)
    print(f"OLD: {old_bin} ({sha256_short(old_bin)}) + --norm interp", flush=True)
    print(f"NEW: {new_bin} ({sha256_short(new_bin)}) (default)", flush=True)

    arms = [
        ("OLD", [old_bin, "--norm", "interp"]),
        ("NEW", [new_bin]),
    ]
    jobs = discover_jobs(args.jobs)
    summary = []

    for job, jargs in jobs:
        print(f"\n=== {job} ===", flush=True)
        # 1 warmup
        run_one(job, "warm", arms[0][1], jargs, keep_rel=False)
        res = {"OLD": [], "NEW": []}
        cmp_str = "?"
        for r in range(1, args.rounds + 1):
            order = arms if (r % 2 == 1) else list(reversed(arms))
            row = {}
            for name, prefix in order:
                row[name] = run_one(job, name, prefix, jargs, keep_rel=(r == 1))
                res[name].append(row[name])
            o, n = row["OLD"], row["NEW"]
            print(
                f"  r{r}: OLD={o['wall']:.2f} (app {o['app']:.2f}, tdw {o['tdw']:.2f}, td {o['td']:.2f}, rec {o['rec']:.2f}, rel {o['rel']}) | "
                f"NEW={n['wall']:.2f} (app {n['app']:.2f}, tdw {n['tdw']:.2f}, td {n['td']:.2f}, rec {n['rec']:.2f}, rel {n['rel']})",
                flush=True,
            )
            if r == 1:
                rc = subprocess.call(["cmp", "-s", o["file"], n["file"]])
                cmp_str = "IDENTICAL" if rc == 0 else "DIFF!"
                print(f"  r1 rels cmp (OLD vs NEW): {cmp_str}", flush=True)
                for p in (o["file"], n["file"]):
                    if p and os.path.exists(p):
                        os.remove(p)

        med = lambda arm, k: statistics.median(x[k] for x in res[arm])
        wo, wn = med("OLD", "wall"), med("NEW", "wall")
        wins = sum(n["wall"] < o["wall"] for o, n in zip(res["OLD"], res["NEW"]))
        pct = (wn / wo - 1.0) * 100.0
        line = (
            f"==> {job:8s}: wall {wo:6.2f} -> {wn:6.2f} ms/q ({pct:+6.2f}%, {wn - wo:+6.2f} ms/q, {wins}/{args.rounds}) | "
            f"app {med('OLD','app'):5.2f}->{med('NEW','app'):5.2f} | "
            f"tdw {med('OLD','tdw'):5.2f}->{med('NEW','tdw'):5.2f} | "
            f"rels {cmp_str}"
        )
        print(line, flush=True)
        summary.append(line)

    print(f"\n=== SUMMARY ({gpu}) ===", flush=True)
    for s in summary:
        print(s, flush=True)


if __name__ == "__main__":
    main()
