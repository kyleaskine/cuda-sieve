#define _XOPEN_SOURCE 700

#include "ckpt.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int fail(const char *what)
{
    fprintf(stderr, "ckpttest: %s\n", what);
    return 1;
}


/* The identity recorded in a checkpoint is the whole of what stands between a
 * stored pathname and an unlink, so it has to actually distinguish two files.
 * This is the regression test for the MSVC case specifically: _stat64 reports
 * st_ino as a constant 0, so the (dev, ino) pair this replaced compared equal
 * for every peer .part on the drive and the guard passed anything. Two
 * distinct files here MUST NOT compare equal, and a file MUST compare equal to
 * itself whether it was identified through a path or through an open stream. */
static int check_file_identity(const char *dir)
{
    char pa[CKPT_PATH_MAX], pb[CKPT_PATH_MAX];
    bench_file_id_t ia, ib, ia_stream;
    FILE *fa = NULL, *fb = NULL;
    int rc = 1;

    if (snprintf(pa, sizeof pa, "%s/id-a.part", dir) >= (int)sizeof pa ||
        snprintf(pb, sizeof pb, "%s/id-b.part", dir) >= (int)sizeof pb)
        return fail("identity temp paths too long");
    if (!(fa = fopen(pa, "wb")) || !(fb = fopen(pb, "wb"))) {
        rc = fail("cannot create identity test files");
        goto out;
    }
    /* Same length on purpose: size is not identity, and the guard this backs
     * also compares sizes. If identity were still collapsing to a constant,
     * equal sizes would let these two look like the same file. */
    if (fwrite("xxxx", 1, 4, fa) != 4 || fwrite("xxxx", 1, 4, fb) != 4 ||
        fflush(fa) || fflush(fb)) {
        rc = fail("cannot write identity test files");
        goto out;
    }
    if (bench_file_id_path(pa, &ia) || bench_file_id_path(pb, &ib) ||
        bench_file_id_stream(fa, &ia_stream)) {
        rc = fail("bench_file_id failed on a regular file");
        goto out;
    }
    if (!bench_file_id_valid(&ia) || !bench_file_id_valid(&ib)) {
        rc = fail("file identity unavailable on the test filesystem");
        goto out;
    }
    if (bench_file_id_equal(&ia, &ib)) {
        rc = fail("two distinct files reported the same identity");
        goto out;
    }
    if (!bench_file_id_equal(&ia, &ia_stream)) {
        rc = fail("path and stream identities disagree for one file");
        goto out;
    }
    {   /* An unavailable identity must never compare equal -- not even to
         * another unavailable one, which is the "cannot tell" case that has to
         * refuse rather than authorise a delete. */
        const bench_file_id_t none = { 0, 0 };
        if (bench_file_id_valid(&none) || bench_file_id_equal(&none, &none)) {
            rc = fail("an unavailable identity compared equal");
            goto out;
        }
    }
    rc = 0;
out:
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    remove(pa); remove(pb);
    return rc;
}

int main(void)
{
    char root[] = "/tmp/cuda-sieve-ckpttest.XXXXXX";
    char relations[CKPT_PATH_MAX], candidate[CKPT_PATH_MAX];
    char checkpoint[CKPT_PATH_MAX];
    poly_t P;
    bench_cfg_t cfg;
    ckpt_t written, loaded;
    int rc = 1;

    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    if (snprintf(relations, sizeof relations, "%s/relations with space", root)
            >= (int)sizeof relations ||
        snprintf(candidate, sizeof candidate, "%s/candidates with space.part",
                 root) >= (int)sizeof candidate ||
        ckpt_ckpt_path(relations, checkpoint, sizeof checkpoint))
        goto out;

    memset(&P, 0, sizeof P);
    memset(&cfg, 0, sizeof cfg);
    memset(&written, 0, sizeof written);
    P.deg = 0;
    strcpy(P.cs[0], "1");
    strcpy(P.y0s, "0");
    strcpy(P.y1s, "1");
    written.next_q = 101;
    written.next_rho = 7;
    written.rel_bytes = 1234;
    written.cand_bytes = 567;
    written.cand_dev = 42;
    written.cand_ino = 99;
    written.nrel = 12;
    written.nqdone = 3;
    written.scale = written.scale0 = 1.0;
    written.allowance = written.allowance0 = 2.0;
    strcpy(written.fp, "0123456789abcdef");
    strcpy(written.cand_part, candidate);

    if (ckpt_write(relations, &P, &cfg, &written))
        goto out;
    if (ckpt_read(relations, &loaded))
        goto out;
    if (strcmp(loaded.cand_part, candidate))
        goto bad_path;
    if (loaded.cand_dev != written.cand_dev ||
        loaded.cand_ino != written.cand_ino)
        goto bad_identity;
    if (loaded.cand_bytes != written.cand_bytes)
        goto bad_bytes;

    if (check_file_identity(root)) goto out;

    /* Norm mode (horner vs interp) must NOT change the checkpoint fingerprint,
     * and checkpoints written by 0a0ce96 (--norm interp) or 77e73886 (which
     * appended " norm=interp" before hashing) must still resume cleanly and
     * upgrade to the canonical hash on the next write. */
    {
        char fp_h[17], fp_i[17], leg_rel[CKPT_PATH_MAX], leg_ckpt[CKPT_PATH_MAX];
        bench_cfg_t lcfg;
        ckpt_t leg_loaded;
        FILE *f;
        /* Pinned verbatim to 0a0ce96:bench/ckpt.h output for this exact job. */
        static const char *k_canon_fp  = "5925f1c8bb6c5272";
        static const char *k_legacy_fp = "e032cb41a9c23e45";

        memset(&lcfg, 0, sizeof lcfg);
        lcfg.logI = 16; lcfg.J = 32768; lcfg.sq_side = 1; lcfg.not_both_even = 1;
        lcfg.lim0 = 100000000; lcfg.lpb0 = 32; lcfg.mfb0 = 64;
        lcfg.lim  = 150000000; lcfg.lpb  = 32; lcfg.mfb  = 96;
        lcfg.fb_maxbits = 16; lcfg.cofactor = 1; lcfg.cof_ecm = 1;
        lcfg.ecm_b1[0] = 200; lcfg.ecm_b1[1] = 400;
        lcfg.ecm_b2[0] = 6000; lcfg.ecm_b2[1] = 12000;
        lcfg.ecm_curves = 12; lcfg.cof_abort_side[1] = 1;
        lcfg.cof_rounds = 4; lcfg.cof_budget = 256;

        lcfg.norm_mode = NORM_HORNER;
        ckpt_fingerprint(&P, &lcfg, fp_h);
        lcfg.norm_mode = NORM_INTERP;
        ckpt_fingerprint(&P, &lcfg, fp_i);
        if (strcmp(fp_h, fp_i) != 0 || strcmp(fp_h, k_canon_fp) != 0) {
            rc = fail("canonical fingerprint mismatch or norm_mode sensitivity");
            goto out;
        }
        if (strcmp(k_canon_fp, k_legacy_fp) == 0) {
            rc = fail("test fixture canonical and legacy hashes collided");
            goto out;
        }

        if (snprintf(leg_rel, sizeof leg_rel, "%s/legacy-interp.rels", root)
                >= (int)sizeof leg_rel ||
            ckpt_ckpt_path(leg_rel, leg_ckpt, sizeof leg_ckpt)) {
            rc = fail("legacy fixture path too long");
            goto out;
        }
        if (!(f = fopen(leg_ckpt, "wb"))) {
            rc = fail("cannot create legacy interp checkpoint fixture");
            goto out;
        }
        fprintf(f,
            "# cuda-sieve resume checkpoint. Delete this file to force a fresh run.\n"
            "# job: deg=0 skew=0 c0=1 Y0=0 Y1=1 rlim=0 alim=0 lpbr=0 lpba=0"
            " mfbr=0 mfba=0 rlambda=0 alambda=0 logI=16 J=32768 sqside=1 nbe=1"
            " lim0=100000000 lpb0=32 mfb0=64 lim1=150000000 lpb1=32 mfb1=96"
            " maxbits=16 cofac=1 ecm=1 b1=200/400 b2=6000/12000 curves=12"
            " abort=0/1 rounds=4 budget=256 norm=interp\n"
            "version = 1\n"
            "fingerprint = %s\n"
            "next_q = 40000003\n"
            "next_rho = 12345\n"
            "rel_bytes = 4096\n"
            "cand_bytes = 0\n"
            "relations = 42\n"
            "nq_done = 5\n"
            "scale = 1.25\n"
            "scale0 = 1.9\n"
            "allowance = 90\n"
            "allowance0 = 60\n",
            k_legacy_fp);
        if (fclose(f)) {
            remove(leg_ckpt);
            rc = fail("failed writing legacy interp checkpoint fixture");
            goto out;
        }
        if (ckpt_read(leg_rel, &leg_loaded)) {
            remove(leg_ckpt);
            rc = fail("ckpt_read rejected legacy interp checkpoint fixture");
            goto out;
        }
        if (strcmp(leg_loaded.fp, k_legacy_fp) != 0) {
            remove(leg_ckpt);
            rc = fail("ckpt_read corrupted legacy interp fingerprint");
            goto out;
        }
        lcfg.norm_mode = NORM_INTERP;
        if (!ckpt_fingerprint_matches(&P, &lcfg, leg_loaded.fp)) {
            remove(leg_ckpt);
            rc = fail("legacy interp checkpoint refused under NORM_INTERP");
            goto out;
        }
        lcfg.norm_mode = NORM_HORNER;
        if (!ckpt_fingerprint_matches(&P, &lcfg, leg_loaded.fp)) {
            remove(leg_ckpt);
            rc = fail("legacy interp checkpoint refused under NORM_HORNER");
            goto out;
        }
        if (ckpt_fingerprint_matches(&P, &lcfg, "deadbeefdeadbeef")) {
            remove(leg_ckpt);
            rc = fail("garbage fingerprint was accepted");
            goto out;
        }
        {
            bench_cfg_t diff = lcfg;
            diff.J += 1;
            if (ckpt_fingerprint_matches(&P, &diff, leg_loaded.fp) ||
                ckpt_fingerprint_matches(&P, &diff, k_canon_fp)) {
                remove(leg_ckpt);
                rc = fail("modified job accepted old checkpoint fingerprint");
                goto out;
            }
        }
        /* Next write upgrades the sidecar to the canonical fingerprint. That
         * happens in the pipeline, not here: pipe_checkpoint's caller zeroes
         * `ck` and recomputes ck.fp with ckpt_fingerprint before every write
         * (pipeline.cuh, `memset(&ck, 0, sizeof ck)`), and a resume copies
         * only the progress fields from the loaded sidecar, never its fp. This
         * mirrors that step and checks the canonical value survives
         * ckpt_write/ckpt_read; it cannot catch the pipeline carrying a loaded
         * fp forward, so keep that recompute if pipe_checkpoint changes. */
        ckpt_fingerprint(&P, &lcfg, leg_loaded.fp);
        if (ckpt_write(leg_rel, &P, &lcfg, &leg_loaded) ||
            ckpt_read(leg_rel, &leg_loaded) ||
            strcmp(leg_loaded.fp, k_canon_fp) != 0 ||
            !ckpt_fingerprint_matches(&P, &lcfg, leg_loaded.fp)) {
            remove(leg_ckpt);
            rc = fail("upgraded checkpoint did not carry canonical fingerprint");
            goto out;
        }
        remove(leg_ckpt);
    }

    printf("ckpttest: candidate path and identity round-trip passed;"
           " file identity distinguishes peers; norm mode invariant +"
           " legacy norm=interp resume upgrade passed\n");
    rc = 0;
    goto out;

bad_path:
    rc = fail("candidate path did not round-trip");
    goto out;
bad_identity:
    rc = fail("candidate identity did not round-trip");
    goto out;
bad_bytes:
    rc = fail("candidate byte count did not round-trip");

out:
    remove(checkpoint);
    rmdir(root);
    return rc;
}
