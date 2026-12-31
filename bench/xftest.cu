/* xftest -- the device half of the transform's fast-path gate (finding 155).
 *
 * pl_transform_fast_try (plattice.cuh) is one source for host and device, but
 * two of its primitives are spelled per platform: PL_MULHI32 (__umulhi on the
 * device, pl_redc's high word) and PL_CLZ32 (__clz, the exponent's top
 * window). fbtest's verify_transform_fast and every other CPU gate compile the
 * host spelling only. And a device-only fault is SILENT in a run: a wrong
 * inverse fails the fast path's own self-check, every entry falls through to
 * pl_transform_enc, and the relations come out byte-identical, only slower.
 * So this runs the device's code against the host's:
 *
 *   1. PL_MULHI32 and pl_redc on structured words: {0, 1, 2, 3, 2^31 - 1,
 *      2^31, 2^31 + 1, ~1, ~0} and random, against odd moduli at both ends
 *      (3, 2^31 +- 1, 2^32 - 1, 2^32 - 3) and random, T at 0, 1, q*2^32 - 1
 *      and random. A signed __mulhi fails here at once.
 *   2. pl_transform_fast_try's (taken, rt): exhaustive over odd q < 256, every
 *      root in [0, 2q) and every d (a0 in [1, q], a1 = 0); random odd moduli of
 *      every bit length 2..32 with coefficients inside, at and past the 2^32
 *      guard; the largest odd moduli. The fast path must be taken on some
 *      inputs and refused on others, or the comparison proves nothing.
 *
 * work/twin/eqv compares the host path with the bit-at-a-time version it
 * replaced (92M inputs), so host == old and device == host close the chain.
 * Rerun work/twin/xfmutants.py after changing either primitive. Exit 0 only
 * if every check ran and matched. Needs a CUDA device.
 *
 *   make xfcheck         (builds xftest, runs it)
 */
#include <cstdio>
#include <cstdint>
#include <vector>
#include "bench.h"
#include "plattice.cuh"
#include "td.cuh"

static int fails, checks;
static void check(const char *what, long bad, long n)
{
    checks++;
    if (bad || n == 0) fails++;
    printf("  %-4s %-44s %ld of %ld differ\n", (bad || n == 0) ? "FAIL" : "ok", what, bad, n);
}
static int cuda_ok(const char *what)
{
    const cudaError_t e = cudaDeviceSynchronize();
    const cudaError_t l = cudaGetLastError();
    if (e == cudaSuccess && l == cudaSuccess) return 1;
    printf("  FAIL %s: %s\n", what, cudaGetErrorString(e != cudaSuccess ? e : l));
    fails++; checks++;
    return 0;
}

static uint64_t s = 0x243f6a8885a308d3ull;
static uint64_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

/* ---- 1. the primitives ------------------------------------------------- */

struct pc { uint32_t a, b, q, qinv; uint64_t T; };
__global__ void k_prim(const pc *in, uint32_t *hi, uint32_t *rd, long n)
{
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    hi[i] = PL_MULHI32(in[i].a, in[i].b);
    rd[i] = pl_redc(in[i].T, in[i].q, in[i].qinv);
}
static void run_prim()
{
    static const uint32_t W[] = { 0u, 1u, 2u, 3u, 0x7FFFFFFFu, 0x80000000u, 0x80000001u,
                                  0xFFFFFFFEu, 0xFFFFFFFFu };
    static const uint32_t Q[] = { 3u, 0x7FFFFFFFu, 0x80000001u, 0xFFFFFFFFu, 0xFFFFFFFDu };
    const int NW = (int)(sizeof W / sizeof W[0]), NQ = (int)(sizeof Q / sizeof Q[0]);
    std::vector<pc> v;
    for (int k = 0; k < 1 << 20; k++) {
        pc c;
        c.a = (k < NW * NW) ? W[k / NW] : (k & 1) ? W[rnd() % NW] : (uint32_t)rnd();
        c.b = (k < NW * NW) ? W[k % NW] : (uint32_t)rnd();
        c.q = (k % 4 == 0) ? (uint32_t)(rnd() >> 32) | 1u : Q[rnd() % NQ];
        if (c.q < 3u) c.q = 3u;
        c.qinv = c.q;
        c.qinv *= 2u - c.q * c.qinv; c.qinv *= 2u - c.q * c.qinv;
        c.qinv *= 2u - c.q * c.qinv; c.qinv *= 2u - c.q * c.qinv;
        const uint64_t top = ((uint64_t)c.q << 32) - 1u;          /* q*2^32 - 1 */
        switch (k % 5) {
        case 0:  c.T = 0; break;
        case 1:  c.T = 1; break;
        case 2:  c.T = top; break;
        case 3:  c.T = top - (rnd() & 0xFFFFu); break;
        default: c.T = rnd() % (top + 1u); break;
        }
        v.push_back(c);
    }
    const long n = (long)v.size();
    pc *din; uint32_t *dhi, *drd;
    if (cudaMalloc(&din, n * sizeof(pc)) || cudaMalloc(&dhi, n * 4) || cudaMalloc(&drd, n * 4)) {
        cuda_ok("cudaMalloc (primitives)"); return; }
    cudaMemcpy(din, v.data(), n * sizeof(pc), cudaMemcpyHostToDevice);
    k_prim<<<(unsigned)((n + 255) / 256), 256>>>(din, dhi, drd, n);
    std::vector<uint32_t> hi(n), rd(n);
    cudaMemcpy(hi.data(), dhi, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rd.data(), drd, n * 4, cudaMemcpyDeviceToHost);
    if (!cuda_ok("primitives kernel")) return;
    cudaFree(din); cudaFree(dhi); cudaFree(drd);
    long bhi = 0, brd = 0;
    for (long i = 0; i < n; i++) {
        const uint32_t h = PL_MULHI32(v[i].a, v[i].b), r = pl_redc(v[i].T, v[i].q, v[i].qinv);
        if (h != hi[i] && bhi++ < 5)
            printf("    mulhi(%08x, %08x): host %08x device %08x\n", v[i].a, v[i].b, h, hi[i]);
        if ((r != rd[i] || r >= v[i].q) && brd++ < 5)
            printf("    redc(%llx, q=%u): host %u device %u\n", (unsigned long long)v[i].T, v[i].q, r, rd[i]);
    }
    check("PL_MULHI32, device == host", bhi, n);
    check("pl_redc, device == host, in [0, q)", brd, n);
}

/* ---- 2. the fast path ---------------------------------------------------- */

struct cs { uint32_t q, r; int64_t c[4]; };
__global__ void k_xf(const cs *in, uint32_t *rt, int *tk, long n)
{
    const long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = 0xdeadbeefu;
    tk[i] = pl_transform_fast_try(in[i].q, in[i].r, in[i].c[0], in[i].c[1], in[i].c[2], in[i].c[3], &x);
    rt[i] = x;
}
static int64_t coef()
{   /* inside, at and just past the 2^32 guard, both signs */
    const uint64_t u = rnd(); int64_t v;
    switch (u & 3) {
    case 0:  v = (int64_t)(rnd() >> 32); break;
    case 1:  v = (int64_t)(rnd() >> (33 + (int)(rnd() % 31))); break;
    case 2:  v = ((int64_t)1 << 32) - 1 - (int64_t)(rnd() % 4); break;
    default: v = ((int64_t)1 << 32) + (int64_t)(rnd() % 3); break;
    }
    return (u & 4) ? -v : v;
}
static std::vector<cs> B;
static long ncase, ntaken, nbad;
static int flush()
{
    const long n = (long)B.size();
    if (!n) return 1;
    cs *din; uint32_t *drt; int *dtk;
    if (cudaMalloc(&din, n * sizeof(cs)) || cudaMalloc(&drt, n * 4) || cudaMalloc(&dtk, n * 4))
        return cuda_ok("cudaMalloc (fast path)");
    cudaMemcpy(din, B.data(), n * sizeof(cs), cudaMemcpyHostToDevice);
    k_xf<<<(unsigned)((n + 255) / 256), 256>>>(din, drt, dtk, n);
    std::vector<uint32_t> rt(n); std::vector<int> tk(n);
    cudaMemcpy(rt.data(), drt, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tk.data(), dtk, n * 4, cudaMemcpyDeviceToHost);
    if (!cuda_ok("fast-path kernel")) return 0;
    cudaFree(din); cudaFree(drt); cudaFree(dtk);
    for (long i = 0; i < n; i++) {
        uint32_t h = 0xdeadbeefu;
        const int ht = pl_transform_fast_try(B[i].q, B[i].r, B[i].c[0], B[i].c[1], B[i].c[2], B[i].c[3], &h);
        ncase++; ntaken += ht;
        if (ht != tk[i] || (ht && h != rt[i]))
            if (nbad++ < 5)
                printf("    q=%u r=%u a=(%lld,%lld) b=(%lld,%lld): host %d/%u device %d/%u\n",
                       B[i].q, B[i].r, (long long)B[i].c[0], (long long)B[i].c[1],
                       (long long)B[i].c[2], (long long)B[i].c[3], ht, h, tk[i], rt[i]);
    }
    B.clear();
    return 1;
}
static int add(uint32_t q, uint32_t r, int64_t a0, int64_t a1, int64_t b0, int64_t b1)
{
    B.push_back(cs{q, r, {a0, a1, b0, b1}});
    return B.size() >= (1u << 22) ? flush() : 1;
}
static void run_fast()
{
    /* exhaustive: odd q < 256, every root in [0, 2q), every a0 in [1, q] */
    for (uint32_t q = 3; q < 256; q += 2)
        for (uint32_t r = 0; r < 2 * q; r++)
            for (uint32_t a = 1; a <= q; a++) {
                const int64_t b0 = (int64_t)(rnd() >> 33), b1 = (int64_t)(rnd() >> 33) - ((int64_t)1 << 30);
                if (!add(q, r, a, 0, b0, b1)) return;
            }
    /* random odd moduli, every bit length 2..32 */
    for (long i = 0; i < 4000000; i++) {
        const int bits = 2 + (int)(rnd() % 31);
        uint32_t q = (uint32_t)(rnd() >> (64 - bits)) | (1u << (bits - 1)) | 1u;
        if (q < 3) q = 3;
        const uint32_t r = (uint32_t)(rnd() % (2ull * q));
        const int64_t a0 = coef(), a1 = coef(), b0 = coef(), b1 = coef();
        if (!add(q, r, a0, a1, b0, b1)) return;
    }
    /* the largest odd moduli */
    for (uint32_t q = 0xFFFFFFFFu; q > 0xFFFFF000u; q -= 2)
        for (int k = 0; k < 64; k++) {
            const uint32_t r = (uint32_t)(rnd() % (2ull * q));
            const int64_t a0 = coef(), a1 = coef(), b0 = coef(), b1 = coef();
            if (!add(q, r, a0, a1, b0, b1)) return;
        }
    if (!flush()) return;
    check("pl_transform_fast_try, device == host", nbad, ncase);
    checks++;
    if (ntaken == 0 || ntaken == ncase) {
        fails++;
        printf("  FAIL the fast path must be both taken and refused (%ld of %ld taken)\n", ntaken, ncase);
    } else {
        printf("  ok   fast path taken on %ld of %ld inputs, refused on the rest\n", ntaken, ncase);
    }
}

/* Host 8-way interleaved Montgomery batch transform directly against
 * pl_transform_enc:
 *   1a. Sorted affine-only odd moduli 3..255 (primes, odd prime powers and
 *       composites, so every window-aligned 8-lane group exercises the 8-way
 *       Montgomery path and per-lane fallback, including coefficients past 2^32).
 *   1b. Mixed moduli 2..256 (even + odd, affine + projective, tail n % 8 != 0,
 *       pre_qinv == NULL).
 *   2.  Large affine-only odd moduli sorted by bit length 3..31 (exercising
 *       the 8-way loop at every window size) with coefficients clamped to
 *       pl_transform_enc's int64 domain (q * |c| < 4e18, zero UB). */
static void run_batch8()
{
    uint64_t rng = 0x517cc1b727220a95ull;
    auto rnd = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ull;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    long nbad = 0, ncase = 0;
    auto verify_batch = [&](const std::vector<uint32_t> &ps,
                            const std::vector<uint32_t> &rs,
                            const uint32_t *qinv,
                            int64_t a0, int64_t a1, int64_t b0, int64_t b1) {
        const uint32_t n = (uint32_t)ps.size();
        std::vector<uint32_t> om(n), ort(n), og(n);
        pl_transform_batch8(ps.data(), rs.data(), qinv, n,
                            a0, a1, b0, b1, om.data(), ort.data(), og.data());
        for (uint32_t i = 0; i < n; i++) {
            uint32_t ert = 0, eg = 0;
            const uint32_t em = pl_transform_enc(ps[i], rs[i], a0, a1, b0, b1, &ert, &eg);
            ncase++;
            if (om[i] != em || ort[i] != ert || og[i] != eg) nbad++;
        }
    };

    /* 1a. Affine-only sorted odd moduli 3..255 (hits 8-way Montgomery on every
     *     small bit-length window, including odd prime powers 9, 25, 27, ...) */
    {
        std::vector<uint32_t> ps, rs, qi;
        for (uint32_t q = 3u; q <= 255u; q += 2u) {
            for (int k = 0; k < 5; k++) {
                uint32_t r = (k == 0) ? 0u : (k == 1) ? q - 1u :
                             (uint32_t)(rnd() % q);
                ps.push_back(q);
                rs.push_back(r);
                qi.push_back(pl_qinv32(q));
            }
        }
        /* 127 * 5 = 635 entries (635 % 8 == 3) */
        const int64_t lats[][4] = {
            { 17, -23, 31, -41 },
            { -1000003, 999983, -54321, 12345 },
            { 0, 1, -1, 0 },
            { (1ll << 32) - 1, -(1ll << 32) + 1, 7, -11 },
            { (1ll << 32) + 5, -9, 13, -(1ll << 33) }
        };
        for (auto &L : lats) {
            verify_batch(ps, rs, qi.data(), L[0], L[1], L[2], L[3]);
            verify_batch(ps, rs, nullptr, L[0], L[1], L[2], L[3]);
        }
    }

    /* 1b. Mixed moduli 2..256 (even/odd/powers, affine + projective fallback) */
    {
        std::vector<uint32_t> ps, rs, qi;
        for (uint32_t q = 2; q <= 256; q++) {
            for (int k = 0; k < 5; k++) {
                uint32_t r = (k == 0) ? 0u : (k == 1) ? q - 1u :
                             (k == 2) ? q : (k == 3) ? q + (q > 1 ? 1u : 0u) :
                             (uint32_t)(rnd() % (2u * q));
                ps.push_back(q);
                rs.push_back(r);
                qi.push_back(pl_qinv32(q));
            }
        }
        const int64_t lats[][4] = {
            { 17, -23, 31, -41 },
            { (1ll << 32) - 1, -(1ll << 32) + 1, 7, -11 },
            { (1ll << 32) + 5, -9, 13, -(1ll << 33) }
        };
        for (auto &L : lats) {
            verify_batch(ps, rs, qi.data(), L[0], L[1], L[2], L[3]);
            verify_batch(ps, rs, nullptr, L[0], L[1], L[2], L[3]);
        }
    }

    /* 2. Large odd moduli sorted by bit length (exercises 8-way loop at every
     *    window size 3..31, with coefficients clamped to q*|c| < 4e18) */
    {
        std::vector<uint32_t> ps, rs, qi;
        for (int bits = 3; bits <= 31; bits++) {
            const uint32_t lo = 1u << (bits - 1);
            const uint32_t mask = (bits == 31) ? 0x7fffffffu : ((1u << bits) - 1u);
            for (int j = 0; j < 64; j++) {
                uint32_t q = ((uint32_t)rnd() & mask) | lo | 1u;
                if (q < 3u) q = 3u;
                /* 6 of every 8 groups are purely affine so 8-way Montgomery
                 * runs; group 7 carries one projective root for mixed fallback. */
                uint32_t r = (j == 60) ? q : (uint32_t)(rnd() % q);
                ps.push_back(q);
                rs.push_back(r);
                qi.push_back(pl_qinv32(q));
            }
        }
        /* Drop 3 elements so tail loop also runs */
        ps.resize(ps.size() - 3); rs.resize(rs.size() - 3); qi.resize(qi.size() - 3);
        /* Max q < 2^31, so |c| < 2^31 keeps q * |c| < 2^62 < INT64_MAX/2 */
        for (int t = 0; t < 12; t++) {
            const uint64_t lim = (t < 6) ? (1ull << 20) : ((1ull << 31) - 1ull);
            auto rc = [&]() -> int64_t {
                int64_t v = (int64_t)(rnd() % lim);
                return (rnd() & 1) ? -v : v;
            };
            verify_batch(ps, rs, qi.data(), rc(), rc(), rc(), rc());
        }
    }
    check("pl_transform_batch8, host == pl_transform_enc", nbad, ncase);
}

/* ---- 4. compact 8-byte walk encoding, device against host & pl_next64 -- */

struct cw_in { uint32_t p, r, J, slabJ; int logI; };
struct cw_out { uint64_t hash; uint32_t cnt, w, s; };

__global__ void k_compact_walk(const cw_in *in, cw_out *out, long n)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const cw_in c = in[idx];
    const uint32_t I = 1u << c.logI, Imask = I - 1u;
    const plat_t P = pl_make(c.p, c.r, c.logI);
    const plat_c_t pc = pl_pack(P, Imask);
    const plat_c_dec_t pd = pl_unpack(pc, Imask);
    uint32_t cur = pl_clip_walk32(pl_first64(&P, c.logI));
    uint64_t h = 0x9e3779b97f4a7c15ull, base = 0;
    uint32_t cnt = 0;
    for (uint32_t j0 = 0; j0 < c.J; j0 += c.slabJ) {
        const uint32_t rows = (c.J - j0 < c.slabJ) ? (c.J - j0) : c.slabJ;
        const uint32_t sx = I * rows;
        uint32_t x = cur;
        while (x < sx) {
            const uint64_t gx = base + x;
            h = (h ^ (gx + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
            cnt++;
            x = pl_next_c(x, pd, Imask);
        }
        cur = x - sx;
        base += sx;
    }
    cw_out r; r.hash = h; r.cnt = cnt; r.w = pc.w; r.s = pc.s;
    out[idx] = r;
}

static void run_compact_walk()
{
    std::vector<cw_in> v;
    const struct { int logI; uint32_t J, slabJ; } shapes[] = {
        { 13,  4096u,  4096u },
        { 14,  8192u,  2049u },
        { 15, 16384u,  4095u },
        { 16, 32768u,  8192u },
        { 16, 32768u,  8191u },
    };
    for (const auto &sh : shapes) {
        const uint32_t I = 1u << sh.logI;
        /* Include r == 0 (PL_VERTICAL), small/medium/large primes up to 4e8 */
        for (int k = 0; k < 4096; k++) {
            uint32_t p;
            if (k < 16)       p = I + (uint32_t)k * 2u + 1u;
            else if (k < 512) p = I + (uint32_t)(rnd() % (I * 8u));
            else if (k < 2048) p = 1000000u + (uint32_t)(rnd() % 50000000u);
            else              p = 100000000u + (uint32_t)(rnd() % 300000000u);
            p |= 1u;
            uint32_t r = (k % 64 == 0) ? 0u : (k % 64 == 1) ? (p - 1u) : (uint32_t)(rnd() % p);
            cw_in c = { p, r, sh.J, sh.slabJ, sh.logI };
            v.push_back(c);
        }
    }
    const long n = (long)v.size();
    cw_in *din = nullptr; cw_out *dout = nullptr;
    if (cudaMalloc(&din, n * sizeof(cw_in)) || cudaMalloc(&dout, n * sizeof(cw_out))) {
        cuda_ok("cudaMalloc (compact_walk)"); return;
    }
    cudaMemcpy(din, v.data(), n * sizeof(cw_in), cudaMemcpyHostToDevice);
    k_compact_walk<<<(unsigned)((n + 255) / 256), 256>>>(din, dout, n);
    std::vector<cw_out> out(n);
    cudaMemcpy(out.data(), dout, n * sizeof(cw_out), cudaMemcpyDeviceToHost);
    if (!cuda_ok("compact_walk kernel")) return;
    cudaFree(din); cudaFree(dout);

    long bad = 0, wide_seen = 0, vert_seen = 0;
    for (long i = 0; i < n; i++) {
        const cw_in c = v[i];
        const uint32_t I = 1u << c.logI, Imask = I - 1u;
        const uint64_t xmax = (uint64_t)I * c.J;
        const plat_t P = pl_make(c.p, c.r, c.logI);
        if (P.inc_step == PL_VERTICAL) vert_seen++;
        if ((P.inc_warp != PL_INVALID && P.inc_warp > 0xFFFFFFFFull) ||
            (P.inc_step != PL_VERTICAL && P.inc_step > 0xFFFFFFFFull))
            wide_seen++;
        uint64_t x = pl_first64(&P, c.logI);
        uint64_t h = 0x9e3779b97f4a7c15ull;
        uint32_t cnt = 0;
        while (x < xmax) {
            h = (h ^ (x + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
            cnt++;
            x = pl_next64(x, &P, Imask);
        }
        const plat_c_t pc = pl_pack(P, Imask);
        if (out[i].cnt != cnt || out[i].hash != h ||
            out[i].w != pc.w || out[i].s != pc.s) {
            if (bad++ < 5)
                printf("    compact_walk(p=%u r=%u logI=%d J=%u slabJ=%u): "
                       "dev(%u,%016llx) vs ref(%u,%016llx)\n",
                       c.p, c.r, c.logI, c.J, c.slabJ,
                       out[i].cnt, (unsigned long long)out[i].hash,
                       cnt, (unsigned long long)h);
        }
    }
    check("compact 8B walk (device == pl_next64)", bad, n);
    check("compact walk exercised >32b inc & vertical", (wide_seen == 0 || vert_seen == 0) ? 1 : 0, wide_seen + vert_seen);
}

/* ---- 5. Q32 fixed-point small-prime offset, device against exact 64-bit - */

struct ph_in { uint32_t m, rt, root, unit, j; int32_t ilo; };

__global__ void k_ss_phase(const ph_in *in, uint32_t *out, long n)
{
    const long idx = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const ph_in c = in[idx];
    out[idx] = ss_phase_first(c.root, c.unit, c.m, c.j, c.ilo);
}

static void run_ss_phase()
{
    std::vector<ph_in> v;
    static const uint32_t mods[] = {
        2u, 3u, 4u, 5u, 7u, 8u, 255u, 256u, 257u, 4095u, 4096u,
        32767u, 32768u, 32769u, 43690u, 43691u, 65534u, 65535u, 65536u
    };
    static const uint32_t js[] = { 0u, 1u, 16383u, 16384u, 32766u, 32767u };
    static const int32_t ilos[] = { -32768, -32767, -16384, -1, 0, 1, 16384, 32767, 32768 };
    for (uint32_t m : mods) {
        const uint32_t u = ss_phase_unit(m);
        const uint32_t rts[4] = { 0u, 1u, m / 2u, m - 1u };
        for (uint32_t rt : rts) {
            const uint32_t r = ss_phase_root(m, rt);
            for (uint32_t j : js)
                for (int32_t ilo : ilos)
                    v.push_back({ m, rt, r, u, j, ilo });
        }
    }
    for (int k = 0; k < 1000000; k++) {
        const uint32_t m = 2u + (uint32_t)(rnd() % 65535u);
        const uint32_t rt = (uint32_t)(rnd() % m);
        const uint32_t j = (uint32_t)(rnd() & 32767u);
        const int32_t ilo = (int32_t)(rnd() % 65537u) - 32768;
        v.push_back({ m, rt, ss_phase_root(m, rt), ss_phase_unit(m), j, ilo });
    }
    const long n = (long)v.size();
    ph_in *din = nullptr; uint32_t *dout = nullptr;
    if (cudaMalloc(&din, n * sizeof(ph_in)) || cudaMalloc(&dout, n * 4)) {
        cuda_ok("cudaMalloc (ss_phase)"); return;
    }
    cudaMemcpy(din, v.data(), n * sizeof(ph_in), cudaMemcpyHostToDevice);
    k_ss_phase<<<(unsigned)((n + 255) / 256), 256>>>(din, dout, n);
    std::vector<uint32_t> out(n);
    cudaMemcpy(out.data(), dout, n * 4, cudaMemcpyDeviceToHost);
    if (!cuda_ok("ss_phase kernel")) return;
    cudaFree(din); cudaFree(dout);

    long bad = 0;
    for (long i = 0; i < n; i++) {
        const ph_in &c = v[i];
        int64_t ref = ((int64_t)c.rt * (int64_t)c.j - (int64_t)c.ilo) % (int64_t)c.m;
        if (ref < 0) ref += (int64_t)c.m;
        if (out[i] != (uint32_t)ref && bad++ < 5)
            printf("    ss_phase(m=%u rt=%u j=%u ilo=%d): dev %u ref %u\n",
                   c.m, c.rt, c.j, c.ilo, out[i], (uint32_t)ref);
    }
    check("ss_phase_first Q32 (device == exact mod)", bad, n);
}

/* ---- k_scan_pass2: the exclusive scan of the block totals ---------------
 *
 * Rewritten to 256 threads (TD_SCAN2_THREADS) because a 1024-thread block
 * cannot be placed on an SM that k_fill_s0_dyn has filled to row 64's
 * co-residency budget, which stalled the whole trial-division chain behind
 * this one block for up to 6.3 ms a slab. Seven call sites launch it -- three
 * in cofac.cuh, three in pipeline.cuh, one in bench_kernels.cu -- and every
 * one of them must pass exactly TD_SCAN2_THREADS: the kernel indexes
 * s_warp[threadIdx.x >> 5] against TD_SCAN2_WARPS slots, so a stale 1024
 * would write 24 words past the end. That is a silent out-of-bounds, not a
 * crash, so the thread count is checked here as well as the arithmetic.
 *
 * The scan is in place and must stay bit-identical to the Hillis-Steele
 * version it replaces for EVERY input, so the cases cover each boundary of
 * the uint4 tail (nb % 4) and of the chunk (nb % TD_SCAN2_CHUNK), single and
 * multiple chunks, and values that wrap 2^32 -- an exclusive prefix sum over
 * uint32 has one answer mod 2^32 whatever order the partials are formed in,
 * and a kernel that lost the `running` carry or clipped the tail would differ
 * here even though it would still look like a scan. */
static uint32_t sp2_val(int pattern, uint32_t i, uint64_t &rnd_state)
{
    switch (pattern) {
    case 0: return 0u;                       /* all zero: carry must stay 0 */
    case 1: return 1u;                       /* all one: exposes any lost lane */
    case 2: return i + 1u;                   /* ramp */
    case 3:                                  /* wraps 2^32 inside one chunk */
        return 0x40000000u + (i & 3u);
    default:                                 /* random, wraps everywhere */
        rnd_state = rnd_state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(rnd_state >> 32);
    }
}

static void run_scan_pass2()
{
    static const uint32_t nbs[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 19u, 31u, 32u, 33u, 43u, 63u, 64u,
        127u, 128u, 255u, 256u, 257u, 511u, 512u, 513u,
        1021u, 1022u, 1023u, 1024u, 1025u, 1026u, 1027u,
        2047u, 2048u, 2049u, 3071u, 3072u, 3073u,
        4095u, 4096u, 4097u, 6144u, 8191u, 8192u, 8193u
    };
    const size_t   ncase = sizeof nbs / sizeof *nbs;
    uint32_t nmax = 0u;                 /* from the table, never hardcoded: a */
    for (size_t c = 0; c < ncase; c++)  /* new case must not overflow the      */
        if (nbs[c] > nmax) nmax = nbs[c];   /* buffers or break the count below */
    uint32_t *d = nullptr;
    if (cudaMalloc(&d, (size_t)nmax * 4)) { cuda_ok("cudaMalloc (scan_pass2)"); return; }

    std::vector<uint32_t> in(nmax), out(nmax), ref(nmax);
    long bad = 0, n = 0, launched = 0;
    for (int pattern = 0; pattern < 5; pattern++) {
        uint64_t rnd_state = 0x9E3779B97F4A7C15ull ^ (uint64_t)pattern;
        for (size_t c = 0; c < ncase; c++) {
            const uint32_t nb = nbs[c];
            for (uint32_t i = 0; i < nb; i++) in[i] = sp2_val(pattern, i, rnd_state);
            uint32_t acc = 0u;
            for (uint32_t i = 0; i < nb; i++) { ref[i] = acc; acc += in[i]; }

            cudaMemcpy(d, in.data(), (size_t)nb * 4, cudaMemcpyHostToDevice);
            k_scan_pass2<<<1, TD_SCAN2_THREADS>>>(d, nb);
            cudaMemcpy(out.data(), d, (size_t)nb * 4, cudaMemcpyDeviceToHost);
            launched++;
            for (uint32_t i = 0; i < nb; i++) {
                n++;
                if (out[i] != ref[i]) {
                    if (bad < 5)
                        printf("    scan_pass2(pattern %d, nb=%u)[%u]: dev %u ref %u\n",
                               pattern, nb, i, out[i], ref[i]);
                    bad++;      /* ELEMENTS, the same unit as n: counting
                                 * cases here would print "3 of 342050
                                 * differ" for three wholly broken sizes and
                                 * read like a one-in-100000 flake. */
                }
            }
        }
    }
    cudaFree(d);
    if (!cuda_ok("scan_pass2 kernel")) return;
    check("k_scan_pass2 exclusive scan (device == host)", bad, n);

    /* The launch contract, and the reason for it. Both must be able to fail:
     * widen the kernel back to 1024 and the first fails; drop
     * TD_SCAN2_CHUNK out of step with the thread count and the scan above
     * fails on every nb past one chunk. */
    check("k_scan_pass2 fits row 64's co-residency budget (<= 512 thr, the"
          " free slots on a 1536-thread SM; less on sm_75)",
          TD_SCAN2_THREADS > 512u ? 1 : 0, 1);
    check("k_scan_pass2 chunk == 4 uint32 per thread",
          TD_SCAN2_CHUNK == TD_SCAN2_THREADS * 4u ? 0 : 1, 1);
    check("k_scan_pass2 cases all launched",
          launched == (long)(5 * ncase) ? 0 : 1, 1);

    /* The hazard the __launch_bounds__ exists for: a call site left at the old
     * 1024 threads. Without the bound that launch SUCCEEDS and writes 24 words
     * past s_warp[TD_SCAN2_WARPS]; with it the launch is rejected and the error
     * is impossible to miss. Checked by actually attempting it -- the launch
     * is refused before the kernel runs, so the context survives.
     *
     * The opposite error, a launch NARROWER than TD_SCAN2_THREADS, is caught
     * by the kernel's own blockDim check, which __trap()s. That is deliberately
     * NOT exercised here: __trap() destroys the CUDA context, so every check
     * after it in this process would fail for the wrong reason. Verifying it
     * needs a child process; the guard is cheap and unexercised. */
    uint32_t *d2 = nullptr;
    if (cudaMalloc(&d2, 4096u * 4)) { cuda_ok("cudaMalloc (scan_pass2 bound)"); return; }
    cudaMemset(d2, 0, 4096u * 4);
    (void)cudaGetLastError();
    k_scan_pass2<<<1, 1024>>>(d2, 4096u);
    const cudaError_t over = cudaGetLastError();
    cudaDeviceSynchronize();
    (void)cudaGetLastError();
    cudaFree(d2);
    if (over == cudaSuccess)
        printf("    a 1024-thread launch was ACCEPTED: s_warp overrun is live\n");
    else
        printf("    a 1024-thread launch is rejected: %s\n", cudaGetErrorString(over));
    check("k_scan_pass2 rejects an over-wide launch", over == cudaSuccess ? 1 : 0, 1);
}

int main()
{
    printf("[xftest] the transform's fast path and its device primitives, device against host\n");
    run_prim();
    run_fast();
    run_batch8();
    run_compact_walk();
    run_ss_phase();
    run_scan_pass2();
    printf("%d of %d checks failed\n", fails, checks);
    return (checks > 0 && fails == 0) ? 0 : 1;
}
