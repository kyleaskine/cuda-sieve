// Exhaustive smoothness census over a<=|A|, 1<=b<=A for F(a,b)=sum c_i a^i b^(d-i), G(a,b)=a-b*m.
// Exact: residuals are divided by every prime <= B; smooth iff residual==1; "1LP" iff residual<=L=B^lpexp (then prime since <B^2).
// usage: sieve inst.txt A lpexp bstart bstep > out.txt  (rows b = bstart, bstart+bstep, ...)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef unsigned __int128 u128;
typedef __int128 i128;
typedef unsigned long long u64;
static u128 parse(const char *s) { u128 v = 0; for (; *s >= '0' && *s <= '9'; s++) v = v * 10 + (*s - '0'); return v; }
static u64 gcd(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
#define NB 128
#define BINF 8.0
static u64 cnt[NB][NB][4]; // [binF][binG][tot, F, G, FG]  for smooth
static u64 cnt1[NB][NB][4];
static u64 cnt2[NB][NB][4]; // strata by size of the rough part (primes<=P0 removed), smooth events
int main(int argc, char **argv) {
    FILE *fp = fopen(argv[1], "r");
    int A = atoi(argv[2]); double lpexp = atof(argv[3]); int bstart = atoi(argv[4]), bstep = atoi(argv[5]); long P0 = atol(argv[6]);
    char s1[256], s2[256], s3[256];
    fscanf(fp, "%255s %255s %255s", s1, s2, s3);
    int d; char ms[256]; long B;
    fscanf(fp, "%d %255s %ld", &d, ms, &B);
    u128 m = parse(ms);
    i128 c[16];
    for (int i = 0; i <= d; i++) { fscanf(fp, "%255s", s1); c[i] = (i128)parse(s1); }
    long cap = 400000; u64 *pp = malloc(cap * 8); int *nr = malloc(cap * 4); u64 *rt = malloc(cap * 8 * 8);
    long np = 0;
    // roots: lines "p k r1..rk"
    {
        u64 p; int k;
        while (fscanf(fp, "%llu %d", &p, &k) == 2) {
            pp[np] = p; nr[np] = k;
            for (int j = 0; j < k; j++) { u64 r; fscanf(fp, "%llu", &r); rt[np * 8 + j] = r; }
            np++;
        }
    }
    char *comp = calloc(B + 1, 1); u64 *pr = malloc(sizeof(u64) * (B / 5 + 100)); long npr = 0;
    for (long i = 2; i <= B; i++) { if (!comp[i]) { pr[npr++] = i; for (long j = i * i; j <= B; j += i) comp[j] = 1; } }
    // map prime -> index in pp (roots) via array
    long *ridx = malloc((B + 1) * sizeof(long)); for (long i = 0; i <= B; i++) ridx[i] = -1;
    for (long i = 0; i < np; i++) ridx[pp[i]] = i;
    double lnB = log((double)B);
    u128 L = (u128)pow((double)B, lpexp);
    long W = 2L * A + 1;
    u128 *rF = malloc(W * sizeof(u128)), *rG = malloc(W * sizeof(u128));
    double *lF = malloc(W * sizeof(double)), *lG = malloc(W * sizeof(double)), *qF = malloc(W * sizeof(double)), *qG = malloc(W * sizeof(double));
    char *ok = malloc(W);
    for (int b = bstart; b <= A; b += bstep) {
        for (long ia = 0; ia < W; ia++) {
            long a = ia - A;
            ok[ia] = gcd((u64)labs(a), (u64)b) == 1;
            if (!ok[ia]) continue;
            // F(a,b) = sum c_i a^i b^(d-i)
            i128 val = 0, ap = 1, bp[16]; bp[0] = 1; for (int i = 1; i <= d; i++) bp[i] = bp[i - 1] * b;
            for (int i = 0; i <= d; i++) { val += c[i] * ap * bp[d - i]; ap *= a; }
            i128 g = (i128)a - (i128)b * (i128)m;
            rF[ia] = val < 0 ? (u128)(-val) : (u128)val;
            rG[ia] = g < 0 ? (u128)(-g) : (u128)g;
            lF[ia] = log((double)rF[ia]); lG[ia] = log((double)rG[ia]);
        }
        for (long ip = 0; ip < npr; ip++) {
            u64 p = pr[ip];
            if (ip == 0 || (long)p > P0 && (long)pr[ip - 1] <= P0) { if ((long)p > P0) for (long ia = 0; ia < W; ia++) if (ok[ia]) { qF[ia] = log((double)rF[ia]); qG[ia] = log((double)rG[ia]); } }
            // G: root a = m*b mod p
            if (b % p) {
                u64 r = (u64)(((u128)(m % p) * (u64)b) % p);
                long a0 = (long)r; // first a >= -A with a = r mod p
                long start = -A + (((a0 - (-A)) % (long)p) + (long)p) % (long)p;
                for (long a = start; a <= A; a += p) { long ia = a + A; if (!ok[ia]) continue; u128 v = rG[ia]; while (v % p == 0) v /= p; rG[ia] = v; }
            }
            long k = ridx[p];
            if (k >= 0) {
                if (b % p) {
                    for (int j = 0; j < nr[k]; j++) {
                        u64 r = (u64)(((u128)rt[k * 8 + j] * (u64)b) % p);
                        long start = -A + (((long)r - (-A)) % (long)p + (long)p) % (long)p;
                        for (long a = start; a <= A; a += p) { long ia = a + A; if (!ok[ia]) continue; u128 v = rF[ia]; while (v % p == 0) v /= p; rF[ia] = v; }
                    }
                }
            }
            if (b % p == 0 && (u64)(c[d] % p) == 0) { // root at infinity: p | c_d and p | b => p | F for all a
                for (long ia = 0; ia < W; ia++) if (ok[ia]) { u128 v = rF[ia]; while (v % p == 0) v /= p; rF[ia] = v; }
            }
        }
        for (long ia = 0; ia < W; ia++) {
            if (!ok[ia]) continue;
            int bf = (int)(lF[ia] / lnB * BINF), bg = (int)(lG[ia] / lnB * BINF);
            int rf2 = (int)(qF[ia] / lnB * BINF), rg2 = (int)(qG[ia] / lnB * BINF); if (rf2 >= NB) rf2 = NB - 1; if (rg2 >= NB) rg2 = NB - 1;
            if (bf >= NB) bf = NB - 1; if (bg >= NB) bg = NB - 1;
            int sf = rF[ia] == 1, sg = rG[ia] == 1;
            int tf = rF[ia] <= L, tg = rG[ia] <= L;
            cnt[bf][bg][0]++; cnt[bf][bg][1] += sf; cnt[bf][bg][2] += sg; cnt[bf][bg][3] += sf & sg;
            cnt2[rf2][rg2][0]++; cnt2[rf2][rg2][1] += sf; cnt2[rf2][rg2][2] += sg; cnt2[rf2][rg2][3] += sf & sg;
            cnt1[bf][bg][0]++; cnt1[bf][bg][1] += tf; cnt1[bf][bg][2] += tg; cnt1[bf][bg][3] += tf & tg;
        }
    }
    for (int i = 0; i < NB; i++) for (int j = 0; j < NB; j++) if (cnt[i][j][0])
        printf("S %d %d %llu %llu %llu %llu %llu %llu %llu %llu\n", i, j, cnt[i][j][0], cnt[i][j][1], cnt[i][j][2], cnt[i][j][3],
               cnt1[i][j][1], cnt1[i][j][2], cnt1[i][j][3], 0ULL);
    for (int i = 0; i < NB; i++) for (int j = 0; j < NB; j++) if (cnt2[i][j][0])
        printf("R %d %d %llu %llu %llu %llu\n", i, j, cnt2[i][j][0], cnt2[i][j][1], cnt2[i][j][2], cnt2[i][j][3]);
    return 0;
}
