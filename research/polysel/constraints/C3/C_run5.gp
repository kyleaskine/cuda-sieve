\\ ceiling of alpha if f has the maximal possible number of distinct projective roots (q_p = min(d, p+1)) at every prime p <= Q
\\ (E_p = q p/(p^2-1) for simple roots; remaining primes at the random mean q_p=1), versus all-random.
read("C_lib.gp");
alphaceil(d, Q, Ptot) = {my(a); a=0.; forprime(p=2, Ptot, my(q); q = if(p<=Q, min(d,p+1), 1); a += log(p)*(1/(p-1) - q*p/(p^2-1))); a};
{
foreach([5,6], d, print("d=",d,":  random-mean alpha (q_p=1 for all p<=2000) = ", alphaceil(d,1,2000));
   foreach([3,5,7,11,13,23], Q, printf("   max roots at all p<=%2d : alpha = %7.3f   (gain vs random mean %.3f)\n", Q, alphaceil(d,Q,2000), alphaceil(d,1,2000)-alphaceil(d,Q,2000))));
}
\\ the same, but only when achieved by f = prod of distinct linear factors mod p for p=2,3 impossible beyond degree p+1: shown by min(d,p+1)
