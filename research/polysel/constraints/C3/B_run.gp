read("B_chain.gp");
\\ N: ~12 digit own composite
N = mkN(20); print("N = ", N, " bits ", #binary(N));
d = 3;
m = floor(N^(1/(d+1)))+1; while(poldegree(basem(N,d,m))<>d, m++);
f0 = basem(N,d,m); print("base-m: m=", m, "  f0=", f0);
A = 450; Bd = 1500;

\\ V0: baseline (leading coeff whatever base-m gives)
chain(N, m, f0, A, Bd, "V0 baseline base-m, irreducible?");

\\ V0m: monic version, m = floor(N^(1/d)), f = x^3 + ...
mm = floor(N^(1/d)); fm = basem(N,d,mm); print("monic: m=",mm," f=",fm);
chain(N, mm, fm, A, Bd, "V0m monic base-m");

\\ V1: force a non-monic leading coefficient 6 by rotation f0 + k*x^(d-1)*(x-m) (keeps f(m)=N, g=x-m)
k = 6 - pollead(f0); f1 = f0 + k*x^(d-1)*(x-m);
chain(N, m, f1, A, Bd, "V1 non-monic (lead 6) via rotation");

\\ V2: non-maximal order: f(x) = 7^d h(x/7), root 7m   (index of Z[alpha] in O_K divisible by 7^(d(d-1)/2) at least)
f2 = 7^d*subst(f0,x,x/7);
chain(N, 7*m, f2, A, Bd, "V2 scaled x->7x (huge index, still primitive?)");
