\\ Part C3: how thin is the set of cyclic (C3) cubics in a coefficient box?  fraction of random cubics (|a_i|<=H) that are
\\ irreducible with square discriminant (Galois group C3).  Disc of a3 x^3+a2 x^2+a1 x+a0 computed by formula.
setrand(8);
cubdisc(a,b,c,d) = b^2*c^2 - 4*a*c^3 - 4*b^3*d - 27*a^2*d^2 + 18*a*b*c*d;
run3(H, n) = {my(hit, tot, a, b, c, d, D); hit=0; tot=0;
  for(i=1, n, a=random(2*H+1)-H; if(a==0, next); b=random(2*H+1)-H; c=random(2*H+1)-H; d=random(2*H+1)-H; tot++;
    D=cubdisc(a,b,c,d); if(D>0 && issquare(D), if(polisirreducible(a*x^3+b*x^2+c*x+d), hit++)));
  [hit, tot]};
prev = 0;
{ foreach([10,20,40,80,160,320,640], H, my(r, f); r = run3(H, 3000000); f = r[1]/r[2];
  printf("H=%4d  C3 cubics %5d / %d = %.3e", H, r[1], r[2], f);
  if(prev>0 && f>0, printf("   local exponent of fraction vs H: %.2f", log(f/prev)/log(2)));
  print(); prev=f); }
