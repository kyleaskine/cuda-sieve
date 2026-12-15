\\ Line B: toy end-to-end NFS chain (relations -> parity matrix -> square roots -> gcd).
\\ Algebraic-side ideal valuations are computed exactly in the MAXIMAL order (PARI idealfactor), so non-monic and
\\ non-maximal-order f need no special treatment; quadratic characters kill unit/class-group obstructions.
\\ Reducible f = prod f_i is handled componentwise (product algebra), with all sign choices for the square roots.
\\ Run:  gp -q B_chain.gp
setrand(2024);

smoothq(n,Bd) = {my(fa); n=abs(n); if(n<=1, return(1)); fa=factor(n,Bd); fa[#fa~,1] <= Bd};

\\ chain(N, M, f, A, Bd, label, quiet): f in Z[x] primitive, f(M)=0 mod N, rational side a - b*M.
chain(N, M, f, A, Bd, label) = {
  my(fl); my(nc); my(d); my(fp); my(cs); my(hs); my(nfs);
  fl=factor(f); nc=matsize(fl)[1]; d=poldegree(f); fp=deriv(f,x);
  cs=vector(nc, i, pollead(fl[i,1]));
  hs=vector(nc, i, my(h,c,dd); h=fl[i,1]; c=cs[i]; dd=poldegree(h); subst(c^(dd-1)*subst(h,x,x/c), x, y));
  nfs=vector(nc, i, nfinit(hs[i]));
  printf("---- %s\n  N=%d  M=%d  deg f=%d  factors:", label, N, M, d);
  for(i=1,nc, printf(" [deg %d lead %d mult %d]", poldegree(fl[i,1]), cs[i], fl[i,2])); print();
  if(gcd(pollead(f), N)<>1, printf("  gcd(lead,N)=%d: free factor, stop\n", gcd(pollead(f),N)); return(gcd(pollead(f),N)));
  if(subst(f,x,M) % N, error("f(M) != 0 mod N"));
  my(fpM); my(g); fpM=subst(fp,x,M); g=gcd(fpM,N);
  if(g>1, printf("  gcd(f'(M),N)=%d (free factor if proper)\n", g));
  for(i=1,nc, if(poldegree(hs[i])>1, printf("  comp %d: disc(h)=%d disc(K)=%d index[O_K:Z[c*alpha]]=%d\n", i, poldisc(hs[i]), nfs[i].disc, sqrtint(abs(poldisc(hs[i])/nfs[i].disc)))));
  \\ quadratic characters: per component 16 pairs (q, s), f_i(s)=0 mod q
  my(chars); chars=List();
  for(i=1,nc, my(cnt); cnt=0; forprime(q=Bd+1, 10^6, if(cnt>=16, break); my(rs); rs=polrootsmod(fl[i,1],q); for(j=1,#rs, if(cnt<16, cnt++; listput(chars,[q,lift(rs[j])])))));
  my(rels); rels=List();
  for(b=1,A, for(a=-A,A, if(gcd(a,b)<>1, next);
     my(r,Fv); r=a-b*M; if(r==0 || !smoothq(r,Bd), next);
     Fv=b^d*subst(f,x,a/b); if(Fv==0 || !smoothq(Fv,Bd), next);
     listput(rels,[a,b]); if(#rels>=1100, break(2))));
  my(nr); nr=#rels; printf("  smooth relations: %d\n", nr);
  my(keymap,nk,cols); keymap=Map(); nk=0; cols=List();
  for(k=1,nr, my(a,b,ks,r); a=rels[k][1]; b=rels[k][2]; ks=List(); r=a-b*M;
     if(r<0, listput(ks,"sgn"));
     my(fr); fr=factor(abs(r)); for(j=1,#fr~, if(fr[j,2]%2, listput(ks,[0,fr[j,1]])));
     for(i=1,nc, my(c,el,id); c=cs[i]; el=Mod((c*a-b*y)/c, hs[i]); id=idealfactor(nfs[i], el);
        for(j=1,#id~, my(pr); pr=id[j,1]; if(id[j,2]%2, listput(ks,[i,pr[1],pr[2]]))));
     for(j=1,#chars, my(q,s); q=chars[j][1]; s=chars[j][2]; if(kronecker((a-b*s)%q,q)==-1, listput(ks,["chi",j])));
     my(idx); idx=List(); for(j=1,#ks, if(!mapisdefined(keymap,ks[j]), nk++; mapput(keymap,ks[j],nk)); listput(idx, mapget(keymap,ks[j])));
     listput(cols, Vec(idx)));
  printf("  parity rows: %d, relations: %d\n", nk, nr);
  if(nr < nk+3, print("  NOT ENOUGH RELATIONS"); return(0));
  my(Mx); Mx=matrix(nk,nr); for(k=1,nr, for(j=1,#cols[k], Mx[cols[k][j],k]=1));
  my(Kr); Kr=matker(Mod(Mx,2)); printf("  kernel dim: %d\n", #Kr);
  my(tried,nsqfail,fvec,signs_ok,signs_tot,evalfail,found); tried=0;nsqfail=0;fvec=0;signs_ok=0;signs_tot=0;evalfail=0;found=0;
  for(t=1, min(#Kr,30),
     my(v,S); v=lift(Kr[,t]); S=List(); for(k=1,nr, if(v[k], listput(S,rels[k])));
     tried++;
     my(Rat); Rat=prod(k=1,#S, S[k][1]-S[k][2]*M); if(Rat<=0 || sqrtint(Rat)^2<>Rat, error("rational side not a positive square"));
     my(Yv,sqv,fail); Yv=Mod(fpM*sqrtint(Rat), N); sqv=vector(nc); fail=0;
     for(i=1,nc, my(c,hi,P); c=cs[i]; hi=hs[i]; P=Mod(1,hi);
        for(k=1,#S, P *= Mod((c*S[k][1]-S[k][2]*y)/c, hi));
        my(rts); rts=nfroots(nfs[i], x^2 - lift(P));
        if(#rts==0, fail=1; break);
        my(fd); fd=Mod(subst(fp,x,y/c), hi);
        \\ element of K_i as polynomial in y=c*alpha, then rewritten in x=alpha (y -> c*x)
        sqv[i] = subst(lift(fd*Mod(lift(rts[1]),hi)), y, c*x));
     if(fail, nsqfail++; next);
     my(got); got=0;
     for(sg=0, 2^nc-1,
        my(parts,Gx,Xv,ok); parts=vector(nc,i, Mod(if(bittest(sg,i-1),-1,1)*sqv[i], fl[i,1]));
        Gx = if(nc==1, lift(parts[1]), lift(chinese(parts)));
        Xv=0; ok=1; iferr(Xv=lift(subst(Gx,x,Mod(M,N))), E, ok=0);
        if(!ok, evalfail++; next);
        signs_tot++;
        my(gg); gg=gcd(lift(Mod(Xv,N)-Yv),N); if(gg>1 && gg<N, signs_ok++; got=1; found=gg));
     if(got, fvec++));
  printf("  kernel vectors tried=%d  no-sqrt-in-K=%d  denominators-not-invertible=%d  vectors giving a factor=%d  sign combos giving factor %d of %d\n", tried, nsqfail, evalfail, fvec, signs_ok, signs_tot);
  if(found, printf("  FACTOR: %d x %d\n", found, N/found));
  found
}

\\ ---------- test polynomials -------------------------------------------------------------------------
\\ own random composite, ~ 13 digits: N = p*q ; base-m expansion with m ~ N^(1/4)
mkN(bits) = {my(p,q); p=nextprime(random(2^bits)+2^(bits-1)); q=nextprime(random(2^bits)+2^(bits-1)); while(p==q, q=nextprime(q+1)); p*q};
basem(N, d, m) = {my(c,n); c=digits(N,m); n=#c; if(n<>d+1, return(0)); sum(i=1,n, c[i]*x^(n-i))};   \\ f(m)=N
