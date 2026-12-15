A=60; B=300000; L=floor(B^1.5);
c=[667926078597003,261698289840930,405984715834616,886008531518026]; m=886008531518030; d=3;
res(n)={my(f=factor(abs(n),B), r=1); for(i=1,#f~, if(f[i,1]>B, r*=f[i,1]^f[i,2])); r};
nt=0;nf=0;ng=0;nfg=0;mf=0;mg=0;mfg=0;
{for(b=1,A, for(a=-A,A, if(gcd(a,b)!=1,next);
  F=sum(i=0,d,c[i+1]*a^i*b^(d-i)); G=a-b*m; rf=res(F); rg=res(G);
  nt++; sf=(rf==1); sg=(rg==1); nf+=sf; ng+=sg; nfg+=sf&&sg;
  tf=(rf<=L); tg=(rg<=L); mf+=tf; mg+=tg; mfg+=tf&&tg));}
print(nt," ",nf," ",ng," ",nfg," ",mf," ",mg," ",mfg);
