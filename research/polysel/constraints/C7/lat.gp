\p 60
d=4; N=nextprime(10^40+12345)*nextprime(10^40+777);
setrand(1);
lat(b0,b1)={my(M=matrix(d+2,d+2),K=N^3,best=10^100,R,B,v,mm);
 for(i=1,d+1,M[i,i]=1; M[d+2,i]=lift(Mod(b0,N)^(i-1)*Mod(b1,N)^(d-(i-1)))*K);
 M[d+2,d+2]=N*K;
 R=qflll(M); B=M*R;
 for(j=1,d+2, v=B[,j]; if(v[d+2]==0, mm=vecmax(abs(v[1..d+1])); if(mm>0&&mm<best,best=mm)));
 best};
{for(t=0,13, th=0.02+t*0.03; b1=nextprime(floor(exp(th*log(N)))); b0=random(b1)+1;
  m=lat(b0,b1); print("theta=",th," ln|f|/lnN=",precision(log(m)/log(N),5)," max(1/(d+1),1-d*theta)=",precision(max(1./(d+1),1-d*th),5)));}
