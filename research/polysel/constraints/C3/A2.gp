setrand(99);
dens(d,H,n) = {my(r,c,f); r=0;c=0; for(i=1,n, f=sum(j=0,d,(random(2*H+1)-H)*x^j); if(poldegree(f)<>d,next); c++; if(!polisirreducible(f), r++)); [r,c,r/c]};
Dl=[3,4,5,6]; Hl=[2,5,10,30,100,1000,100000];
{
for(i=1,#Dl, for(j=1,#Hl, my(dd,hh,n,v); dd=Dl[i]; hh=Hl[j]; n=20000; v=dens(dd,hh,n);
   printf("d=%d H=%6d  reducible %d / %d = %.5f   H*frac=%.3f\n",dd,hh,v[1],v[2],v[3],hh*v[3])));
}
