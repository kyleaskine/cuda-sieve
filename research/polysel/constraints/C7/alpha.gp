{alpha(fn)=my(l=readstr(fn),v=strsplit(l[3]," "),c,f,s=0);
 v=select(t->#t>0,v); c=vector(#v,i,eval(v[i]));
 f=sum(i=1,#c,c[i]*x^(i-1)); forprime(p=2,2000, my(r=#polrootsmod(f,p)); s+=(1/(p-1)-r*p/(p^2-1))*log(p)); s}
