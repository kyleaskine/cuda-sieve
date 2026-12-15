import sys,time,faulthandler; sys.path.insert(0,'.')
faulthandler.dump_traceback_later(60, exit=True)
from lib import *
d=4
N,p,q=genN(100,3)
m=iroot(N,d+1); a,b=m,1
for P,Q in ((1,1),(3,1),(1,3),(8,1),(100,1)):
    t=time.time()
    ph,f,c=best_f(a,b,N,d,P,Q)
    print(P,Q,"c",c,"log2||F||",0.5*math.log2(ph),"time",time.time()-t, flush=True)
