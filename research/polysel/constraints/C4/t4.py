import sys,time,faulthandler; sys.path.insert(0,'.')
faulthandler.dump_traceback_later(40, exit=True)
import lib
from lib import *
d=4
N,p,q=genN(100,3)
m=iroot(N,d+1); a,b=m,1
orig=lib.cvp_enum
def wrap(G,y,bound):
    t=time.time(); r=orig(G,y,bound); print("cvp bound %.3e sols %d t %.2f"%(float(bound),len(r),time.time()-t),flush=True); return r
lib.cvp_enum=wrap
print(best_f(a,b,N,d,3,1)[2])
