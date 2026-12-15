import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t0lib
t=time.time(); print(t0lib.phase_ropt(t0lib.get(sys.argv[1])), 'elapsed %.1f' % (time.time()-t))
