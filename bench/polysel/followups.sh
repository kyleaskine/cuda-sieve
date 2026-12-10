#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
cd $REPO
. bench/polysel/numbers.sh
P=third_party/work/polysel; R=$P/runs; L=$P/followups.log
exec >> $L 2>&1
echo "== (a) real polyselect_ropt killed mid-run: do results survive?"
python3 - <<'PY'
import sys, subprocess, os, time, glob
sys.path.insert(0,os.environ['REPO']+'/bench/polysel')
import psel
gpunfs=psel.gpunfs
cell=os.environ['REPO']+'/third_party/work/polysel/runs/c110_x1_w0'
files=sorted(f for f in glob.glob(cell+'/cado/cado/*.upload/*.polyselect1.*') if f[-1].isdigit())
c=gpunfs.best_sizeopt(files,15)
gpunfs.write_ropt_input(c,'/tmp/ropt_kill.in')
area,bf,bg=psel.eval_params(110)
for kill in (3,6):
    out='/tmp/ropt_kill.out%d'%kill
    p=subprocess.Popen([gpunfs.CADO_DIR+'/build/local/polyselect/polyselect_ropt','-t','8','-inputpolys','/tmp/ropt_kill.in','-ropteffort','3','-area','%.1f'%area,'-Bf','%.1f'%bf,'-Bg','%.1f'%bg],stdout=open(out,'w'),stderr=subprocess.STDOUT)
    time.sleep(kill); p.terminate(); p.wait()
    print('killed at %d s: %d root-optimized blocks in the output file (15 candidates, full run ~10.5 s)'%(kill,len(gpunfs.parse_ropt_output(out))))
PY
echo "== (c) ms-gpu / hyb-a with the revised split (45/85%), c120 w0-2, c135 w0-1"
for cell in "c120 1 0" "c120 1 1" "c120 1 2" "c135 1 0" "c135 1 1"; do
  set -- $cell; python3 bench/polysel/run_matrix.py $1 $2 $3 --engines ms-gpu,hyb-a | grep -v '^{' | cut -c1-200
done
echo "== (g) c135 x1 w0 yields at the 160000 band for the other engines"
for e in cado ms-cpu hyb-b; do
  python3 bench/polysel/yield.py c135 $R/c135_x1_w0/$e/$( [ $e = cado ] && echo nfs.poly || echo best.poly ) $R/c135_x1_w0/y_${e}_160k --tag $e | tail -1
done
echo "== (d) patched gpunfs: CADO engine at c110/c120/c135 x1 w0"
for c in c110 c120 c135; do
  python3 bench/polysel/cado_run.py $c $R/new_${c}_x1_w0 | tail -1
  grep -h "root-opt\|polyselect used" $R/new_${c}_x1_w0/console.log 2>/dev/null | cut -c1-200
  python3 bench/polysel/yield.py $c $R/new_${c}_x1_w0/nfs.poly $R/new_${c}_x1_w0/y --tag new_cado | tail -1
done
echo "== (e) native -np deadlines"
bench/polysel/native_np.sh $P/native
echo "== (f) stage-1 deadline, GPU c110 at stage1_norm=5e16"
for t in 1 8; do
  mkdir -p $P/dl; cd $P/dl
  line=$($R/../../../../bench/polysel/ms1.sh c110n_gpu_t${t}_d34 gpu -np1 "poly_deadline=34 stage1_norm=5e16" $t ${NUM[c110]})
  echo "c110 gpu t$t d34 norm5e16: $line wall; hits $(wc -l < c110n_gpu_t${t}_d34.dat.m)"
  cd $REPO
done
echo "== (h) nps to completion on the c135 5.9M-hit file (8 slices)"
python3 - <<'PY'
import sys, subprocess, os, time
sys.path.insert(0,os.environ['REPO']+'/bench/polysel')
import psel
w=os.environ['REPO']+'/third_party/work/polysel/runs/c135_x1_w0/ms-gpu-s55'
w=os.environ['REPO']+'/third_party/work/polysel/runs/c135_x1_w0/ms-gpu/g'
lines=open(w+'/x.dat.m').read().splitlines()
print('hits in file', len(lines))
n=psel.number('c135'); t0=time.time(); ps=[]
for i in range(8):
    d='/tmp/nps_full%d'%i; os.makedirs(d,exist_ok=True)
    for f in os.listdir(d): os.remove(os.path.join(d,f))
    open(d+'/x.dat.m','w').write('\n'.join(lines[i::8])+'\n')
    ps.append(subprocess.Popen([psel.MSIEVE,'-nps','','-t','1','-s','x.dat','-l','x.log','-nf','x.fb',str(n)],cwd=d,stdout=open(d+'/out','w'),stderr=subprocess.STDOUT))
for p in ps: p.wait()
ms=[]
for i in range(8): ms+=psel.read_ms('/tmp/nps_full%d/x.dat.ms'%i)
ms.sort(key=lambda t:t[2])
print('nps (8 procs, to completion): %.0f s, %d survivors, best norm %.3g'%(time.time()-t0,len(ms),ms[0][2] if ms else 0))
PY
echo "== followups done"
