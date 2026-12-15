import sys,glob,subprocess,time
sys.path.insert(0,'research/polysel/T1_evaluator/scripts')
import eprime as e
SCORE='third_party/cado-nfs/build/local/polyselect/score'
P={100:(377487360000.0, 67108864.0, 33554432.0),110:(2013265920000.0, 134217728.0, 67108864.0),120:(5033164800000.0, 268435456.0, 134217728.0),135:(50331648000000.0, 1073741824.0, 536870912.0),150:(402653184000000.0, 2147483648.0, 2147483648.0)}
files=['c100_x1_w0/cado','c100_x1_w1/hyb-b','c100_x1_w0/ms-cpu','c100_x3_w0/ms-gpu','c110_x1_w0/cado','c110_x1_w1/cado','c110_x1_w0/ms-cpu','c110_x1_w0/pool_k240','c120_x1_w0/cado','c120_x1_w2/cado','c120_x1_w0/ms-gpu','c120_x1_w0/pool_k320','c135_x1_w0/cado','c135_x1_w1/hyb-b','c135_x3_w0/ms-cpu','c150_x1_w0/cado','c150_x1_w0/ms-gpu','c150_x1_w0/hyb-a']
worst=0
for f in files:
    d=int(f[1:4])
    for fn in ('nfs.poly','best_common.poly'):
        path='third_party/work/polysel/runs/%s/%s'%(f,fn)
        try: p=e.read_poly(path)
        except Exception: continue
        area,Bf,Bg=P[d]
        t=time.time()
        mine=e.murphy_e(p,Bf,Bg,area); dt=time.time()-t
        r=subprocess.run([SCORE,'-Bf','%.1f'%Bf,'-Bg','%.1f'%Bg,'-area','%.6g'%area,path],capture_output=True,text=True)
        ref=float(r.stdout.strip().splitlines()[-1])
        print(f,fn,p.d,'%.5g %.5g %.5f'%(mine,ref,mine/ref-1),'%.2fs'%dt)
        worst=max(worst,abs(mine/ref-1))
print('worst',worst)
