import math, numpy as np, json
import e5_region_opt as E
P=json.load(open('poly.json')); s0=P['skew']; lnB=math.log(1e9); S=1e15; af=P['alpha_f']; ag=P['alpha_g']; d=5
c=[float(x) for x in P['f']]; m=float(P['m']); sq=math.sqrt(s0)
E.SKEW[0]=s0
th,lr,Dn,cum=E.build(s0,lnB,NT=6000,NR=900)
rad=E.opt_region(th,lr,Dn,S)
ca,cb=sq*np.cos(th),np.sin(th)/sq
Ft=np.abs(sum(ci*ca**i*cb**(d-i) for i,ci in enumerate(c))); Gt=np.abs(ca-m*cb)
# first-order level set: w_F*(ln|F|+af) + w_G*(ln|G|+ag) = const, w = 1+ln(u) at typical u
uF=(np.log(Ft)+d*np.log(rad)+af)/lnB; uG=(np.log(Gt)+np.log(rad)+ag)/lnB
wF=1+np.log(np.maximum(uF,1.0001)); wG=1+np.log(np.maximum(uG,1.0001))
print("typical boundary u_F (median) %.2f u_G %.2f  weights w_F=%.2f w_G=%.2f"%(np.median(uF),np.median(uG),np.median(wF),np.median(wG)))
wf,wg=np.median(wF),np.median(wG)
pred=-(wf*np.log(Ft)+wg*np.log(Gt))/(d*wf+wg)
lr_=np.log(rad)
mask=(np.arange(len(th))>20)&(np.arange(len(th))<len(th)-20)
# fit offset
off=np.median(lr_[mask]-pred[mask]); resid=lr_[mask]-pred[mask]-off
print("ln r*(theta) vs first-order formula: std of residual = %.3f (ln r* spans %.2f)"%(resid.std(),np.ptp(lr_[mask])))
print("corr = %.4f"%np.corrcoef(lr_[mask],pred[mask])[0,1])
