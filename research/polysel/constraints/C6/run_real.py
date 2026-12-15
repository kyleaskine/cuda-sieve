import model,sys
cf,gam,t,w=[float(x) for x in sys.argv[1:5]]; kfun=sys.argv[5]
for D in (120,150,200,250):
    base=model.best(D,1,cf,gam,t,w,'full',kfun=kfun)
    c1=None; out=[]
    for k in (1,2,3,4,6,8,16):
        r=model.best(D,k,cf,gam,t,w,'copp',kfun=kfun,nb=22)
        if k==1: c1=r['cost']
        out.append(f"k{k}:{r['cost']/c1:.3f}")
    print(f"cf={cf} gam={gam} t={t} w={w} {kfun} D={D} full: mat%={100*base['mat']/base['cost']:.0f} B={base['Br']:.1e} S={base['S']:.1e} d={base['d']} | copp1/full={c1/base['cost']:.2f} | cost(k)/cost(1): "+" ".join(out),flush=True)
