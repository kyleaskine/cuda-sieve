import model,sys,math
D=int(sys.argv[1]); kfun=sys.argv[2]
base=None
for k in [int(x) for x in sys.argv[3].split(",")]:
    r=model.best(D,k,1.0,1.0,1,1,'copp',kfun=kfun,nb=20)
    if r is None: print(k,None); continue
    if base is None: base=r['cost']
    print(f"D={D} kfun={kfun} k={k} cost/k1={r['cost']/base:.3f} Br={r['Br']:.2e} Ba={r['Ba']:.2e} mat%={100*r['mat']/r['cost']:.0f}",flush=True)
