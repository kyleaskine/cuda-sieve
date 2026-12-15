import model
for D in (150,200):
  for t in (1,3,10,30):
    c={k:model.best(D,k,0.1,1.2,t,0.01,'copp',kfun='lat',nb=22)['cost'] for k in (1,2,3)}
    print(f"D={D} t={t}: k2/k1={c[2]/c[1]:.3f} k3/k1={c[3]/c[1]:.3f}",flush=True)
