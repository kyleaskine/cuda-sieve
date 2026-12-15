import numpy as np
import e2_practical_model as e
e.LNB = np.linspace(np.log(2e3), np.log(1e8), 100)[:, None, None]
e.LNH = np.linspace(np.log(3), np.log(1e8), 500)[None, :, None]
L10=np.log(10)
for D in (26, 40, 60):
    r2=[(e.best(D,d,2)[0]/L10,d) for d in range(2,9)]
    r3=[(e.best(D,d,3)[0]/L10,d) for d in range(2,12)]
    print(D,"t=2 log10W by d:",[(d,round(w,2)) for w,d in r2]); print(D,"t=3 log10W by d:",[(d,round(w,2)) for w,d in r3])
