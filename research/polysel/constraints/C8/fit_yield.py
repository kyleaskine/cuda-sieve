import json,math,collections,statistics as st
rows=[json.loads(l) for l in open('/home/harryw/cuda-sieve-experimental/bench/polysel/cells.jsonl')]
by=collections.defaultdict(list)
for r in rows:
    if r.get('E_best_common') and r.get('urel_per_q') and r.get('sec_per_urel') and r['name']!='c100':
        by[r['name']].append((math.log(r['E_best_common']),math.log(r['urel_per_q']),math.log(r['sec_per_urel'])))
# pooled within-size regression (demeaned)
X=[];Y=[];Z=[]
for k,v in by.items():
    mx=st.mean(a for a,_,_ in v); my=st.mean(b for _,b,_ in v); mz=st.mean(c for _,_,c in v)
    print(k,len(v),'sd lnE %.3f sd lnY %.3f'%(st.pstdev([a for a,_,_ in v]),st.pstdev([b for _,b,_ in v])))
    for a,b,c in v: X.append(a-mx);Y.append(b-my);Z.append(c-mz)
def ols(x,y):
    sxx=sum(a*a for a in x); b=sum(a*c for a,c in zip(x,y))/sxx
    res=[c-b*a for a,c in zip(x,y)]; n=len(x)
    s=math.sqrt(sum(r*r for r in res)/(n-1-len(by)))
    se=s/math.sqrt(sxx); return b,se,s
print('n',len(X))
print('yield elasticity kappa = dlnY/dlnE: %.3f +- %.3f, resid sd %.3f'%ols(X,Y))
print('sec/urel elasticity: %.3f +- %.3f, resid sd %.3f'%ols(X,Z))
# only cado cells with multiple windows? 
