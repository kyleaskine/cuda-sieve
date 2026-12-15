import toy_mnfs
toy_mnfs.STATS['stopfirst']=False
for k,mode in ((1,'distinct'),(3,'shared'),(3,'distinct')):
    for key in ('square','nonsquare','nontriv','triv','noroot'): toy_mnfs.STATS[key]=0
    toy_mnfs.run(975155341,k,mode,seed=0,verbose=False)
    print(k,mode,{x:toy_mnfs.STATS[x] for x in ('square','nonsquare','noroot','nontriv','triv')},flush=True)
