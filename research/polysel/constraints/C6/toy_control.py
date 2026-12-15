import toy_mnfs
# one number field only: relations need only F(a,b) smooth; rational side unconstrained
r=toy_mnfs.run(700845253,1,'distinct',norat=True,seed=1,verbose=True)
print('result',r,'rational product square?',toy_mnfs.STATS)
