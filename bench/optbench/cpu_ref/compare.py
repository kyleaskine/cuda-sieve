import sys  # run from bench/optbench/cpu_ref
def load(paths):
    s=set(); raw=0
    for p in paths:
        with open(p) as f:
            for line in f:
                if line[0]=='#' or ':' not in line: continue
                raw+=1
                a,b=line.split(':',1)[0].split(',')
                s.add((int(a),int(b)))
    return raw,s
import glob
lraw,L=load(sorted(glob.glob('raw/c147.c?.rels')))
print('las raw',lraw,'unique',len(L))
for name in ('gpu','gpuoff'):
    graw,G=load(['raw/c147.%s.rel'%name])
    both=len(L&G)
    print(name,'raw',graw,'unique',len(G),'both',both,'only_las',len(L)-both,'only_gpu',len(G)-both)
