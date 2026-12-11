"""Family C (large networks): same generator as the companion repository's run_study.generate, extended to larger n."""
import numpy as np, sys, time
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
def route(n,arcs,c,b,dest):
 # Valid because this newly generated family has a single common destination.
 a=np.asarray(arcs);m=len(arcs);g=sparse.csr_matrix((c,(a[:,1],a[:,0])),shape=(n,n));_,pred=dijkstra(g,directed=True,indices=dest,return_predecessors=True);index={tuple(ij):q for q,ij in enumerate(arcs)};x=np.zeros(m)
 for src in np.flatnonzero(b>0):
  v=int(src)
  while v!=dest:
   w=int(pred[v]);assert w>=0,(src,v);x[index[v,w]]+=b[src];v=w
 return x

def generate(n,seed,k=4):
 rng=np.random.default_rng(seed+10000*n);ns=max(5,n//10);O=set(range(ns));dest=n-1;rel=list(range(ns,n-1));edges=set()
 def add(i,j):edges.add(tuple(sorted((int(i),int(j)))))
 for i,j in zip(rel,rel[1:]+rel[:1]):add(i,j)
 for i in range(ns):
  for j in rng.choice(rel,3,replace=False):add(i,j)
 for j in rng.choice(rel,4,replace=False):add(dest,j)
 while len(edges)<3*n:
  i,j=rng.choice(rel,2,replace=False);add(i,j)
 arcs=sorted((i,j) for a,b in edges for i,j in [(a,b),(b,a)] if j not in O and i!=dest)
 e=rng.integers(1,100,n).astype(float);e[dest]=1;b=np.zeros((k,n))
 for s in range(k):b[s,:ns]=rng.integers(1,6,ns);b[s,dest]=-sum(b[s,:ns])
 c=np.array([e[i]*e[j] for i,j in arcs]);witness=np.array([route(n,arcs,rng.uniform(1,3,len(arcs)),b[s],dest) for s in range(k)])
 u=witness.sum(0)+rng.uniform(1,4,len(arcs))
 return arcs,e,b,c,u,witness


if __name__=='__main__':
 n=int(sys.argv[1]); seed=int(sys.argv[2]); t=time.time()
 arcs,e,b,c,u,witness=generate(n,seed,4)
 np.savez_compressed(f'familyC/data_large/n{n}_s{seed}.npz',arcs=arcs,energy=e,b=b,c=c,u=u,witness=witness)
 print(n,seed,len(arcs),round(time.time()-t,1),'s')
