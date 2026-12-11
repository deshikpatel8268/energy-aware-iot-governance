import subprocess,os,time
CH=6
RAW='SSA:sm=auto,vf=0,sa=H1,v=0;SSA:xf=1,sm=auto,vf=0,sa=H2,v=0'
feats=['gb','gb+lin','pilin','auto']
def sm(f): return 'auto' if f=='auto' else 'auto:'+f
AB=[]
for f in feats:
    AB.append(f'SSA:sm={sm(f)},vf=0,srs=1,sa=AB,v=0')       # unstratified difference estimator (split sample)
    AB.append(f'SSA:sm={sm(f)},vf=0,sa=AB,v=0')             # stratified two-phase (SSE design), multi-functional allocation
    AB.append(f'SSA:sm={sm(f)},vf=0,xf=1,sa=AB,v=0')        # cross-fitted SRS
AB.append('SSA:sm=auto,vf=0,alloc=neyman,sa=AB,v=0'); AB.append('SSA:sm=auto,vf=0,alloc=prop,sa=AB,v=0')
AB+=['GREG','GREGc']; ABS=';'.join(AB)
jobs=[]
def add(kind,n,sd,Bs,R,meths,tag,ms='0.3',vec='0',r0s=None):
    for r0 in range(0,R,CH):
        rr=min(CH,R-r0); fn=f'results/{kind}{n}s{sd}p0_{tag}'+(f'.r{r0}' if r0 else '')+'.pkl'
        jobs.append((fn,dict(REP0=str(r0)),['python3','run_exp.py',kind,str(n),str(sd),'0',Bs,str(rr),meths,tag,ms,vec]))
cases=[('B',70,0,24),('A',70,0,24),('B',150,0,24),('A',150,0,24),('A',70,2,12),('A',150,1,12),('B',300,0,12),('A',300,0,6)]
for k,n,sd,R in cases[:4]: add(k,n,sd,'180',12,ABS,'e3ab')
for k,n,sd,R in cases: add(k,n,sd,'180',R,RAW,'e3raw')
add('C',500,0,'90,180',12,RAW,'e3raw'); add('C',1000,0,'60,90',12,RAW,'e3raw')
pend=[j for j in jobs if not os.path.exists(j[0])]; run=[]
while pend or run:
    run=[(p,f) for p,f in run if p.poll() is None]
    while pend and len(run)<2:
        fn,env,cmd=pend.pop(0); print('RUN',fn,flush=True); run.append((subprocess.Popen(cmd,env={**os.environ,**env},stdout=subprocess.DEVNULL),fn))
    time.sleep(5)
print('ALL DONE',flush=True)
