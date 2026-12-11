import subprocess,os,time
CH=6
AL='SSA:sm=auto,vf=0,alloc=multi2,sa=AB,v=0;SSA:sm=auto,vf=0,alloc=neyman2,sa=AB,v=0'
jobs=[]
def add(kind,n,sd,Bs,R,meths,tag,ms='0.3',vec='0'):
    for r0 in range(0,R,CH):
        rr=min(CH,R-r0); fn=f'results/{kind}{n}s{sd}p0_{tag}'+(f'.r{r0}' if r0 else '')+'.pkl'
        jobs.append((fn,dict(REP0=str(r0)),['python3','run_exp.py',kind,str(n),str(sd),'0',Bs,str(rr),meths,tag,ms,vec]))
for k,n,sd in [('B',70,0),('A',70,0),('B',150,0),('A',150,0)]: add(k,n,sd,'180',12,AL,'e3al')
pend=[j for j in jobs if not os.path.exists(j[0])]; run=[]
while pend or run:
    run=[(p,f) for p,f in run if p.poll() is None]
    while pend and len(run)<1:
        fn,env,cmd=pend.pop(0); print('RUN',fn,flush=True); run.append((subprocess.Popen(['nice','-n','10']+cmd,env={**os.environ,**env},stdout=subprocess.DEVNULL),fn))
    time.sleep(5)
print('ALL DONE',flush=True)
