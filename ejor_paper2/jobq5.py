import subprocess,os,time
CH=6
SN='SSA:sm=auto,vf=1,alloc=multi2,sa=H1,v=0'
jobs=[]
def add(kind,n,sd,Bs,R,meths,tag,ms='0.3',vec='0'):
    for r0 in range(0,R,CH):
        rr=min(CH,R-r0); fn=f'results/{kind}{n}s{sd}p0_{tag}'+(f'.r{r0}' if r0 else '')+'.pkl'
        jobs.append((fn,dict(REP0=str(r0)),['python3','run_exp.py',kind,str(n),str(sd),'0',Bs,str(rr),meths,tag,ms,vec]))
cases=[('B',70,0,24),('A',70,0,24),('B',150,0,24),('A',150,0,24),('A',70,2,12),('A',150,1,12),('B',300,0,12),('A',300,0,6)]
for k,n,sd,R in cases: add(k,n,sd,'180',R,SN,'e3n')
add('C',500,0,'90,180',12,SN,'e3n'); add('C',1000,0,'60,90',12,SN,'e3n')
pend=[j for j in jobs if not os.path.exists(j[0])]; run=[]
while pend or run:
    run=[(p,f) for p,f in run if p.poll() is None]
    while pend and len(run)<1:
        fn,env,cmd=pend.pop(0); print('RUN',fn,flush=True); run.append((subprocess.Popen(['nice','-n','10']+cmd,env={**os.environ,**env},stdout=subprocess.DEVNULL),fn))
    time.sleep(5)
print('ALL DONE',flush=True)
