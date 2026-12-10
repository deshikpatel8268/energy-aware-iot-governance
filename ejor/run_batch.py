import sys, os
if '--generate' in sys.argv: os.environ['EJOR_SOURCE'] = 'generate'; sys.argv.remove('--generate')   # rebuild instances from seeds
if '--use-frozen' in sys.argv: os.environ['EJOR_SOURCE'] = 'frozen'; sys.argv.remove('--use-frozen')  # default: read datasets/instances/*.json
import sys, time, json
from exp_lib import *
# usage: run_batch.py NAME n seeds(a-b) topo slack_lo slack_hi delta hetero Ts(csv) Tall_max do_milp tl
name=sys.argv[1]; n=int(sys.argv[2]); a,b=map(int,sys.argv[3].split('-')); topo=sys.argv[4]
slack=(float(sys.argv[5]),float(sys.argv[6])); delta=float(sys.argv[7]); hetero=bool(int(sys.argv[8]))
Ts=tuple(int(x) for x in sys.argv[9].split(',')); Tall=int(sys.argv[10]); dm=bool(int(sys.argv[11])); tl=float(sys.argv[12])
rows=[]; t0=time.time()
for s in range(a,b):
    rows+=run_instance(n,s,slack=slack,topo=topo,delta=delta,hetero=hetero,Ts=Ts,Tall_max=Tall,do_milp=dm,tl=tl)
    save(f'results/{name}.csv',rows)
    print(name,'seed',s,'done  elapsed %.0fs'%(time.time()-t0),flush=True)
print('FINISHED',name,flush=True)
