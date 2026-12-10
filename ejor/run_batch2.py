import sys, os
if '--generate' in sys.argv: os.environ['EJOR_SOURCE'] = 'generate'; sys.argv.remove('--generate')   # rebuild instances from seeds
if '--use-frozen' in sys.argv: os.environ['EJOR_SOURCE'] = 'frozen'; sys.argv.remove('--use-frozen')  # default: read datasets/instances/*.json
import sys, json, time
from exp2 import *
name=sys.argv[1]; cfg=json.loads(sys.argv[2]); n=cfg.pop('n'); a,b=cfg.pop('seeds')
rows=[]; t0=time.time()
for s in range(a,b):
    rows+=run2(n,s,**{k:(tuple(v) if isinstance(v,list) else v) for k,v in cfg.items()})
    save(f'results/{name}.csv',rows); print(name,'seed',s,'done elapsed %.0fs'%(time.time()-t0),flush=True)
print('FINISHED',name,flush=True)
