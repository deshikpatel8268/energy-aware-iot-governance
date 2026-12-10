"""Loader for the frozen synthetic datasets (datasets/instances/*.json). Returns the same tuple as the generators:
(arcs, e, b, c, u, witness), plus the upgrade-cost models."""
import json, os, numpy as np
DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'instances')
def load_instance(iid, root=DEFAULT_ROOT):
    r = json.load(open(f'{root}/{iid}.json'))
    arcs = list(zip(r['arcs']['tail'], r['arcs']['head']))
    e = np.array([x['score'] for x in r['nodes']]); b = np.array(r['demand_injection_by_service'])
    c = np.array(r['arcs']['cost']); u = np.array(r['arcs']['capacity']); w = np.array(r['arcs']['witness_flow'])
    costs = {k: np.array(v) for k,v in r['upgrade_cost_models'].items()}
    return (arcs, e, b, c, u, w), costs, r['meta']
