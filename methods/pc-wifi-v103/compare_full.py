"""Check full native reruns against published V103, not teleoperation scores."""
from pathlib import Path
import json,argparse,hashlib
import numpy as np
def load(p):return json.loads(p.read_text(encoding='utf8'))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-cases',required=True,type=Path)
    ap.add_argument('--runs',required=True,nargs=4,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    if a.out.exists():ap.error('Use a new output')
    rows=[];seen=set()
    for folder in a.runs:
        actual=load(folder/'result.json');seed=actual['seed'];assert seed not in seen;seen.add(seed)
        old=a.reference_cases/str(seed);ref=load(old/'result.json')
        fields=('full_route_and_dance_pass','stop_s','actor_sha256','layout_sha256','runner_sha256','fell','collision','final_xy','precision','dance')
        eq={k:ref[k]==actual[k] for k in fields}
        with np.load(folder/'precision/trace.npz',allow_pickle=False) as ir,np.load(old/'precision/trace.npz',allow_pickle=False) as orig:
            same={k:(k in ir.files and np.array_equal(ir[k],orig[k],equal_nan=True)) for k in orig.files}
            same_keys=set(ir.files)==set(orig.files)
        rows.append(dict(seed=seed,sim_stop_s=actual['stop_s'],
            full_route_and_dance_pass=actual['full_route_and_dance_pass'],fell=actual['fell'],collision=actual['collision'],
            actor_sha256=actual['actor_sha256'],selected_report_fields_match=eq,
            same_trace_keys=same_keys,numeric_trace_arrays_match=same,
            report_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()))
    if seen!={619002,619011,619012,619013}:raise ValueError('Wrong seed set')
    passed=all(r['full_route_and_dance_pass'] and not r['fell'] and not r['collision'] and all(r['selected_report_fields_match'].values()) and r['same_trace_keys'] and all(r['numeric_trace_arrays_match'].values()) for r in rows)
    with a.out.open('x',encoding='utf8') as f:json.dump(dict(scope='original autonomous V103, 4 known seeds; not PC keys or physical trials',passed=bool(passed),rows=rows),f,indent=2)
    print('Identical full-route native regressions:',passed)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
