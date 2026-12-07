"""Full board-loop physics (not Wi-Fi). Output is exclusive; failures retained."""
import argparse,concurrent.futures,json,sys,subprocess
from pathlib import Path
def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=('nominal','fresh','confirmation'),default='nominal')
    p.add_argument('--seconds',type=int,choices=(30,60,120),default=60)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--job',type=int)
    p.add_argument('--workers',type=int,choices=range(1,5),default=3)
    p.add_argument('--controller',type=Path,default=root)
    args=p.parse_args()
    actions=['forward','back','left','right','arcL','arcR','switch','mirror','reverse']
    conditions=[(0,1.)] if args.suite=='nominal' else [(-1.4,.96),(1.8,1.04)]
    if args.suite=='confirmation':conditions=[(-1.1,1.035),(1.55,.945),(.85,1.07)]
    cases=[(k,r,mu) for r,mu in conditions for k in actions]
    if args.job is not None:
        sys.path.insert(0,str(args.controller.resolve()/'deployment/scripts'))
        import field_pilot,field_keys,keymap,precision_turn
        import board_physics as b
        b.ROOT=args.controller.resolve()
        assert b.FieldIntent is field_keys.FieldIntent
        for module in (b.fp,field_keys,keymap,precision_turn):
            assert Path(module.__file__).parent==b.ROOT/'deployment/scripts'
        b.setup(root/'sim_bench')
        k,r,mu=cases[args.job];d=args.seconds
        seq=None
        if k in ('switch','mirror'):
            l,h=('arcL','arcR') if k=='switch' else ('arcR','arcL')
            seq=[('forward',10),(l,10),('forward',5),(h,10),('forward',5),
                 ('idle',1),('back',10),('idle',1),('left',10),('right',10),('idle',1)]
        elif k=='reverse':
            seq=[('forward',15),('back',15),('forward',15),('back',15)]
        row=b.run('v35',k if not seq else 'forward',0,r,mu,sequence=seq,duration=d,endurance=True)
        print(json.dumps(dict(name=k,roll=r,friction=mu,**row)));return
    dst=args.out.resolve()
    def one(i):
        raw=subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'--job',str(i),'--seconds',str(args.seconds),'--suite',args.suite,'--controller',str(args.controller.resolve()),'--out',str(dst)],encoding='utf8')
        return json.loads(raw)
    with dst.open('x',encoding='utf8') as f,concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(one,range(len(cases))):
            print(json.dumps(r),file=f,flush=True)
            print(r['name'],r['roll'],r['passed'],r['guard'],[(s['key'],s['active_writes'],sum(w['pass_window'] for w in s['windows']),s['end_m'],round(s['cross_m'],2)) for s in r['segments']],flush=True)
if __name__=='__main__':main()
