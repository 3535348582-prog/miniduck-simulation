"""Board-local left/right switch identification. No motor import or writes."""
import hashlib,json,time
from pathlib import Path

FILE=Path.home()/'.config/miniduck/field_pilot_feet.json'
SRC=Path(__file__).resolve().parents[1]/'mini_bdx_runtime/mini_bdx_runtime/feet_contacts.py'

def identity():
    return {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in
            [('board',Path('/etc/machine-id')),('feet_driver',SRC),('gpio_driver',SRC.with_name('hardware_io.py'))]}

def infer_order(z,l,r,b):
    if z!=[0,0] or b!=[1,1] or l not in ([0,1],[1,0]) or r!=l[::-1]:
        raise ValueError(f'Inconsistent switches: {z} {l} {r} {b}. No calibration saved.')
    return [l.index(1),r.index(1)]

def checked_order():
    d=json.loads(FILE.read_text())
    if d['identity']!=identity() or d['order'] not in ([0,1],[1,0]):
        raise ValueError('Repeat no-motor foot test on this board.')
    return d['order']

class OrderedFeet:
    def __init__(self,raw,order):self.raw,self.order=raw,order
    def get(self):
        x=self.raw.get()
        return [x[i] for i in self.order]
    def stop(self):self.raw.stop()

def calibrate():
    import sys
    sys.path.insert(0,str(SRC.parents[1]))
    from mini_bdx_runtime.feet_contacts import FeetContacts
    raw=FeetContacts(); states=[]
    try:
        for pose in ['neither','LEFT only','RIGHT only','BOTH']:
            input(f'Motors OFF, robot supported. Press {pose}, keep holding, then Enter: ')
            rows=[]
            for _ in range(16):
                rows.append(list(map(int,raw.get()))); time.sleep(.02)
            if any(x!=rows[0] for x in rows):raise RuntimeError('Unstable switch; repeat the test')
            states.append(rows[0])
        order=infer_order(*states)
        FILE.parent.mkdir(parents=True,exist_ok=True); tmp=FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(identity=identity(),order=order,measured=states)))
        tmp.replace(FILE)
        print('Verified logical LEFT/RIGHT raw indices:',order)
    finally:raw.stop()
if __name__=='__main__':calibrate()
