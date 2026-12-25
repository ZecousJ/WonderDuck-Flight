from pathlib import Path
import json
import os
import subprocess
import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
ROOT=OUT.parent
WD=ROOT/'web/arena-dist/robot/wonderduck'
WORK=Path(os.environ.get("TMPD",OUT/"work"))
FRAMES={k:np.array(a).reshape(4,4).T.copy() for k,a in json.loads((ROOT/'design/home-frames.json').read_text()).items()}
for frame in FRAMES.values():frame[:3,3]*=1000
BODIES=json.loads((WD/'kinematics.json').read_text())['bodies']
def transform(p,q):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix()
    t[:3,3]=np.array(p)*1000
    return t
def stock():
    loc=WORK/'stock'
    if not (loc/'shapes.json').exists():subprocess.run(['node',str(HERE/'decode.cjs'),str(loc)],check=True)
    shape=json.loads((loc/'shapes.json').read_text())
    hidden={m['body'] for m in shape.values() if m.get('replacesBodyVisuals')}
    for body in BODIES:
        b=body['name']
        if b in hidden:continue
        for g in body['geoms']:
            shape[g['mesh']].update(body=b,mat=('yellow' if g['color'][0]>.8 else 'navy' if g['color'][2]>.3 else 'black'),T=transform(g['pos'],g['quat']))
    for n,m in shape.items():
        if not m.get('body'): continue
        data=(loc/(n+'.bin')).read_bytes()
        vs=np.frombuffer(data,dtype='<f4',count=3*m['n']).reshape(-1,3).astype(float)*1000
        fs=np.frombuffer(data,dtype='<u2',offset=m['n']*12).reshape(-1,3)
        mesh=tm.Trimesh(vs,fs,process=False)
        mesh.merge_vertices(digits_vertex=4)
        if 'T' in m:mesh.apply_transform(m['T'])
        yield n,m['body'],m['mat'],mesh
if __name__=='__main__':
    for n,b,col,m in stock():
        if 'right' not in b:
            print(f'{n:26s} {str(col):6} {len(m.faces):7} '+str(m.bounds.round(1).tolist())+f' {m.is_volume}')

