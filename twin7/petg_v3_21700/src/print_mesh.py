"""Verify the exported print set at binary STL precision."""
from layout import D,json
from dimensions import REUSED
import trimesh as tm
import numpy as np
out=D/'petg_v3_21700'
result={}
assembly=json.loads((out/'checks/assembly.json').read_text())
from source import cq
model=cq.Assembly.load(str(out/'cad/T7-PETG-v3-21700.step'))
for a,name,loc,_ in model:
    k=name.split('/')[-1]
    if k not in assembly['printed_mm3']:continue
    vertices,faces=a.located(loc).tessellate(.025,.10)
    raw=tm.Trimesh(np.array([v.toTuple() for v in vertices],dtype='f4'),faces)
    raw.update_faces(raw.nondegenerate_faces(height=1e-7))
    raw.remove_unreferenced_vertices()
    raw.export(out/'stl'/(k.replace('Arc_','Guard-')+'.stl'))
for path in sorted((out/'stl').glob('*.stl')):
    m=tm.load_mesh(path)
    edges=np.bincount(m.edges_unique_inverse)
    assert m.is_volume and m.body_count==1 and np.all(edges==2),path
    k=path.stem.replace('Guard-','Arc_')
    volume=assembly['printed_mm3'][k]
    assert abs(m.volume-volume)<.005*volume,(k,m.volume,volume)
    row=result[path.name]=dict(watertight=m.is_watertight,bodies=m.body_count,volume_mm3=float(m.volume),
        non_manifold_edges=int(np.count_nonzero(edges!=2)),reused=k.startswith(REUSED),step_part=k)
    if k.startswith('Arc_'):
        on_bed=np.all(abs(m.triangles[:,:,2]-150.5)<1e-5,axis=1)
        row.update(min_z_mm=float(m.bounds[0,2]),flat_area_mm2=float(m.area_faces[on_bed].sum()))
        assert row['min_z_mm']==150.5 and row['flat_area_mm2']>900,row
assert len(result)==len(assembly['printed_mm3'])==33 and sum(r['reused'] for r in result.values())==0
(out/'checks/stl.json').write_text(json.dumps(result,indent=2))
