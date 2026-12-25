"""Run by Blender 5.2: put the detailed modules into the finished scene and save it."""
import sys
import bpy
import numpy as np
from mathutils import Matrix

path=sys.argv[sys.argv.index('--')+1]
data=np.load(path)
D=bpy.data
for name in sorted({k.split('|')[0] for k in data.files}):
    ob=D.objects[name]
    v,f,m,s=(data[name+'|'+k] for k in 'vfms')
    inv=np.array(ob.matrix_world.inverted())
    v=(v*.001)@inv[:3,:3].T+inv[:3,3]
    me=D.meshes.new(name)
    me.from_pydata(v.tolist(),[],f.tolist())
    for key in s:me.materials.append(D.materials[str(key)])
    me.polygons.foreach_set('material_index',m)
    me.uv_layers.new(name='UVMap')
    me.shade_smooth()
    me.set_sharp_from_angle(angle=.6)
    me.update()
    assert not me.validate()
    old=ob.data
    ob.data=me
    if not old.users:D.meshes.remove(old)
# XRotor 40A OPTO has no BEC lead, no programming lead and no exposed heat sink.
gone=[o for o in D.objects if o.name.startswith(('LescNC ','LescY ','RescNC ','RescY ','isolated tail','ESC • ','heatsink • '))]
assert len(gone)==36,len(gone)
for o in gone:
    me=o.data
    D.objects.remove(o,do_unlink=True)
    if not me.users:D.meshes.remove(me)
# Lettering left behind by the 80 A ESC, the anti-spark plugs, the LiPo and the old terminal row.
stale=[o for o in D.objects if o.type=='FONT' and (o.data.body in ('80A','QS8-S') or o.name.startswith(('GNB','cell rating','WAGO • legend')))]
assert len(stale)==10,len(stale)
for o in stale:D.objects.remove(o,do_unlink=True)
bpy.ops.wm.save_mainfile(compress=True)
print('modules installed',len(gone))
