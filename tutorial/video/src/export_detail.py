"""从 WonderDuck-T7-PETG-v3-21700.blend 导出外观细节：电路板、电机、接头、线束、机器人。
Blender -b <blend> --python export_detail.py -- <build 目录>
"""
import bpy, json, sys, os, collections
import numpy as np, mathutils
out = sys.argv[sys.argv.index('--') + 1]
sc = bpy.context.scene
sc.frame_set(91); bpy.context.view_layer.update()
SKIP = {'Studio', '04 • Head / RK3566', '04b • Head / IO'}
groups = collections.OrderedDict()
def add(g, o): groups.setdefault(g, []).append(o)
ROOT = 'WonderDuck HOME'
bodies = {o.name for o in bpy.data.objects if o.parent and o.parent.name == ROOT}
leads = []
fonts = {}
for o in bpy.data.objects:
    if o.type not in ('MESH', 'FONT', 'CURVE') or o.hide_render: continue
    c = o.users_collection[0].name if o.users_collection else ''
    n, p = o.name, (o.parent.name if o.parent else '')
    if c in SKIP: continue
    if o.type == 'FONT': fonts[n] = (c, o.data.body)
    side = 'L' if sum((o.matrix_world @ mathutils.Vector(v)).y for v in o.bound_box) > 0 else 'R'
    if n.startswith('lead_'): leads.append(o); continue
    if c.startswith(('01 •', '01b')): add('D|FC', o)
    elif c.startswith(('02 •', '02b')): add('D|BUS', o)
    elif c.startswith('03 •'): add('D|FLOW', o)
    elif c.startswith('05 •'):
        if n not in ('GNB', 'cell rating'): add('D|BAT', o)
    elif 'legend' in n and 'WAGO' in n: continue
    elif c.startswith('Harness • WAGO'): add('D|WAGO ' + c.split()[-1], o)
    elif c.startswith('Harness • ESC'):
        if not n.startswith('mark'): add('D|ESC ' + c[-1], o)
    elif n.startswith('Hardware'): add('D|ESC ' + side, o)
    elif n.startswith('servo_'): add('W|' + n, o)
    elif c.startswith('HX •') or n.startswith('tilt_servo'): add('D|SERVO ' + side, o)
    elif 'motor shoe' in c:
        if n.startswith(('05_shoe', 'screw_', 'tie', 'nut_', 'lock', 'pin_')): continue
        s = 'L' if '/   L' in c else 'R'
        k = 'PROP' if n.startswith(('blade', 'T7 • solid hub')) else 'NUT' if n.startswith(('T7 • locknut', 'T7 • washer', 'T7 • collar')) else 'MOTOR'
        add(f'D|{k} {s}', o)
    elif n.startswith('anti spark'): continue
    elif c.startswith('Harness • '): add('H|' + c[10:], o)
    elif c.startswith('Wire • ') or '→' in n: add('W|' + n, o)
    elif n.startswith(('p_trunk_base', 'visual_trunk_base')): add('R|' + n, o)
    elif p in bodies: add('R|' + p, o)
    elif c == 'WonderDuck • glass': add('R|glass', o)
json.dump(fonts, open(out + '/fonts.json', 'w'), ensure_ascii=False, indent=1)

# 相线随倾转变形：逐 5° 采样
meta = {}
blob = []
for o in sorted(leads, key=lambda o: o.name):
    fr = []
    for f in range(1, 182, 5):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
        e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles()
        a = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', a)
        M = np.array(o.matrix_world); a = a.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        fr.append(a.astype(np.float32))
        if f == 1:
            t = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', t)
        e.to_mesh_clear()
    fr = np.stack(fr)
    meta[o.name] = dict(verts=int(fr.shape[1]), frames=int(fr.shape[0]), tri=t.tolist(), offset=sum(b.size for b in blob))
    blob.append(fr.ravel())
if blob:
    np.concatenate(blob).tofile(out + '/leads.bin'); json.dump(meta, open(out + '/leads.json', 'w'))
sc.frame_set(91); bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

mats = {}
for m in bpy.data.materials:
    if not m.node_tree: continue
    b = next((x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED'), None)
    if not b: mats[m.name] = 'none'; continue
    s = b.inputs['Base Color']
    if s.is_linked: mats[m.name] = [s.links[0].from_node.type, list(m.diffuse_color)]
json.dump(mats, open(out + '/linked_mats.json', 'w'), ensure_ascii=False, indent=1)

col = bpy.data.collections.new('OUT'); sc.collection.children.link(col)
made = []
for g, obs in groups.items():
    tmp = []
    for o in obs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if not len(me.polygons): continue
        me.transform(o.matrix_world)
        if o.matrix_world.determinant() < 0: me.flip_normals()
        t = bpy.data.objects.new('t', me); col.objects.link(t); tmp.append(t)
    if not tmp: print('EMPTY', g); continue
    if len(tmp) > 1:
        with bpy.context.temp_override(active_object=tmp[0], selected_editable_objects=tmp, selected_objects=tmp):
            bpy.ops.object.join()
    tmp[0].name = g; made.append(tmp[0])
    print('G', g, len(obs), len(tmp[0].data.vertices))
for o in bpy.context.view_layer.objects: o.select_set(False)
for o in made: o.select_set(True)
bpy.ops.export_scene.gltf(filepath=out + '/detail.glb', export_format='GLB', use_selection=True, export_yup=False,
    export_animations=False, export_morph=False, export_texcoords=False, export_materials='EXPORT')
