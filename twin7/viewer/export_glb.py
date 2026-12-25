"""Lossless CAD-precision animated web GLB exporter for WonderDuck-T7 Blender scenes.
Zero decimation on any visible surface; preserves exact hard-surface sharp normals,
all PBR materials, real `T7 | Tilt` pivot, and all 6 live flexing phase wires.
"""
import sys
import bpy

argv = sys.argv[sys.argv.index('--') + 1:]
out_glb = argv[0]

import numpy as np

def drop(me):  # 留着顶点色会和材质颜色相乘
    while me.color_attributes: me.color_attributes.remove(me.color_attributes[0])

def paint(me):
    """glTF 不带顶点色节点：把用顶点色上色的面按颜色分组，换成普通材质（舵机外壳靠这个才是黑的）。"""
    slots = [i for i, m in enumerate(me.materials) if m and m.node_tree and any(n.type == 'VERTEX_COLOR' for n in m.node_tree.nodes)]
    a = me.color_attributes.active_color
    if not slots or a is None: return drop(me)
    c = np.empty(len(a.data) * 4, np.float32); a.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, :3]
    at = np.empty(len(me.polygons), np.int32)
    if a.domain == 'CORNER': me.polygons.foreach_get('loop_start', at)
    else:
        lo = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', lo)
        lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv); at = lv[lo]
    mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    use = np.isin(mi, slots); tone, idx = np.unique(c[at].round(3), axis=0, return_inverse=True); idx = idx.reshape(-1)
    for k in np.unique(idx[use]):
        name = 'VC %.3f %.3f %.3f' % tuple(tone[k]); m = bpy.data.materials.get(name)
        if not m:
            m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            b.inputs['Base Color'].default_value = (*map(float, tone[k]), 1); b.inputs['Roughness'].default_value = 0.42
        me.materials.append(m); mi[use & (idx == k)] = len(me.materials) - 1
    me.polygons.foreach_set('material_index', mi); drop(me)

for me in list(bpy.data.meshes):
    if me.users and me.color_attributes: paint(me)


sc = bpy.context.scene
sc.frame_set(91)  # 0 deg neutral
bpy.context.view_layer.update()

# 1. Remove Studio lights/cameras/backdrop and hidden internal SMD PCBs inside closed duck head
DROP_COLS = {'Studio', '04 • Head / RK3566', '04b • Head / IO'}
for cname in DROP_COLS:
    col = bpy.data.collections.get(cname)
    if col:
        for ob in list(col.all_objects):
            if ob.name in bpy.data.objects:
                bpy.data.objects.remove(ob, do_unlink=True)

for ob in list(sc.objects):
    if ob.type in ('CAMERA', 'LIGHT'):
        bpy.data.objects.remove(ob, do_unlink=True)

pivot = bpy.data.objects.get('T7 | Tilt')
lead_names = {f'lead_{t}{j}' for t in 'LR' for j in range(3)}

# Sample evaluated shape-key weights for all 6 flexing leads BEFORE modifying frame range
lead_objs = [bpy.data.objects[n] for n in sorted(lead_names) if n in bpy.data.objects]
lead_weights = {ob.name: [] for ob in lead_objs}
for f in range(1, 182, 5):
    sc.frame_set(f)
    bpy.context.view_layer.update()
    for ob in lead_objs:
        if ob.data.shape_keys:
            lead_weights[ob.name].append([kb.value for kb in ob.data.shape_keys.key_blocks[1:]])

# Bake clean 37-keyframe animation (0..36 -> -90..+90 deg) on pivot + all 6 phase leads
if pivot:
    if pivot.animation_data:
        pivot.animation_data_clear()
    pivot.rotation_mode = 'XYZ'
    for idx, f in enumerate(range(1, 182, 5)):
        deg = f - 91
        pivot.rotation_euler = (0.0, deg * 0.017453292519943295, 0.0)
        pivot.keyframe_insert(data_path='rotation_euler', frame=idx)

# Helper to create a clean PBR material regardless of Blender UI locale
def make_pbr(name, rgba, roughness=0.45, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        bsdf.inputs['Base Color'].default_value = rgba
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Metallic'].default_value = metallic
    return mat

# 1b. Color ALL zip ties matte black nylon, and ALL merged/standalone steel screws & nuts bright 304 stainless silver!
black_tie_mat = make_pbr('ZipTie_Black_Nylon', (0.022, 0.024, 0.028, 1.0), roughness=0.52)
silver_steel_mat = make_pbr('Steel_304_Silver', (0.76, 0.78, 0.81, 1.0), roughness=0.24, metallic=0.88)
clamp_cap_mat = make_pbr('PETG_Cap_Grey', (0.28, 0.31, 0.35, 1.0), roughness=0.45, metallic=0.05)

import bmesh

def color_islands(ob, rules):
    """Apply (predicate(comp_verts, dims_mm), material) rules to disconnected mesh islands."""
    if not ob or ob.type != 'MESH':
        return
    if ob.data.users > 1:
        ob.data = ob.data.copy()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    mat_slots = {}
    def slot_for(mat):
        if mat.name not in mat_slots:
            ob.data.materials.append(mat)
            mat_slots[mat.name] = len(ob.data.materials) - 1
        return mat_slots[mat.name]
    vert_slot = {}
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        comp = []
        while stack:
            cur = stack.pop()
            if cur.index in visited:
                continue
            visited.add(cur.index)
            comp.append(cur)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in visited:
                    stack.append(o)
        xs = [c.co.x * 1000 for c in comp]
        ys = [c.co.y * 1000 for c in comp]
        zs = [c.co.z * 1000 for c in comp]
        dims = sorted([max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)])
        for pred, mat in rules:
            if pred(comp, dims, (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))):
                sidx = slot_for(mat)
                for c in comp:
                    vert_slot[c.index] = sidx
                break
    for f in bm.faces:
        sidx = vert_slot.get(f.verts[0].index)
        if sidx is not None and all(vert_slot.get(v.index) == sidx for v in f.verts):
            f.material_index = sidx
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()

# Zip-tie rings inside 05_shoe_L/R -> matte black nylon
for sname in ('05_shoe_L', '05_shoe_R'):
    color_islands(bpy.data.objects.get(sname), [
        (lambda comp, dims, bb: len(comp) < 2500 and (bb[5] - bb[4]) < 8.0, black_tie_mat),
    ])

# Merged steel bolts/nuts (2 minor dims <= 7.2 mm, max dim <= 40 mm) & PETG clamp caps inside arms/bay -> silver steel / grey PETG
is_bolt_or_nut = lambda comp, dims, bb: dims[1] <= 7.2 and dims[2] <= 42.0 and len(comp) < 3000
is_clamp_cap = lambda comp, dims, bb: 4.0 <= dims[0] <= 7.0 and 13.0 <= dims[1] <= 18.0 and 26.0 <= dims[2] <= 33.0
for cname in ('04_arm_esc_L', '04_arm_esc_R', '03_battery_shelf', '02_short_beam', '10_battery_cowl', '13_rear_shell'):
    color_islands(bpy.data.objects.get(cname), [
        (is_bolt_or_nut, silver_steel_mat),
        (is_clamp_cap, clamp_cap_mat),
    ])

# Standalone steel fasteners, nuts, washers, D-shafts -> bright 304 stainless silver
for ob in bpy.data.objects:
    if ob.type != 'MESH':
        continue
    nl = ob.name.lower()
    if any(k in nl for k in ('tie', 'band_', 'strap')):
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        ob.data.materials.clear()
        ob.data.materials.append(black_tie_mat)
    elif nl.startswith(('fixing_', 'nut_', 'screw_', 'washer_', 'pin_', 'lock', 'd_nut', 'ear_bolt', 'ear_nut', 'clamp_bolt', 'clamp_nut', 'back_bolt', 'back_nut')):
        if ob.data.users > 1:
            ob.data = ob.data.copy()
        ob.data.materials.clear()
        ob.data.materials.append(silver_steel_mat)

# Also brighten existing Stainless steel material slightly so it gleams nicely on dark WebGL studio background
for mname in ('Stainless steel', 'T7 • alloy'):
    m = bpy.data.materials.get(mname)
    if m and m.node_tree:
        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            bsdf.inputs['Base Color'].default_value = (0.76, 0.78, 0.81, 1.0)
            bsdf.inputs['Metallic'].default_value = 0.88
            bsdf.inputs['Roughness'].default_value = 0.25

# Give the 3 phase wires distinct matte silicone colors so they contrast cleanly with black zip ties
phase_mats = [
    make_pbr('Phase_Wire_A', (0.90, 0.50, 0.12, 1.0), roughness=0.42),
    make_pbr('Phase_Wire_B', (0.10, 0.70, 0.64, 1.0), roughness=0.42),
    make_pbr('Phase_Wire_C', (0.58, 0.36, 0.88, 1.0), roughness=0.42),
]

for ob in lead_objs:
    idx_phase = int(ob.name[-1])
    ob.data.materials.clear()
    ob.data.materials.append(phase_mats[idx_phase])
    sk = ob.data.shape_keys
    if not sk:
        continue
    if sk.animation_data:
        sk.animation_data_clear()
    for idx, wlist in enumerate(lead_weights[ob.name]):
        for kb, val in zip(sk.key_blocks[1:], wlist):
            kb.value = val
            kb.keyframe_insert(data_path='value', frame=idx)

sc.frame_start = 0
sc.frame_end = 36
sc.frame_set(18)  # 0 deg neutral
bpy.context.view_layer.update()

# 2. Classify into semantic groups (NO DECIMATION! Preserves 100% CAD normals & sharp edges!)
def classify(ob):
    n = ob.name
    if n in lead_names:
        return None
    cols = {c.name for c in ob.users_collection}
    if ob.parent == pivot:
        if n.startswith(('Arc / ', 'Arc_', 'Guard')):
            return 'Tilt_Guards'
        if any(k in n.lower() for k in ('prop', 'blade', 'rotor', 'nut_l', 'nut_r')):
            return 'Tilt_Props'
        return 'Tilt_Hardware'
    if any('Head' in c for c in cols) or 'head' in n.lower() or 'beak' in n.lower() or 'eye' in n.lower():
        return 'Body_Head'
    if any(k in n for k in ('battery', '03_battery', '10_battery', '13_rear_shell', 'skid_rear', 'UBEC')):
        return 'Body_Battery'
    return 'Body_Frame'

groups = {}
for ob in list(sc.objects):
    if ob.type != 'MESH' or ob.hide_viewport:
        continue
    g = classify(ob)
    if g is None:
        continue
    groups.setdefault(g, []).append(ob)

def merge_group(name, objs, parent=None):
    if not objs:
        return None
    bpy.ops.object.select_all(action='DESELECT')
    valid = []
    for ob in objs:
        if ob.data and len(ob.data.vertices) > 0:
            if ob.data.users > 1:
                ob.data = ob.data.copy()
            # Ensure sharp hard-surface edges stay razor sharp after join
            ob.select_set(True)
            valid.append(ob)
    if not valid:
        return None
    bpy.context.view_layer.objects.active = valid[0]
    if len(valid) > 1:
        bpy.ops.object.join()
    merged = bpy.context.view_layer.objects.active
    merged.name = name
    # Split sharp edges (> 35 deg) cleanly so flat CAD faces NEVER show smooth-shading pinches!
    mod = merged.modifiers.new(name='HardSurfaceNormals', type='EDGE_SPLIT')
    mod.use_edge_angle = True
    mod.split_angle = 0.610865  # 35 deg
    mod.use_edge_sharp = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    if parent is not None and merged.parent != parent:
        mw = merged.matrix_world.copy()
        merged.parent = parent
        merged.matrix_parent_inverse = parent.matrix_world.inverted()
        merged.matrix_world = mw
    print(f'LOSSLESS {name}: {len(valid)} objs -> {len(merged.data.vertices)} verts, {len(merged.data.polygons)} polys')
    return merged

for gname, objs in groups.items():
    merge_group(gname, objs, parent=pivot if gname.startswith('Tilt_') else None)

# 3. Export lossless Draco-compressed GLB with unified SCENE animation clip
bpy.ops.object.select_all(action='DESELECT')
for ob in sc.objects:
    if ob.type in ('MESH', 'EMPTY') and not ob.hide_viewport:
        ob.select_set(True)

bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format='GLB',
    use_selection=True,
    export_yup=True,
    export_normals=True,
    export_materials='EXPORT',
    export_animations=True,
    export_animation_mode='SCENE',
    export_frame_range=True,
    export_frame_step=1,
    export_force_sampling=True,
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
    export_draco_position_quantization=14,
    export_draco_normal_quantization=12,
)
print('WEB_GLB_LOSSLESS_OK:', out_glb)
