"""Run with .venv-cad/bin/python. Read the Blender 5.2 assembly in trunk coordinates."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

KIT = Path(__file__).resolve().parents[1]
ROOT = KIT.parents[1]
APP = ROOT.parent / "microduck-simulator/app"
OUT = KIT / "sim_assets"
SOURCE = KIT / "WonderDuck-T7-PETG-v3-21700.blend"
HEAD = ROOT / "web/wide-assets/electronics.glb"
NODE = "/opt/homebrew/opt/node@24/bin/node"

sys.dont_write_bytecode = True
sys.path.append(str(KIT.parent / "src"))
os.environ.setdefault("TMPD", str(KIT / "work"))
from blenddata import Scene

FRAME = 91
PIVOT = "T7 | Tilt"
AXIS = [-0.050522955733, 0.19, 0.095]
ROLES = dict(T7_frame="core", T7_electronics="core", T7_pod_L="L", T7_pod_R="R",
             EDF_rotor_L="L", EDF_rotor_R="R")
MANIFEST = dict(axis=AXIS, propRadiusM=0.0889, propExitOffsetM=0.018,
                preserveVisualMaterials=True, roles=ROLES)
LEADS = [f"lead_{side}{i}" for side in "LR" for i in range(3)]
HEAD_LEAD = "USB-C to USB-C • round"
HOST = "USB-C • RK3566 Host 90°"
PHASES = [[.90, .50, .12], [.10, .70, .64], [.58, .36, .88]]
SPIN = ("bell • ", "index", "top • vent rim", "rotor • boss", "motor shaft",
        "prop seat", "blade_", "T7 • solid hub", "T7 • washer", "T7 • locknut", "T7 • collar")
BOARDS = ("01 • MicoAir", "01b • MicoAir", "02 • BusLinker", "02b • BusLinker", "03 • MTF")
EXCLUDED = ("04 • Head", "04b • Head", "WonderDuck • glass", "Studio")


def loom(scene):
    paths = []
    for name in LEADS + [HEAD_LEAD]:
        if name == HEAD_LEAD:
            path = scene.world(name).reshape(-1, 12, 3).mean(1) * .001
            if path[0, 2] > path[-1, 2]:
                path = path[::-1]
            end, radius, rgb = "head", .0015, [.02, .02, .022]
        else:
            # The 181 keys correspond one-to-one to frames 1..181, starting at -90°.
            key = list(scene.keys(name))[FRAME - 1]
            if scene.string(key, "KeyBlock", "name") != "Tilt +0":
                raise ValueError(f"{name} has no neutral shape at frame {FRAME}")
            data = scene.ptr(key, "KeyBlock", "data")
            rings = np.frombuffer(scene.raw(data), "<f4").reshape(-1, 16, 3)
            matrix = scene.matrix(name)
            path = rings.mean(1, dtype=float) @ matrix[:3, :3].T + matrix[:3, 3]
            if abs(path[0, 1]) > abs(path[-1, 1]):
                path = path[::-1]
            end, radius, rgb = name[-2], .00145, PHASES[int(name[-1])]
        paths.append(dict(name=name, end=end, radius=radius, rgb=rgb, path=path.round(9).tolist()))
    return paths


def board_part(name):
    base = re.sub(r"\.\d+$", "", name)
    if base.startswith(("FR4 • ", "header • ", "lens", "ToF", "optics • ", "DC input", "DC • ")):
        return True
    if base.endswith((" • shroud", " • ear", " • key", " • rim", " • housing", " • foot")):
        return not base.startswith(("AT7456E", "STM32"))
    return base in {
        "STM32F405RGT6", "AT7456E", "BMI088", "BOOT", "buck controller", "buck stage",
        "inductor", "power • regulator", "LDO", "level converter", "metal can", "metal can • shield",
        "USB-C • shell", "USB-C • opening", "USB-C • tongue", "TF • cover", "TF • slot", "TF • tray",
        "regulator", "bus logic", "signal gate", "USB interface", "TTL jumper", "cage screw",
        "screw well", "cage • mouth", "glass carrier", "optical processor", "optical glass",
    }


def group(scene, name, collection, vertices):
    parent = scene.ptr(scene.names["OB" + name], "Object", "parent")
    if parent == scene.names["OB" + PIVOT]:
        side = "L" if vertices[:, 1].mean() > 0 else "R"
        return ("EDF_rotor_" if name.startswith(SPIN) else "T7_pod_") + side
    if name == HOST:
        return "HeadPolymer"
    if (collection.startswith(BOARDS + ("05 • ", "Harness • ", "Wire • "))
            or " → " in name or name.startswith("servo_")
            or name in ("Hardware", "Hardware.001", "UBEC_Hobbywing_5A_body")):
        return "T7_electronics"
    return "T7_frame"


def finish(hex_color, rough=.45, metal=.0, alpha=1.):
    srgb = np.array(list(bytes.fromhex(hex_color))) / 255
    rgb = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return [*rgb.round(6).tolist(), alpha], rough, metal


STEEL = ([.76, .78, .81, 1], .24, .88)
PALETTE = {
    "Steel_304_Silver": STEEL, "XING2_shaft": STEEL,
    "ZipTie_Black_Nylon": ([.022, .024, .028, 1], .52, 0),
    "PETG_Cap_Grey": ([.28, .31, .35, 1], .45, .05),
    "PETG_ice": finish("6bd2db"), "PETG_yellow": finish("ffb716", .38),
    "PETG_grey": finish("556372"), "PETG_graphite": finish("37414b"),
    "CF328_carbon": finish("272e36", .62, .08), "Servo": finish("f3f0e7", .54),
    "XING2_titanium": finish("4b5260", .31, .72), "XING2_boot": finish("303439", .68),
    "Copper": finish("e18843", .32, .65), "Gold": finish("efb743", .29, .72),
    "Gemfan_7040": finish("8299ae", .31, .18), "Gemfan_hub": finish("46586b", .34, .22),
    "Gemfan_tip": finish("ffb514", .32), "Gemfan_stripe": finish("fff9e2", .3),
    "Gemfan_tip_trail": finish("ffce5b", .4, .0, .14),
    "21700_jacket": finish("177f90"), "21700_label": finish("33adbc"),
    "WAGO_body": finish("cfdae0", .34), "WAGO_lever": finish("ff730b", .34),
    "XT60": finish("f99b16", .39), "UBEC": finish("327190"),
    "FR4": finish("246054"), "Silicon": finish("1d2327", .58),
    "Optics": finish("154765", .16, .38), "Shell": finish("393f47", .42),
    "White": finish("f7f5e9"), "Black": finish("24292e", .54),
    "w0": finish("30373e"), "w1": finish("c13527"), "w2": finish("eeb21a"),
    "w3": finish("33876c"), "w4": finish("dddfe2"), "w5": finish("457cb1"),
    "w6": finish("a985da"),
}
SLOTS = {
    "alloy": "Steel_304_Silver", "rim": "Steel_304_Silver", "steel": "Steel_304_Silver",
    "tin": "Steel_304_Silver", "nickel": "Steel_304_Silver", "Stainless steel": "Steel_304_Silver",
    "coil": "Copper", "copper": "Copper", "gold": "Gold", "yellow": "PETG_yellow",
    "ice": "PETG_ice", "warm": "PETG_yellow", "bridge": "PETG_grey", "skirt": "PETG_graphite",
    "bearing": "XING2_titanium", "hub": "XING2_titanium", "boot": "XING2_boot",
    "wire": "w0", "black": "Black", "rubber": "Black", "heat": "Black", "ink": "Black",
    "case": "Shell", "graphite": "Shell", "ivory": "White", "plug": "White",
    "crimson": "w1", "amber": "w2", "blue": "w5", "pcb": "FR4", "chip": "Silicon",
    "pupil": "Optics", "lens": "Optics", "optic": "Optics", "iris": "Optics", "port": "Black",
    "clear": "WAGO_body", "hazel": "WAGO_lever", "cast": "PETG_grey", "slate": "Shell",
    "Charcoal nylon": "PETG_graphite", "Anodized aluminium": "PETG_grey",
    "Black silicone": "Black", "Skywalker rating label": "White",
}


def material(name, slot):
    if name.startswith(("fixing_", "nut_", "washer_", "bearing_", "pin_", "screw_",
                        "T7 • washer", "T7 • locknut")):
        return "Steel_304_Silver"
    if name.startswith(("band_", "UBEC_tie", "battery_rear_strap")):
        return "ZipTie_Black_Nylon"
    if name.startswith(("tilt_servo", "donor_horn")):
        return "Servo"
    if name.startswith(("10_battery", "13_rear")):
        return "PETG_yellow"
    if name.startswith(("07_controller", "09_servo", "skid_rear")):
        return "PETG_graphite"
    if name.startswith("blade_"):
        return {"prop": "Gemfan_7040", "ivory": "Gemfan_stripe", "yellow": "Gemfan_tip"}[slot]
    if name.startswith("T7 • solid hub"):
        return "Gemfan_hub"
    if name.startswith("motor shaft"):
        return "XING2_shaft"
    if name.startswith(("221 • lever", "lever • rib")):
        return "WAGO_lever"
    if name.startswith("XT60 • ") and slot in ("crimson", "amber"):
        return "XT60"
    special = {"CF328": "CF328_carbon", "battery_6S1P_21700": "21700_jacket",
               "silver jacket": "21700_label", "hazard stripe": "w2", "UBEC_Hobbywing_5A_body": "UBEC"}
    if name in special:
        return special[name]
    return slot if slot in PALETTE else SLOTS[slot]


def surfaces(scene, name, v, f):
    mat = scene.ptr(scene.mesh(name), "Mesh", "mat")
    slots = [scene.string(scene.lookup[p], "ID", "name")[2:].removeprefix("T7 • ")
             for p in np.frombuffer(scene.raw(mat), "<u8")]
    index = scene.attr(name).get("material_index")
    ids = np.frombuffer(scene.raw(index), "<i4") if index else np.zeros(len(f), int)
    labels = np.empty(len(f), dtype=object)
    for i in np.unique(ids):
        labels[ids == i] = material(name, slots[i])

    # The shoe's two ties and the arm's three clamp caps share their host's mesh.
    if name.startswith(("05_shoe_", "04_arm_esc_")):
        edges = coo_matrix((np.ones(f.size, np.uint8), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
                           shape=(len(v), len(v)))
        count, island = connected_components(edges, directed=False)
        for i in range(count):
            size = np.ptp(v[island == i], axis=0)
            if name.startswith("05") and size[2] < 8:
                labels[island[f[:, 0]] == i] = "ZipTie_Black_Nylon"
            elif np.allclose(sorted(size), [5, 15.4, 30], atol=.05):
                labels[island[f[:, 0]] == i] = "PETG_Cap_Grey"
    return labels


def split_edges(v, f, labels):
    """Weld imported CAD face boundaries, then split smooth fans at 35 degrees."""
    points, remap = np.unique((v * .001).astype("<f4"), axis=0, return_inverse=True)
    faces = remap.ravel()[f]
    a, b, c = points[faces.T].astype(float)
    valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-15
    xyz, polys = vtkPoints(), vtkCellArray()
    xyz.SetData(numpy_to_vtk(points))
    polys.SetData(3, numpy_to_vtkIdTypeArray(faces[valid].ravel(), deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(xyz)
    mesh.SetPolys(polys)
    split = vtkPolyDataNormals()
    split.SetInputData(mesh)
    split.SetFeatureAngle(35)
    split.SplittingOn()
    split.ConsistencyOff()
    split.Update()
    out = split.GetOutput()
    return (vtk_to_numpy(out.GetPoints().GetData()), vtk_to_numpy(out.GetPointData().GetNormals()),
            vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3), labels[valid])


def tip_trails(v):
    """Taper a translucent sweep behind each actual blade tip in the direction opposite spin."""
    side = np.sign(v[:, 1].mean())
    xy = v[:, :2] - np.array([AXIS[0], side * AXIS[1]]) * 1000
    radius = np.linalg.norm(xy, axis=1)
    tip = v[radius > radius.max() - .01]
    outer = tip[tip[:, 0] > 0].mean(0)
    start = np.arctan2(outer[1] - side * AXIS[1] * 1000, outer[0] - AXIS[0] * 1000)
    phase = start + side * np.deg2rad(np.arange(0, 109, 2))
    angle = (phase + np.arange(3)[:, None] * 2 * np.pi / 3).ravel()
    width = np.tile(np.linspace(.65, .05, len(phase)), 3)
    r = radius.max() - np.column_stack((np.zeros_like(width), width)).ravel()
    vertices = np.column_stack((r * np.cos(angle.repeat(2)) + AXIS[0] * 1000,
                                r * np.sin(angle.repeat(2)) + side * AXIS[1] * 1000,
                                np.full_like(r, outer[2])))
    i = 2 * np.arange(len(angle)).reshape(3, -1)[:, :-1].reshape(-1, 1)
    faces = (i + [0, 2, 1, 1, 2, 3]).reshape(-1, 3)
    return vertices, faces if side > 0 else faces[:, ::-1]


def collect(scene):
    neutral = np.eye(4)
    neutral[:3, 3] = [AXIS[0], 0, AXIS[2]]
    if not np.allclose(scene.matrix(PIVOT), neutral, atol=1e-8, rtol=0):
        raise ValueError(f"Unexpected neutral matrix for {PIVOT}")

    parts = defaultdict(list)
    sources = defaultdict(list)
    for name, collection in scene.objects():
        if (name.startswith(("p_", "visual_")) or collection.startswith(EXCLUDED)
                or name in LEADS or name == HEAD_LEAD):
            continue
        if collection.startswith(BOARDS) and not board_part(name):
            continue
        v, f = scene.geometry(name)
        root = group(scene, name, collection, v)
        sources[root].append(name)
        labels = surfaces(scene, name, v, f)
        if name.startswith("blade_"):
            tips, trail = tip_trails(v)
            f = np.vstack((f, trail + len(v)))
            v = np.vstack((v, tips))
            labels = np.append(labels, np.full(len(trail), "Gemfan_tip_trail", object))
        points, normals, faces, labels = split_edges(v, f, labels)
        for label in sorted(set(labels)):
            used, index = np.unique(faces[labels == label], return_inverse=True)
            parts[root, label].append((points[used], normals[used], index.ravel()))
    return parts, sources


def export_meshes(parts, sources):
    data = bytearray()
    records = []
    for (root, label), pieces in parts.items():
        vertices, normals, faces = zip(*pieces)
        offsets = np.cumsum([0] + [len(v) for v in vertices[:-1]])
        indices = np.concatenate([f + off for f, off in zip(faces, offsets)]).astype("<u4")
        color, rough, metal = PALETTE[label]
        pbr = dict(baseColorFactor=color, roughnessFactor=rough, metallicFactor=metal)
        material = dict(name=label, pbrMetallicRoughness=pbr)
        if color[3] < 1:
            material.update(alphaMode="BLEND", doubleSided=True)
        records.append(dict(root=root, material=material, offset=len(data),
                            count=sum(map(len, vertices)), indices=len(indices)))
        data.extend(np.concatenate(vertices).astype("<f4").tobytes())
        data.extend(np.concatenate(normals).astype("<f4").tobytes())
        data.extend(indices.tobytes())
    meta = json.dumps(dict(records=records, sources=sources, roots=list(ROLES))).encode()
    meta += b" " * (-len(meta) % 4)
    subprocess.run([NODE, "--input-type=module", "-e", PACK, str(OUT), str(HEAD)], cwd=APP,
                   input=struct.pack("<I", len(meta)) + meta + data, check=True)


# Use the simulator's meshoptimizer installation for both the CAD batches and the
# shared, quantized head buffers. Geometry stays in trunk Z-up metres throughout.
PACK = r"""
import { readFileSync, writeFileSync } from "node:fs";
import { MeshoptEncoder as encoder, MeshoptDecoder as decoder, MeshoptSimplifier as simplifier }
  from "meshoptimizer";
await Promise.all([encoder.ready, decoder.ready, simplifier.ready]);
const [out, reference] = process.argv.slice(1);
const data = readFileSync(0);
const start = 4 + data.readUInt32LE(0);
const {records, sources, roots} = JSON.parse(data.toString("utf8", 4, start));
const ext = "EXT_meshopt_compression";

class Asset {
  bin = [];
  size = 0;
  decoded = 0;
  doc = {asset:{version:"2.0"}, extensionsUsed:[ext], extensionsRequired:[ext], scene:0,
         scenes:[{nodes:[]}], nodes:[], meshes:[], accessors:[], bufferViews:[], materials:[]};

  node(node, parent) {
    const id = this.doc.nodes.push(node)-1;
    if (parent) parent.children.push(id);
    else this.doc.scenes[0].nodes.push(id);
    return node;
  }

  accessor(a, bytes, stride) {
    const index = a.type === "SCALAR";
    const mode = index ? "TRIANGLES" : "ATTRIBUTES";
    const coded = encoder.encodeGltfBuffer(bytes, a.count, stride, mode);
    const packed = {buffer:0, byteOffset:this.size, byteLength:coded.length, byteStride:stride,
                    mode, count:a.count};
    const view = {buffer:1, byteOffset:this.decoded, byteLength:bytes.length,
                  target:index ? 34963 : 34962, extensions:{[ext]:packed}};
    if (!index) view.byteStride = stride;
    this.bin.push(coded, Buffer.alloc(-coded.length & 3));
    this.size += (coded.length+3) & ~3;
    this.decoded += (bytes.length+3) & ~3;
    return this.doc.accessors.push({...a, bufferView:this.doc.bufferViews.push(view)-1, byteOffset:0})-1;
  }

  primitive(record) {
    const {count, material, root} = record;
    const base = data.byteOffset+start+record.offset;
    const xyz = new Float32Array(data.buffer, base, count*3);
    const normals = new Float32Array(data.buffer, base+count*12, count*3);
    let ix = new Uint32Array(data.buffer, base+count*24, record.indices);
    // Preserve the full blade profile, paint boundaries and hub concentricity.
    if (!root.startsWith("EDF_rotor_") && ix.length > 3000) {
      const tolerance = material.name === "Steel_304_Silver" ? .000035 : .000025;
      [ix] = simplifier.simplify(ix, xyz, 3, 0, tolerance, ["ErrorAbsolute", "LockBorder"]);
    }
    const [remap,n] = encoder.reorderMesh(ix,true,true);
    const p = new Float32Array(n*3), norm = new Float32Array(n*3);
    const min = [Infinity,Infinity,Infinity], max = [-Infinity,-Infinity,-Infinity];
    for (let i=0; i<remap.length; i++) {
      if (remap[i]===0xffffffff) continue;
      for (let k=0; k<3; k++) {
        const j = remap[i]*3+k, x = xyz[i*3+k];
        p[j]=x; norm[j]=normals[i*3+k];
        min[k]=Math.min(min[k],x); max[k]=Math.max(max[k],x);
      }
    }
    const vector = {componentType:5126, count:n, type:"VEC3"};
    const POSITION = this.accessor({...vector,min,max}, new Uint8Array(p.buffer), 12);
    const NORMAL = this.accessor(vector, new Uint8Array(norm.buffer), 12);
    const short = n<65536;
    const indices = short ? Uint16Array.from(ix) : ix;
    const bytes = new Uint8Array(indices.buffer, indices.byteOffset, indices.byteLength);
    const index = this.accessor({componentType:short?5123:5125, count:ix.length, type:"SCALAR"},
                                bytes, indices.BYTES_PER_ELEMENT);
    let id = this.doc.materials.findIndex(m=>m.name===material.name);
    if (id<0) id = this.doc.materials.push(material)-1;
    return {attributes:{POSITION,NORMAL},indices:index,material:id};
  }

  add(root, parent) {
    const primitives = records.filter(r=>r.root===root).map(r=>this.primitive(r));
    const mesh = this.doc.meshes.push({primitives})-1;
    this.node({name:parent ? "Head_USB_C" : root, mesh, extras:{sourceObjects:sources[root]}}, parent);
  }

  save(name) {
    this.doc.buffers = [{byteLength:this.size},
                        {byteLength:this.decoded, extensions:{[ext]:{fallback:true}}}];
    const json = Buffer.from(JSON.stringify(this.doc));
    const jsonSize = (json.length+3) & ~3;
    const header = (values)=>Buffer.from(new Uint32Array(values).buffer);
    const glb = Buffer.concat([header([0x46546c67,2,28+jsonSize+this.size,jsonSize,0x4e4f534a]),
      json,Buffer.alloc(jsonSize-json.length,32),header([this.size,0x004e4942]),...this.bin]);
    writeFileSync(out+"/"+name+".glb",glb);
    console.log(name,glb.length,"bytes");
  }
}

const pack = new Asset();
for (const root of roots) pack.add(root);
pack.save("backpack");

const head = new Asset();
head.doc.extensionsUsed.push("KHR_mesh_quantization");
head.doc.extensionsRequired.push("KHR_mesh_quantization");
const ref = readFileSync(reference);
const end = 20+ref.readUInt32LE(12);
const src = JSON.parse(ref.toString("utf8",20,end));
const views = new Map();
function copyAccessor(id) {
  const a = src.accessors[id], view = src.bufferViews[a.bufferView];
  const c = view.extensions[ext];
  if (!views.has(a.bufferView)) {
    const bytes = new Uint8Array(view.byteLength);
    const offset = end+8+c.byteOffset;
    decoder.decodeGltfBuffer(bytes,c.count,c.byteStride,ref.subarray(offset,offset+c.byteLength),c.mode,c.filter);
    views.set(a.bufferView,bytes);
  }
  const offset = a.byteOffset ?? 0;
  const bytes = views.get(a.bufferView).subarray(offset,offset+a.count*c.byteStride);
  return head.accessor(a,bytes,c.byteStride);
}
for (const id of src.scenes[src.scene].nodes) {
  const top = src.nodes[id];
  if (!top.name.startsWith("Head")) continue;
  const root = head.node({...top,children:[]});
  for (const childId of top.children) {
    const child = src.nodes[childId];
    const primitives = src.meshes[child.mesh].primitives.map(p=>({
      ...p, indices:copyAccessor(p.indices),
      attributes:Object.fromEntries(Object.entries(p.attributes).map(([k,v])=>[k,copyAccessor(v)])),
      material:head.doc.materials.push(src.materials[p.material])-1
    }));
    head.node({...child, mesh:head.doc.meshes.push({primitives})-1},root);
  }
  if (top.name==="HeadPolymer") head.add(top.name,root);
}
head.save("electronics");
"""


def main():
    scene = Scene(SOURCE)
    paths = loom(scene)
    parts, sources = collect(scene)
    OUT.mkdir(exist_ok=True)
    export_meshes(parts, sources)
    (OUT / "roles.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
    cables = [json.dumps(w, ensure_ascii=False, separators=(",", ":")) for w in paths]
    (OUT / "loom.json").write_text("[\n  " + ",\n  ".join(cables) + "\n]\n")


if __name__ == "__main__":
    main()
