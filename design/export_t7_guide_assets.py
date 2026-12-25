#!/usr/bin/env python3
"""Export per-part GLB and exact fastener/part manifest from Twin-7 STEP for assembly guide rendering.

Read-only inputs:
  - twin7/petg_v3_21700/cad/T7-PETG-v3-21700.step  (282 named solids)
  - twin7/petg_v3_21700/checks/bom_delta.json
  - twin7/petg_v3_21700/checks/balance.json

Outputs:
  - design/t7_guide_pack.glb
  - design/t7_guide_manifest.json
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import trimesh
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

ROOT = Path(__file__).resolve().parent.parent
T7_DIR = ROOT / "twin7" / "petg_v3_21700"
STEP_PATH = T7_DIR / "cad" / "T7-PETG-v3-21700.step"
BOM_PATH = T7_DIR / "checks" / "bom_delta.json"
BAL_PATH = T7_DIR / "checks" / "balance.json"
OUT_GLB = ROOT / "design" / "t7_guide_pack.glb"
OUT_MANIFEST = ROOT / "design" / "t7_guide_manifest.json"

# 33 printed STL base names (note: STEP uses Arc_L / Arc_R for Guard-L / Guard-R)
PRINTED_STEP_NAMES = {
    "01_saddle",
    "02_short_beam",
    "03_battery_shelf",
    "04_arm_esc_L",
    "04_arm_esc_R",
    "04b_servo_mount_L",
    "04b_servo_mount_R",
    "04d_outer_ear_L",
    "04d_outer_ear_R",
    "05_shoe_L",
    "05_shoe_R",
    "06_horn_plate_L",
    "06_horn_plate_R",
    "07_controller_lower",
    "08_controller_lid",
    "09_servo_cover_L",
    "09_servo_cover_R",
    "10_battery_cowl",
    "11_frame_bridge",
    "13_rear_shell",
    "Arc_L",
    "Arc_R",
    "cap0_L",
    "cap0_R",
    "cap1_L",
    "cap1_R",
    "cap2_L",
    "cap2_R",
    "neck_ear_L",
    "neck_ear_R",
    "skid_rear_L",
    "skid_rear_R",
    "wago_retainer",
}


def read_step_solids(step_path: Path) -> dict[str, object]:
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    status = reader.ReadFile(str(step_path))
    if status != 1:
        raise RuntimeError(f"Failed to read STEP file: {step_path} (status={status})")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    st.GetFreeShapes(labels)

    solids: dict[str, object] = {}

    def walk(lbl: TDF_Label, loc: TopLoc_Location | None = None) -> None:
        if loc is None:
            loc = TopLoc_Location()
        cur = loc * st.GetLocation_s(lbl)
        if st.IsReference_s(lbl):
            ref = TDF_Label()
            st.GetReferredShape_s(lbl, ref)
            nm = TDataStd_Name()
            n1 = nm.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), nm) else ""
            n2 = nm.Get().ToExtString() if ref.FindAttribute(TDataStd_Name.GetID_s(), nm) else ""
            if st.IsSimpleShape_s(ref):
                name = n1 or n2
                if name in solids:
                    raise RuntimeError(f"Duplicate solid name in STEP: {name}")
                solids[name] = st.GetShape_s(ref).Moved(cur)
            else:
                walk(ref, cur)
            return
        if st.IsAssembly_s(lbl):
            comps = TDF_LabelSequence()
            st.GetComponents_s(lbl, comps)
            for i in range(1, comps.Length() + 1):
                walk(comps.Value(i), cur)
        elif st.IsSimpleShape_s(lbl):
            nm = TDataStd_Name()
            name = nm.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), nm) else ""
            if name in solids:
                raise RuntimeError(f"Duplicate solid name in STEP: {name}")
            solids[name] = st.GetShape_s(lbl).Moved(cur)

    for i in range(1, labels.Length() + 1):
        walk(labels.Value(i))
    return solids


def shape_bbox_mm(sh) -> list[float]:
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(sh, b, True, False)
    return [float(x) for x in b.Get()]


def shape_com_mm(sh) -> np.ndarray:
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(sh, p)
    c = p.CentreOfMass()
    return np.array([float(c.X()), float(c.Y()), float(c.Z())], dtype=np.float64)


def tessellate_to_trimesh(sh, lin_defl_mm: float, ang_defl_rad: float) -> trimesh.Trimesh:
    BRepMesh_IncrementalMesh(sh, lin_defl_mm, False, ang_defl_rad, True)
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    offset = 0
    exp = TopExp_Explorer(sh, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            for i in range(1, n_nodes + 1):
                pt = tri.Node(i).Transformed(trsf)
                # Convert mm -> m (CAD HOME Z-up)
                verts.append((pt.X() * 0.001, pt.Y() * 0.001, pt.Z() * 0.001))
            rev = face.Orientation() == TopAbs_REVERSED
            n_tris = tri.NbTriangles()
            for i in range(1, n_tris + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                i1, i2, i3 = offset + n1 - 1, offset + n2 - 1, offset + n3 - 1
                faces.append((i1, i3, i2) if rev else (i1, i2, i3))
            offset += n_nodes
        exp.Next()

    if not verts or not faces:
        raise RuntimeError("Tessellation produced empty mesh")
    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        process=False,
    )
    # Ensure consistent outward winding so Three.js PBR shading lights exterior faces properly.
    if mesh.volume < 0:
        mesh.faces = mesh.faces[:, ::-1]
    # Trigger per-B-Rep-face vertex normals (distinct B-Rep faces keep unshared vertices -> crisp edges + smooth cylinders)
    _ = mesh.vertex_normals
    return mesh


def make_material(name: str, rgba: tuple[int, int, int, int], roughness: float, metallic: float):
    # glTF 2.0 baseColorFactor is linear RGB
    lin = [pow(c / 255.0, 2.2) for c in rgba[:3]] + [rgba[3] / 255.0]
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=lin,
        roughnessFactor=roughness,
        metallicFactor=metallic,
    )


def build_materials() -> dict[str, trimesh.visual.material.PBRMaterial]:
    return {
        "petg_dark": make_material("petg_dark", (58, 66, 76, 255), 0.52, 0.06),
        "petg_warm": make_material("petg_warm", (235, 162, 52, 255), 0.44, 0.08),
        "petg_guard": make_material("petg_guard", (72, 82, 92, 255), 0.48, 0.08),
        "carbon": make_material("carbon", (34, 38, 44, 255), 0.36, 0.18),
        "steel": make_material("steel", (184, 191, 200, 255), 0.28, 0.82),
        "motor": make_material("motor", (44, 50, 58, 255), 0.32, 0.72),
        "prop": make_material("prop", (48, 56, 66, 255), 0.40, 0.18),
        "esc": make_material("esc", (38, 46, 56, 255), 0.48, 0.12),
        "battery": make_material("battery", (44, 108, 152, 255), 0.46, 0.08),
        "pcb_fc": make_material("pcb_fc", (30, 82, 128, 255), 0.44, 0.14),
        "pcb_bus": make_material("pcb_bus", (28, 110, 96, 255), 0.44, 0.14),
        "servo": make_material("servo", (46, 52, 60, 255), 0.42, 0.18),
        "wago": make_material("wago", (234, 114, 34, 255), 0.38, 0.05),
        "ubec": make_material("ubec", (52, 58, 68, 255), 0.46, 0.14),
        "mtf": make_material("mtf", (42, 48, 54, 255), 0.45, 0.15),
        "strap": make_material("strap", (32, 36, 40, 255), 0.68, 0.02),
    }


def classify_material(name: str, screw_set: set[str], nut_set: set[str]) -> str:
    if name in ("01_saddle", "neck_ear_L", "neck_ear_R"):
        return "petg_warm"
    if name in ("Arc_L", "Arc_R"):
        return "petg_guard"
    if name in PRINTED_STEP_NAMES:
        return "petg_dark"
    if name == "CF328":
        return "carbon"
    if name in screw_set or name in nut_set or name.startswith(("washer_", "bearing_", "pin_", "06_horn_adapter_", "nut_L", "nut_R")):
        return "steel"
    if name.startswith("motor_"):
        return "motor"
    if name.startswith("prop_"):
        return "prop"
    if name.startswith("ESC_"):
        return "esc"
    if name.startswith("battery_6S1P"):
        return "battery"
    if name == "FC_MicoAir405v2":
        return "pcb_fc"
    if name == "BusLinker_V3":
        return "pcb_bus"
    if name.startswith(("tilt_servo_", "donor_horn_")):
        return "servo"
    if name.startswith("WAGO_"):
        return "wago"
    if name.startswith("UBEC_Hobbywing"):
        return "ubec"
    if name == "MicoAir_MTF02P":
        return "mtf"
    if name.startswith(("band_", "tie", "UBEC_tie", "MTF_strap", "battery_rear_strap")):
        return "strap"
    return "petg_dark"


def parse_diam_len(spec_key: str) -> tuple[float, float]:
    m = re.search(r"(?:ST|M)(\d+(?:\.\d+)?)×(\d+(?:\.\d+)?)", spec_key)
    if not m:
        raise RuntimeError(f"Cannot parse diameter×length from spec key: {spec_key!r}")
    return float(m.group(1)), float(m.group(2))


def snap_unit_axis(v: np.ndarray) -> np.ndarray:
    v = v / np.linalg.norm(v)
    idx = int(np.argmax(np.abs(v)))
    if abs(v[idx]) > 0.999:
        out = np.zeros(3, dtype=np.float64)
        out[idx] = 1.0 if v[idx] > 0 else -1.0
        return out
    return v


def analyze_screw(
    name: str,
    sh,
    spec_key: str,
    pin_centers: dict[str, np.ndarray],
) -> dict:
    diam_mm, length_mm = parse_diam_len(spec_key)
    cyls = []
    cones = []
    exp = TopExp_Explorer(sh, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        ad = BRepAdaptor_Surface(f)
        t = ad.GetType()
        fp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, fp)
        fc = fp.CentreOfMass()
        c_pt = np.array([fc.X(), fc.Y(), fc.Z()], dtype=np.float64)
        if t == GeomAbs_Cylinder:
            cyl = ad.Cylinder()
            d = cyl.Axis().Direction()
            loc = cyl.Location()
            cyls.append({
                "r": float(cyl.Radius()),
                "dir": np.array([d.X(), d.Y(), d.Z()], dtype=np.float64),
                "loc": np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64),
                "com": c_pt,
                "area": float(fp.Mass()),
            })
        elif t == GeomAbs_Cone:
            cone = ad.Cone()
            d = cone.Axis().Direction()
            cones.append({
                "dir": np.array([d.X(), d.Y(), d.Z()], dtype=np.float64),
                "com": c_pt,
                "area": float(fp.Mass()),
            })
        exp.Next()

    if not cyls:
        raise RuntimeError(f"Screw {name} has no cylindrical faces")

    # Axis line direction from largest-area cylinder
    main_cyl = max(cyls, key=lambda c: c["area"])
    u = snap_unit_axis(main_cyl["dir"])
    axis_pt = main_cyl["loc"]

    # Project bounding box corners onto u to find tip & head extents
    xmin, ymin, zmin, xmax, ymax, zmax = shape_bbox_mm(sh)
    corners = np.array(
        [[x, y, z] for x in (xmin, xmax) for y in (ymin, ymax) for z in (zmin, zmax)],
        dtype=np.float64,
    )
    projs = corners @ u
    p_min, p_max = float(projs.min()), float(projs.max())
    com = shape_com_mm(sh)

    # Determine head-to-tip orientation (insertion axis: points from head/driver toward tip/thread)
    is_set_screw = name.startswith(("lock0_", "lock1_", "fixing_hub_lock_"))
    radii = sorted(set(round(c["r"], 2) for c in cyls))
    if is_set_screw:
        # Headless set screw (lock0/1_L/R, fixing_hub_lock_*): points from outer driver face toward D-shaft pin
        side = "L" if com[1] >= 0 else "R"
        pin_c = pin_centers[f"pin_{side}"]
        to_pin = pin_c - com
        axis = u if float(to_pin @ u) > 0 else -u
        projs_a = corners @ axis
        seat_p = float(projs_a.min())
    elif len(radii) >= 2 and (radii[-1] - radii[0]) > 0.35:
        # Headed screw with distinct head & shank cylinders
        max_r = max(c["r"] for c in cyls)
        min_r = min(c["r"] for c in cyls)
        head_p = float(np.mean([c["com"] @ u for c in cyls if c["r"] >= max_r - 0.15]))
        shank_p = float(np.mean([c["com"] @ u for c in cyls if c["r"] <= min_r + 0.15]))
        axis = u if shank_p > head_p else -u
        # Tip is at max projection along +axis; underhead seat is tip - length_mm * axis
        projs_a = corners @ axis
        tip_p = float(projs_a.max())
        seat_p = tip_p - length_mm
    elif cones:
        # Countersunk DIN 7991 screw: cone is the head, cylinder is the shank
        cone_p = float(np.mean([c["com"] @ u for c in cones]))
        shank_p = float(np.mean([c["com"] @ u for c in cyls]))
        axis = u if shank_p > cone_p else -u
        projs_a = corners @ axis
        tip_p = float(projs_a.max())
        seat_p = tip_p - length_mm
    else:
        raise RuntimeError(f"Could not classify screw geometry for {name}")

    # Construct seat point lying on cylinder centerline
    axis_offset = axis_pt - (float(axis_pt @ axis)) * axis
    seat_mm = axis_offset + seat_p * axis

    return {
        "id": name,
        "part_name": name,
        "seat_mm": [round(float(x), 4) for x in seat_mm],
        "axis": [round(float(x), 6) for x in axis],
        "nominal_diameter_mm": diam_mm,
        "underhead_length_mm": length_mm,
        "spec_group": spec_key,
    }


def main() -> None:
    bom = json.loads(BOM_PATH.read_text(encoding="utf-8"))
    bal = json.loads(BAL_PATH.read_text(encoding="utf-8"))

    # Collect authoritative screws (121) and DIN 934 nuts (78 = 66 M3 + 12 M2.5)
    screw_spec_map: dict[str, str] = {}
    for k, v in bom["fasteners_from_zero"].items():
        if any(tok in k for tok in ("DIN 934", "垫片", "桨螺母", "绑带", "扎带")):
            continue
        for p in v["parts"]:
            screw_spec_map[p] = k

    m3_nuts = set(bom["fasteners_from_zero"]["DIN 934 M3"]["parts"])
    m25_nuts = set(bom["fasteners_from_zero"]["DIN 934 M2.5"]["parts"])
    all_nuts = m3_nuts | m25_nuts

    assert len(screw_spec_map) == 121, f"Expected 121 screws, got {len(screw_spec_map)}"
    assert len(m3_nuts) == 66 and len(m25_nuts) == 12, f"Unexpected nut counts: M3={len(m3_nuts)}, M2.5={len(m25_nuts)}"

    print(f"Reading STEP solids from {STEP_PATH} ...")
    solids = read_step_solids(STEP_PATH)
    assert len(solids) == 282, f"Expected 282 STEP solids, got {len(solids)}"

    pin_centers = {
        "pin_L": shape_com_mm(solids["pin_L"]),
        "pin_R": shape_com_mm(solids["pin_R"]),
    }

    materials = build_materials()
    scene = trimesh.Scene()
    # Standard glTF Y-up node transform: Rx(-90 deg) converts CAD Z-up -> glTF Y-up.
    # render_assembly_guide.mjs undoes this via rotateOnWorldAxis(X, +PI/2).
    rx_minus_90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    parts_list = []
    fasteners_list = []
    nuts_list = []

    for name in sorted(solids):
        sh = solids[name]
        is_small = (
            name in screw_spec_map
            or name in all_nuts
            or name.startswith(("washer_", "tie", "UBEC_tie", "MTF_strap"))
        )
        lin_defl = 0.22 if is_small else 0.14
        ang_defl = 0.35 if is_small else 0.24
        mesh = tessellate_to_trimesh(sh, lin_defl, ang_defl)

        mat_key = classify_material(name, set(screw_spec_map), all_nuts)
        mesh.visual = trimesh.visual.TextureVisuals(material=materials[mat_key])
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=rx_minus_90)

        com_mm = shape_com_mm(sh)
        bbox_mm = shape_bbox_mm(sh)
        cat = (
            "printed"
            if name in PRINTED_STEP_NAMES
            else "screw"
            if name in screw_spec_map
            else "nut_m3"
            if name in m3_nuts
            else "nut_m25"
            if name in m25_nuts
            else "hardware"
        )
        parts_list.append(
            {
                "name": name,
                "category": cat,
                "com_m": [round(float(x) * 0.001, 6) for x in com_mm],
                "bbox_mm": [round(float(x), 3) for x in bbox_mm],
            }
        )

        if name in screw_spec_map:
            fasteners_list.append(analyze_screw(name, sh, screw_spec_map[name], pin_centers))
        elif name in all_nuts:
            nuts_list.append(
                {
                    "name": name,
                    "thread": "M3" if name in m3_nuts else "M2.5",
                    "com_mm": [round(float(x), 3) for x in com_mm],
                }
            )

    # Sanity-check fastener directions against known CAD design constraints
    fmap = {f["id"]: f for f in fasteners_list}
    expected_dirs = {
        "T7_mount_L0": [0, 0, 1],
        "T7_mount_R0": [0, 0, 1],
        "fixing_bay_-11_-18": [1, 0, 0],
        "fixing_saddle_-40.5": [0, 0, -1],
        "fixing_shelf_-1": [0, 0, 1],
        "fixing_beam_-1": [0, 0, 1],
        "back_bolt0_L": [0, 0, -1],
        "back_bolt1_L": [0, 0, -1],
        "clamp_bolt00_L": [0, 0, -1],
        "ear_bolt0_L": [0, 0, -1],
        "fixing_yoke_-1_-5": [0, 0, 1],
        "fixing_battery_cap_L_85": [0, 0, -1],
        "fixing_rear_shell_-1": [1, 0, 0],
        "fixing_wago_0": [0, 1, 0],
        "fixing_skid_L_84": [0, -1, 0],
        "fixing_skid_R_84": [0, 1, 0],
        "fixing_neck_L_top": [0, -1, 0],
        "fixing_neck_R_top": [0, 1, 0],
        "fixing_front_L": [0, -1, 0],
        "fixing_front_R": [0, 1, 0],
        "fixing_frame_rear_22.61": [1, 0, 0],
        "fixing_frame_bottom": [0, 0, 1],
        "fixing_pcb_-1_-5.7": [0, 0, -1],
        "fixing_fc_-1_-1": [0, 0, -1],
        "fixing_bus_-1_-1": [0, 0, -1],
        "fixing_lid_-1": [0, 0, -1],
        "lock0_L": [-1, 0, 0],
        "lock0_R": [-1, 0, 0],
        "fixing_hub_lock_L": [0, 0, -1],
        "fixing_hub_lock_L_front": [-1, 0, 0],
        "fixing_hub_lock_R": [0, 0, -1],
        "fixing_hub_lock_R_front": [-1, 0, 0],
    }
    for sid, want in expected_dirs.items():
        got = fmap[sid]["axis"]
        dot = sum(a * b for a, b in zip(got, want))
        if dot < 0.99:
            raise RuntimeError(f"Axis sanity check failed for {sid}: got {got}, expected {want}")

    print(f"Exporting GLB ({len(parts_list)} root nodes) to {OUT_GLB} ...")
    glb_bytes = scene.export(file_type="glb", include_normals=True)

    # Inject glTF node extras.name so Three.js GLTFLoader preserves special chars ('.', '+') in userData.name
    import struct
    chunk_len, chunk_type = struct.unpack("<II", glb_bytes[12:20])
    assert chunk_type == 0x4E4F534A, "Expected JSON chunk"
    gltf = json.loads(glb_bytes[20 : 20 + chunk_len])
    for node in gltf["nodes"]:
        if "name" in node:
            node.setdefault("extras", {})["name"] = node["name"]
    new_json = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json_padded = new_json + b" " * pad
    rest = glb_bytes[20 + chunk_len :]
    total_len = 12 + 8 + len(new_json_padded) + len(rest)
    patched_glb = (
        glb_bytes[:8]
        + struct.pack("<III", total_len, len(new_json_padded), chunk_type)
        + new_json_padded
        + rest
    )
    OUT_GLB.write_bytes(patched_glb)

    root_indices = gltf["scenes"][0]["nodes"]
    print("GLB top scene nodes:", [gltf["nodes"][i].get("name") for i in root_indices[:5]], "count:", len(root_indices))

    manifest = {
        "source_step": str(STEP_PATH.relative_to(ROOT)),
        "total_parts": len(parts_list),
        "printed_count": len(PRINTED_STEP_NAMES),
        "screw_count": len(fasteners_list),
        "nut_m3_count": len(m3_nuts),
        "nut_m25_count": len(m25_nuts),
        "X_axis_mm": bal["X_axis"],
        "sliced_465g_total_g": bal["scenarios"][1]["total_g"],
        "parts": parts_list,
        "fasteners": fasteners_list,
        "nuts": nuts_list,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Done! GLB={OUT_GLB.stat().st_size/1024/1024:.2f} MiB, "
        f"parts={len(parts_list)}, fasteners={len(fasteners_list)}, nuts={len(nuts_list)}"
    )


if __name__ == "__main__":
    main()
