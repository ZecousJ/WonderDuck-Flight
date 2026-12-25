"""Verify the release with the simulator's installed Three.js and flight-harness.js."""
import gzip
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

KIT = Path(__file__).resolve().parents[1]
ROOT = KIT.parents[1]
APP = ROOT.parent / "microduck-simulator/app"
OUT = KIT / "sim_assets"
BLEND = KIT / "WonderDuck-T7-PETG-v3-21700.blend"
REFERENCE = ROOT / "web/wide-assets/electronics.glb"
NODE = "/opt/homebrew/opt/node@24/bin/node"
REPORT = OUT / "report.json"

sys.dont_write_bytecode = True
sys.path.append(str(KIT.parent / "src"))
os.environ.setdefault("TMPD", str(KIT / "work"))
from blenddata import Scene


CHECK = r"""
import { readFileSync } from "node:fs";
import { isDeepStrictEqual as equal } from "node:util";
import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { DEFAULT_POSE, JOINT_NAMES } from "./src/game/constants.js";
import { setJoint } from "./src/game/duck.js";
import { attachFlightVisual } from "./src/game/flight-pack.js";
import { attachHarness } from "./src/game/flight-harness.js";

const [out,reference]=process.argv.slice(1);
const result={node:process.version,three:T.REVISION,gates:[],assets:{},rotors:{},leads:{},poses:[]};
const check=(gate,ok,details={})=>result.gates.push({gate,status:ok?"PASS":"FAIL",...details});
const vec=(xyz)=>new T.Vector3().fromArray(xyz);
const axis=[-.050522955733,.19,.095];
const roles={T7_frame:"core",T7_electronics:"core",T7_pod_L:"L",T7_pod_R:"R",
             EDF_rotor_L:"L",EDF_rotor_R:"R"};
const datum=side=>new T.Vector3(axis[0],side==="L"?axis[1]:-axis[1],axis[2]);
const json=path=>JSON.parse(readFileSync(path,"utf8"));
const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const bounds=obj=>new T.Box3().setFromObject(obj,true);
const center=b=>b.getCenter(new T.Vector3()).toArray();
const span=b=>b.getSize(new T.Vector3()).toArray();
const box=b=>({min:b.min.toArray(),max:b.max.toArray(),center:center(b),span:span(b)});

async function load(path) {
  const b=readFileSync(path);
  const buffer=b.buffer.slice(b.byteOffset,b.byteOffset+b.length);
  if (path===out+"/backpack.glb") {
    T.Cache.enabled=true;
    T.Cache.add("/robot/flight/backpack.glb",buffer);
  }
  return loader.parseAsync(buffer,"");
}

function inspect(asset, file) {
  const stats=result.assets[file]={vertices:0,triangles:0,nodes:{}};
  let invalidPositions=0, invalidNormals=0, invalidMeshes=0;
  const point=new T.Vector3();
  asset.scene.updateMatrixWorld(true);
  for (const root of asset.scene.children) {
    const node=stats.nodes[root.name]={vertices:0,triangles:0,boundsM:box(bounds(root)),meshes:[]};
    root.traverse(obj=>{
      if (!obj.isMesh) return;
      const g=obj.geometry, {position:p,normal:n}=g.attributes;
      const indices=g.index?.count ?? p.count;
      if (!p.count || indices%3 || !n || n.count!==p.count || n.itemSize!==3) invalidMeshes++;
      if (g.index && g.index.array.some(i=>i>=p.count)) invalidMeshes++;
      for (let i=0;i<p.count;i++) {
        if (!Number.isFinite(point.fromBufferAttribute(p,i).lengthSq())) invalidPositions++;
        // The reference head stores signed, normalized 8-bit normals.
        if (!n || !(Math.abs(point.fromBufferAttribute(n,i).length()-1)<.01)) invalidNormals++;
      }
      node.vertices+=p.count;
      node.triangles+=indices/3;
      node.meshes.push({name:obj.name,material:obj.material.name,vertices:p.count,
                        triangles:indices/3,boundsM:box(bounds(obj))});
    });
    stats.vertices+=node.vertices;
    stats.triangles+=node.triangles;
  }
  check(file+" finite positions",invalidPositions===0,{invalidPositions});
  check(file+" valid normals and triangle indices",stats.triangles>0 && !invalidMeshes && !invalidNormals,
        {invalidMeshes,invalidNormals,vertices:stats.vertices,triangles:stats.triangles});
}

function geometry(pack,cfg) {
  const roots=pack.scene.children;
  const objects=Object.fromEntries(roots.map(r=>[r.name,r]));
  check("Exact role map and six backpack roots",equal(cfg.roles,roles) &&
        equal(roots.map(r=>r.name).sort(),Object.keys(roles).sort()));
  check("Z-up identity root transforms",roots.every(r=>r.matrix.equals(new T.Matrix4())));
  check("Tilt axis, prop radius, exit offset and PBR flag",
        equal(cfg.axis,axis) && cfg.propRadiusM===.0889 && cfg.propExitOffsetM===.018 &&
        cfg.preserveVisualMaterials===true);
  const core=bounds(objects.T7_frame).union(bounds(objects.T7_electronics));
  check("Combined frame and electronics envelope",
        new T.Box3(vec([-.2,-.25,-.08]),vec([.06,.25,.19])).containsBox(core),{boundsM:box(core)});
  const boots={};
  for (const side of ["L","R"]) {
    const pod=objects["T7_pod_"+side], rotor=objects["EDF_rotor_"+side];
    const podBox=bounds(pod);
    const edge=side==="L"?podBox.min.y:-podBox.max.y;
    check(pod.name+" strictly on its side",edge>.05,{distanceToCenterPlaneM:edge});
    const b=bounds(rotor), [x,y]=center(b), [dx,dy]=span(b);
    const origin=datum(side);
    check(rotor.name+" center",Math.abs(x+.0505)<=.002 && Math.abs(y-origin.y)<=.002,{x,y});
    check(rotor.name+" X and Y spans",dx>=.175 && dx<=.182 && dy>=.175 && dy<=.182,{dx,dy});
    check(rotor.name+" maximum Z",b.max.z>=.182 && b.max.z<=.192,{zMax:b.max.z});
    const blades=new T.Box3(), physical=new T.Box3();
    let radius=0,shaft,hub;
    pod.traverse(o=>{if (o.material?.name==="XING2_boot") boots[side]=o;});
    rotor.traverse(o=>{
      if (!o.isMesh || o.material.name==="Gemfan_tip_trail") return;
      const aabb=bounds(o);
      physical.union(aabb);
      if (o.material.name==="XING2_shaft") shaft=aabb;
      if (o.material.name==="Gemfan_hub") hub=aabb;
      if (!["Gemfan_7040","Gemfan_stripe","Gemfan_tip"].includes(o.material.name)) return;
      blades.union(aabb);
      const p=o.geometry.attributes.position, v=new T.Vector3();
      for (let i=0;i<p.count;i++) {
        v.fromBufferAttribute(p,i).applyMatrix4(o.matrixWorld).sub(origin);
        radius=Math.max(radius,Math.hypot(v.x,v.y));
      }
    });
    const atHub=vec([origin.x,origin.y,.17845]);
    const shaftCenter=vec(center(shaft));
    shaftCenter.z=atHub.z;
    check(rotor.name+" shaft and propeller hub",shaft.containsPoint(atHub) &&
          shaftCenter.distanceTo(atHub)<1e-6 && vec(center(hub)).distanceTo(atHub)<1e-6,
          {hubM:center(hub),shaftBoundsM:box(shaft)});
    check(rotor.name+" physical blade radius",Math.abs(radius-.0889)<1e-6,{radiusM:radius});
    result.rotors[side]={bladesAtRestM:box(blades),hardwareAndBladesAtRestM:box(physical),
                          withTipTrailsM:box(b),radiusM:radius};
  }
  return boots;
}

async function compareHead(head) {
  const ref=await load(reference);
  const names=["HeadGlass","HeadMetal","HeadPolymer"];
  check("Three head roots only",equal(head.scene.children.map(o=>o.name).sort(),names));
  const originals=ref.scene.children.filter(o=>names.includes(o.name));
  const same=originals.every(root=>{
    const a=root.children[0], b=head.scene.getObjectByName(root.name).children[0];
    a.updateWorldMatrix(true,false); b.updateWorldMatrix(true,false);
    if (!a.matrixWorld.equals(b.matrixWorld) || a.geometry.index.count!==b.geometry.index.count)
      return false;
    return ["position","normal","color"].every(k=>{
      const p=a.geometry.attributes[k], q=b.geometry.attributes[k];
      if (p.count!==q.count || p.itemSize!==q.itemSize) return false;
      for(let i=0;i<p.count;i++) for(let c=0;c<p.itemSize;c++)
        if (p.getComponent(i,c)!==q.getComponent(i,c)) return false;
      return true;
    });
  });
  check("Studio head matches reference transforms, positions, normals and colors",same && originals.length===3);
}

function loom(wires,boots) {
  const expected={lead_L0:"L",lead_L1:"L",lead_L2:"L",lead_R0:"R",lead_R1:"R",lead_R2:"R",
                  "USB-C to USB-C • round":"head"};
  const triple=v=>Array.isArray(v) && v.length===3 && v.every(Number.isFinite);
  const valid=Array.isArray(wires) && wires.length===7 &&
    equal(Object.fromEntries(wires.map(w=>[w.name,w.end])),expected) &&
    wires.every(w=>Number.isFinite(w.radius) && w.radius>0 && triple(w.rgb) &&
      w.rgb.every(v=>v>=0 && v<=1) && w.path.length>=2 && w.path.every(triple));
  check("Seven named, finite cable paths (3 L, 3 R, 1 head)",valid);
  if (!valid) return false;
  for (const w of wires) {
    const start=w.path[0], end=w.path.at(-1);
    const log=result.leads[w.name]={samples:w.path.length,fixedM:start,movingM:end};
    if (w.end==="head") {
      check("USB-C lead from MicoAir to RK3566",vec(start).distanceTo(vec([-.082538,-.0134,.07587]))<1e-6 &&
            vec(end).distanceTo(vec([-.021502407,.022825,.137692921]))<1e-6);
      continue;
    }
    check(w.name+" inboard end first",Math.abs(start[1])<Math.abs(end[1]) &&
          Math.sign(end[1])===Math.sign(datum(w.end).y));
    const boot=boots[w.end], {index,attributes}=boot.geometry;
    const triangle=new T.Triangle(), closest=new T.Vector3();
    const local=boot.worldToLocal(vec(end));
    let distance=Infinity;
    for (let i=0;i<index.count;i+=3) {
      triangle.setFromAttributeAndIndices(attributes.position,index.getX(i),index.getX(i+1),index.getX(i+2));
      distance=Math.min(distance,triangle.closestPointToPoint(local,closest).distanceTo(local));
    }
    log.bootDistanceM=distance;
    check(w.name+" moving end within 15 mm of boot",distance<.015,{distanceM:distance});
  }
  return true;
}


function kinematicRig() {
  const {bodies:definitions}=json("public/robot/wonderduck/kinematics.json");
  const rig={bodies:new Map(),joints:new Map()};
  for (const {name,pos,quat,parent,joint} of definitions) {
    const body=new T.Group();
    body.position.fromArray(pos);
    body.quaternion.set(quat[1],quat[2],quat[3],quat[0]);
    rig.bodies.set(name,body);
    if (parent) rig.bodies.get(parent).add(body);
    if (joint?.type==="hinge")
      rig.joints.set(joint.name,{body,axis:vec(joint.axis),baseQuat:body.quaternion.clone()});
  }
  JOINT_NAMES.forEach((name,i)=>setJoint(rig,name,DEFAULT_POSE[i]));
  return rig;
}

function ring(mesh,last) {
  const {attributes,parameters}=mesh.geometry;
  const sides=parameters.radialSegments;
  const first=last ? attributes.position.count-sides-1 : 0;
  const sum=new T.Vector3(), sample=new T.Vector3();
  // TubeGeometry repeats the seam vertex at the end of every ring.
  for (let i=0;i<sides;i++) sum.add(sample.fromBufferAttribute(attributes.position,first+i));
  return sum.divideScalar(sides);
}

async function harness(asset,wires,cfg) {
  const rig=kinematicRig();
  const trunk=rig.bodies.get("trunk_base"), head=rig.bodies.get("head_roll");
  // Reproduce the packaged policy in memory. Three's FileLoader uses the local GLB cache.
  globalThis.fetch=async url=>{
    const data=json("public"+url);
    return Response.json(url.endsWith("/policy.json") ? {...data,...cfg} : data);
  };
  const {pivots,rotors}=await attachFlightVisual(rig,"yellow");
  const sides=["L","R"];
  const mounted=sides.every((s,i)=>pivots[i].position.equals(datum(s)) &&
    pivots[i].getObjectByName("T7_pod_"+s)?.parent===pivots[i] &&
    rotors[i]?.parent===pivots[i] && rotors[i].getObjectByName("EDF_rotor_"+s)?.parent===rotors[i]);
  check("attachFlightVisual mounts both pivots and spin groups",mounted &&
        ["T7_frame","T7_electronics"].every(name=>trunk.getObjectByName(name)?.parent===trunk));
  const hubs=rotors.map(rotor=>{
    let hub;
    rotor.traverse(o=>{if (o.material?.name==="Gemfan_hub") hub=o;});
    return hub;
  });
  check("attachFlightVisual preserves rotor PBR materials",hubs.every(Boolean));
  if (!hubs.every(Boolean)) return;
  trunk.updateMatrixWorld(true);
  const toTrunk=trunk.matrixWorld.clone().invert();
  const restInverse=toTrunk.clone().multiply(head.matrixWorld).invert();
  const update=attachHarness(rig,pivots,[asset,wires]);
  const mount=head.getObjectByName("StudioHead");
  check("Head visuals and USB plug follow head_roll",
        mount?.children.length===3 && !!mount.getObjectByName("Head_USB_C"));
  const y=new T.Vector3(0,1,0);
  for (const angle of [0,-Math.PI/2,.72,Math.PI/2,0]) {
    pivots.forEach((pivot,i)=>{
      pivot.rotation.y=angle;
      rotors[i].rotation.z=angle*(i===0?-1:1);
    });
    setJoint(rig,"head_yaw",angle*.2);
    trunk.updateMatrixWorld(true);
    update();
    const headMove=toTrunk.clone().multiply(head.matrixWorld).multiply(restInverse);
    const pose={tiltRad:angle,headYawRad:angle*.2,ringErrorsM:{}};
    pose.hubErrorsM=hubs.map((hub,i)=>{
      const nominal=new T.Vector3(0,0,.17845-axis[2]).applyAxisAngle(y,angle).add(datum(sides[i]));
      const local=hub.geometry.boundingBox.getCenter(new T.Vector3());
      return local.applyMatrix4(hub.matrixWorld).applyMatrix4(toTrunk).distanceTo(nominal);
    });
    for (const w of wires) {
      const mesh=trunk.getObjectByName(w.name);
      const expected=vec(w.path.at(-1));
      if (w.end==="head") expected.applyMatrix4(headMove);
      else {
        const origin=datum(w.end);
        expected.sub(origin).applyAxisAngle(y,angle).add(origin);
      }
      pose.ringErrorsM[w.name]={
        fixed:ring(mesh,false).distanceTo(vec(w.path[0])),
        moving:ring(mesh,true).distanceTo(expected)
      };
    }
    result.poses.push(pose);
    const errors=Object.values(pose.ringErrorsM);
    const maxFixedM=Math.max(...errors.map(e=>e.fixed)), maxMovingM=Math.max(...errors.map(e=>e.moving));
    check("attachHarness pose "+result.poses.length+" fixed and moving rings",
          maxFixedM<1e-6 && maxMovingM<1e-6,{tiltRad:angle,maxFixedM,maxMovingM});
  }
  const maxErrorM=Math.max(...result.poses.flatMap(p=>p.hubErrorsM));
  check("Both spinning hubs follow the tilt axis",maxErrorM<1e-6,{maxErrorM});
}

try {
  check("Node 24",process.versions.node.split(".")[0]==="24",{runtime:process.version});
  const cfg=json(out+"/roles.json"), wires=json(out+"/loom.json");
  const loaded={};
  for (const file of ["backpack.glb","electronics.glb"]) {
    try {
      const asset=await load(out+"/"+file);
      check(file+" Three.js GLTFLoader + MeshoptDecoder",asset.parser.json.asset.version==="2.0");
      loaded[file]=asset;
      inspect(asset,file);
    } catch (e) {
      check(file+" Three.js decode and mesh inspection",false,{error:e.message});
    }
  }
  if (loaded["electronics.glb"]) await compareHead(loaded["electronics.glb"]);
  if (loaded["backpack.glb"]) {
    const boots=geometry(loaded["backpack.glb"],cfg);
    if (loom(wires,boots) && loaded["electronics.glb"]) await harness(loaded["electronics.glb"],wires,cfg);
  }
} catch (e) {
  check("Simulator integration",false,{error:e.stack});
}
console.log(JSON.stringify(result));
"""


def source_checks(doc, wires, check):
    scene = Scene(BLEND)
    objects = dict(scene.objects())
    roots = {node["name"]: node["extras"]["sourceObjects"] for node in doc["nodes"]}
    names = [n for group in roots.values() for n in group]
    blocked = ("Studio", "WonderDuck • glass", "04 • Head / RK3566", "04b • Head / IO")
    dynamic = {w["name"] for w in wires}
    forbidden = [n for n in names if n.startswith(("p_", "visual_", "Infinity floor")) or
                 n in dynamic or objects.get(n) in blocked or n not in objects]
    forbidden.extend(item["name"] for item in doc["nodes"] + doc["meshes"]
                     if item.get("name", "").startswith(("p_", "visual_", "Infinity floor", "lead_")))
    check("No stock, studio, head or flexing meshes in backpack",
          not forbidden and len(names) == len(set(names)), unexpected=forbidden)
    tilt = scene.names["OBT7 | Tilt"]
    moving = {n for n in objects if scene.ptr(scene.names["OB" + n], "Object", "parent") == tilt}
    actual = {n: name[-1] for name in roots if name.startswith(("EDF_rotor_", "T7_pod_"))
              for n in roots[name]}
    swapped = [n for n in moving if actual.get(n) != ("L" if scene.world(n)[:, 1].mean() > 0 else "R")]
    check("Every tilt child assigned by world centroid", moving == set(actual) and not swapped,
          total=len(moving), misassigned=sorted(swapped))
    electronics = roots["T7_electronics"]
    boards = ("01 • ", "01b • ", "02 • ", "02b • ", "03 • ")
    board_names = [n for n in electronics if objects[n].startswith(boards)]
    required = {"FR4 • 36 mm", "FR4 • 42 mm", "FR4 • MTF-02P", "STM32F405RGT6", "bus logic",
                "USB-C • shell", "header • post", "ToF", "optical glass", "lens barrel",
                "Hardware", "Hardware.001", "battery_6S1P_21700", "UBEC_Hobbywing_5A_body"}
    check("Installed power and avionics with reduced PCB detail",
          required.issubset(electronics) and sum(n.startswith("221 • body") for n in electronics) == 4
          and not any(n.startswith(("masked copper", "pad ", "via ", "through pin")) for n in board_names),
          keptBoardParts=len(board_names))
    # The installed base meshes are a separate neutral-pose reference for the driven keys.
    for w in wires:
        rings = scene.world(w["name"]).reshape(-1, 12 if w["end"] == "head" else 16, 3)
        source = rings.mean(1) * .001
        path = np.asarray(w["path"])
        error = np.linalg.norm(source - path, axis=1).max() if source.shape == path.shape else None
        check(w["name"] + " neutral Blender centerline", error is not None and error < 1e-7,
              maxErrorM=error)


def main():
    report = {"source": str(BLEND), "headReference": str(REFERENCE),
              "visual": str(APP / "src/game/flight-pack.js"),
              "policyOverlay": str(OUT / "roles.json"),
              "harness": str(APP / "src/game/flight-harness.js"), "frame": 91,
              "coordinates": "MuJoCo trunk_base, Z up, metres", "files": {}, "gates": []}

    def check(gate, valid, **details):
        report["gates"].append(dict(gate=gate, status="PASS" if valid else "FAIL", **details))

    documents = {}
    for name, budget in [("backpack.glb", 18_000_000), ("electronics.glb", 2_000_000),
                         ("roles.json", None), ("loom.json", None)]:
        path = OUT / name
        raw = path.read_bytes()
        info = report["files"][name] = dict(path=str(path), rawBytes=len(raw),
                                           gzipBytes=len(gzip.compress(raw, mtime=0)))
        if budget:
            magic, version, total, size, chunk = struct.unpack_from("<4sIII4s", raw)
            doc = documents[name] = json.loads(raw[20:20 + size])
            info["extensions"] = doc.get("extensionsUsed", [])
            check(name + " raw size", total == len(raw) <= budget, rawBytes=len(raw), limitBytes=budget)
            check(name + " GLB 2.0 without Draco", (magic, version, chunk) == (b"glTF", 2, b"JSON")
                  and b"KHR_draco_mesh_compression" not in raw[20:20 + size])
        else:
            documents[name] = json.loads(raw)
    try:
        source_checks(documents["backpack.glb"], documents["loom.json"], check)
        run = subprocess.run([NODE, "--input-type=module", "-e", CHECK, str(OUT), str(REFERENCE)],
                             cwd=APP, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
        metrics = json.loads(run.stdout)
        report["gates"].extend(metrics.pop("gates"))
        for name, stats in metrics.pop("assets").items():
            report["files"][name].update(stats)
        report.update(metrics)
    except Exception as error:
        check("Verification completed", False, error=str(error))
    passed = all(g["status"] == "PASS" for g in report["gates"])
    report["status"] = "PASS" if passed else "FAIL"
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for info in report["files"].values():
        print(f"{info['path']}  {info['rawBytes']:,} bytes  gzip {info['gzipBytes']:,}")
        for name, node in info.get("nodes", {}).items():
            bounds = node["boundsM"]
            print(f"  {name}  {node['vertices']:,} vertices  {node['triangles']:,} triangles  "
                  f"{bounds['min']} .. {bounds['max']}")
    for gate in report["gates"]:
        print(gate["status"], gate["gate"], gate.get("error", ""))
    print(report["status"], REPORT)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
