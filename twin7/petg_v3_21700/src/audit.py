"""Inspect screw access on the installed neutral scene and lands on the STEP solids."""
from scene import Scene,FILE,OUT,tm,np,json
from dimensions import BOLTS,CLAMPS,LOCKS,CX,CZ
from parts import cq,hexagon,Z,X
from trimesh.collision import CollisionManager

def tooling():
    tools=CollisionManager()
    names=[]
    for t,sign in [('L',1),('R',-1)]:
        for i,y in enumerate(CLAMPS):
            for j,x in enumerate(BOLTS):
                name=f'clamp_bolt{i}{j}_{t}'
                names.append(name)
                tool=tm.creation.cylinder(radius=3.05,height=95,sections=64)
                tools.add_object(name,tool.apply_translation([x,y*sign,119.8]))
    s=Scene(FILE)
    hits={}
    for n,g in s.objects():
        b=s.mesh(n)
        if not s.value(b,'Mesh','totpoly','i'):continue
        v,f=s.geometry(n)
        if v[:,2].max()<72.3 or v[:,0].min()>CX+15 or v[:,0].max()<CX-15:continue
        hit,part=tools.in_collision_single(tm.Trimesh(v,f,process=False),return_names=True)
        if hit:hits[n]=sorted(part)
    return dict(direction='+Z',driver_diameter_mm=6.1,clear_height_mm=95,bolts=names,hits=hits)

def solid(name):
    return cq.importers.importStep(str(OUT/'cad'/(name+'.step'))).val()

def inspect():
    path=OUT/'checks/assembly.json'
    data=json.loads(path.read_text())
    a,b=[hexagon((X+7.05,y,Z),(1,0,0),6) for y in LOCKS]
    wall=a.distance(b)
    shoe=solid('05_shoe_L')
    bridge=cq.Solid.makeBox(2.4,wall,2,(X+7.05,(sum(LOCKS)-wall)/2,Z-1))
    assert abs(bridge.intersect(shoe).Volume()-bridge.Volume())<.001
    assert wall>=1.8
    data.update(nut_pocket_wall_mm=wall,nut_pitch_mm=LOCKS[1]-LOCKS[0],clamp_tool_access=tooling())
    stops={}
    for t,s in [('L',1),('R',-1)]:
        arm=solid('04_arm_esc_'+t)
        stops[t]=sum(f.Area() for f in arm.Faces() if abs(f.Center().y-s*164.2)<1e-5 and f.BoundingBox().ylen<.001)
        assert stops[t]>99.99
    data['end_stop_area_mm2']=stops
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False))
    print(wall,stops,data['clamp_tool_access'])
    assert not data['clamp_tool_access']['hits']

if __name__=='__main__':inspect()
