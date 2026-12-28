from parts import *
from front import front_mount
import modules
meta=json.loads((TMP/'source.json').read_text())
omit=('ESC_','01_shoulder','seat_','battery_GNB','nut_battery_cap','fixing_battery_cap')
special=dict(bay())
special.update(front_mount(saddle()))
special.update(controller())
for t,s in [('L',1),('R',-1)]:
    special.update(outboard(t,s))
    special.update(shoe(t,s))
    special.update(servo_parts(t))
    special["Arc_"+t]=read("guard_"+t)
    special["motor_"+t]=motor(t)
    for item in ('bolt','nut'):
        k=f'back_{item}0_{t}'
        special[k]=read(k).translate((0,s*(ANCHORS[0][1]-34),0))
special['02_short_beam']=beam()
for sign in (-1,1):
    for kind,x,y,z,r,dz in [('beam',BASE_X,17,60.3,1.19,2),('shelf',-50.5,32,57.5,1.0,1)]:
        k=f'fixing_{kind}_{sign}'
        special[k]=read(k).fuse(cylinder(x,y*sign,z-.5,r,dz+.5)).clean()
printed=('01_','11_','02_','03_','04_','04d','05_','07_','08_','10_','13_','Arc_','cap','skid_rear','wago_retainer','neck_ear_','04b_','06_horn_plate','09_')
MODULES=dict(ESC_XRotor40A_L=(.05,.05,.06),ESC_XRotor40A_R=(.05,.05,.06),UBEC_Hobbywing_5A=(.05,.05,.06),
             FC_MicoAir405v2=(.06,.08,.1),BusLinker_V3=(.06,.08,.1),MicoAir_MTF02P=(.06,.08,.1))
MODULES[PACK]=(.34,.36,.38)
for k in MODULES:
    old=special.pop(k) if k in special else read(k) if k in meta else None
    b=modules.solid(k,old)
    # Boards and packs stay inside the envelope that the earlier fit studies used.
    if k==PACK or k.startswith('UBEC'):assert (bounds(b)[0]>=bounds(old)[0]-.001).all() and (bounds(b)[1]<=bounds(old)[1]+.001).all(),k
    special[k]=b
shapes={}
for k in meta:
    if k.startswith(omit):continue
    shapes[k]=special[k] if k in special else read(k).translate((DX if wing(k) else 0,0,0))
shapes.update(special)
boxes={k:bounds(b) for k,b in shapes.items()}
data={}
collisions=[]
checked=0
for k,b in shapes.items():
    for n in data:
        if (np.minimum(boxes[k][1],boxes[n][1])-np.maximum(boxes[k][0],boxes[n][0])).min()<.0001:continue
        checked+=1
        vol=b.intersect(shapes[n]).Volume()
        if vol>.001:
            print('overlap',k,n,vol,flush=True)
            collisions.append((k,n,vol))
    data[k]=dict(volume=b.Volume(),center=b.Center().toTuple(),box=boxes[k].tolist())
print('new interfaces',checked,flush=True)
model=cq.Assembly(name='T7-PETG-v3-21700')
volumes={}
for k,b in shapes.items():
    name=k.replace('Arc_','Guard-')
    if (k in special or k.startswith(printed) or k=='pin_L') and not k.startswith('Arc_'):
        cq.exporters.export(b,str(OUT/'cad'/(name+'.step')))
    if k.startswith(printed):volumes[k]=data[k]['volume']
    if k in special or wing(k) or k.startswith(printed+("back_",)):mesh(b,k)
    model.add(b,name=k,color=cq.Color(*(MODULES.get(k) or meta.get(k,{}).get('color') or [.55,.58,.6])))
path=OUT/'cad/T7-PETG-v3-21700.step'
assert len(volumes)==33 and sum(k.startswith(REUSED) for k in volumes)==0
model.export(str(path))
solids=cq.importers.importStep(str(path)).val().Solids()
report=dict(single_solid_valid={k:len(v.Solids())==1 and v.isValid() for k,v in shapes.items()},source_parts=len(shapes),step_solids=len(solids),valid=all(s.isValid() for s in solids),intersection_mm3=collisions,interfaces_tested=checked,scope='All overlapping AABBs, positive volume threshold 0.001 mm^3.',updated=list(shapes),printed_mm3=volumes)
(OUT/'checks/assembly.json').write_text(json.dumps(report,indent=2))
print('invalid', [k for k,v in report['single_solid_valid'].items() if not v],len(shapes),len(solids),flush=True)
assert len(shapes)==len(solids) and report['valid'] and all(report['single_solid_valid'].values()) and not collisions
(TMP/'installed.json').write_text(json.dumps(data))
