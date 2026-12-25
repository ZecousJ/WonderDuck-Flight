"""Backpack STEP in mm. The motor and blade surfaces are reference geometry."""
from link import *
from mount import screw
from prop import loop
from guard import elements

def prop_geom():
    sections=[]
    for r in (6.3,9.,12.,15.,19.,23.,28.,34.,41.,48.,55.,62.,68.,74.,77.,81.,83.,85.,86.5,87.5,88.45,88.88,R):
        pts=loop(r,18)
        pts[:,0]=min(r,math.sqrt(R**2-np.max(pts[:,1]**2)))
        sections.append(cq.Wire.makePolygon([V(*q) for q in pts],close=True))
    b=cq.Solid.makeLoft(sections,ruled=True)
    def rotate(a):return b.rotate((0,0,0),(0,0,1),a)
    rotor=cylinder(0,0,-3.75,9.48,7.5).fuse(b,rotate(120),rotate(240)).cut(cylinder(0,0,-5,2.52,10)).clean()
    assert rotor.isValid() and rotor.Volume()>0 and len(rotor.Solids())==1
    return rotor.rotate((0,0,0),(0,0,1),AZ['L']).translate((0,Y,HUB))

def prop_nut():
    cap=cq.Workplane('XY',origin=(0,Y,HUB+4.61)).polygon(6,10.44).extrude(4.74).val()
    return cap.fuse(cylinder(0,Y,HUB+3.75,6.55,.86),
                    cylinder(0,Y,HUB+9.35,4.35,.75),cylinder(0,Y,HUB+10.1,3.53,.7)).cut(cylinder(0,Y,HUB+3,2.5,10)).clean()

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
def bounds(a):
    box=Bnd_Box()
    BRepBndLib.Add_s(a.wrapped,box,False)
    return np.array(box.Get()).reshape(2,3)
def main():
    source=cq.Assembly.load(str(ROOT/'cad/backpack.step'))
    new=cq.Assembly(name='WonderDuck_T7')
    keep={};skip=[];shifted=[]
    for body,name,loc,paint in source:
        n=name.split('/')[-1]
        if n in ("cf_beam_spar","01_saddle") or removed(n):skip.append(n);continue
        shift=moved(n)
        if any(shift):
            loc=cq.Location(V(*shift))*loc
            shifted.append(n)
        keep[n]=body.located(loc)
        new.add(body,name=n,loc=loc,color=paint)
    print('kept',len(keep),'relocated',len(shifted),'removed',len(skip),flush=True)
    props=prop_geom()
    print('prop volume',props.Volume(),flush=True)
    metrics={};additions={}
    for key,color in [('01_shoulder',(.97,.66,.08)),('CF328',(.135,.15,.18))]+[(k,(.19,.20,.22)) for k in SKIDS]:
        body=cq.importers.importStep(str(D/'cad'/(key+'.step'))).val()
        assert body.isValid() and body.Volume()>0 and len(body.Solids())==1
        additions[key]=body
        new.add(body,name=key,color=cq.Color(*color))
        metrics[key]=round(body.Volume(),3)
    for k,(_,x,y,z) in SEATS.items():
        body=screw(x,y)
        additions['seat_'+k]=body
        new.add(body,name='seat_'+k,color=cq.Color(.49,.51,.53))

    cage=list(elements())
    for t in 'LR':
        group=cq.Assembly(name='cage_'+t)
        for key,shape,mat in cage:
            tone={'yellow':(.98,.62,.04),'boot':(.09,.10,.11),'hub':(.20,.22,.24)}.get(mat,(.13,.145,.16))
            group.add(place(shape,t),name='guard_'+t+'_'+key,color=cq.Color(*tone))
        new.add(group)
        for k in ('04_arm','05_shoe','pin'):
            b=cq.importers.importStep(str(D/'cad'/(k+'_'+t+'.step'))).val()
            assert b.isValid() and b.Volume()>0 and len(b.Solids())==1
            additions[k+'_'+t]=b
            metrics[k+'_'+t]=round(b.Volume(),3)
            color={'04_arm':(.21,.23,.25),'05_shoe':(.98,.65,.03),'pin':(.56,.59,.61)}[k]
            new.add(b,name=k+'_'+t,color=cq.Color(*color))
        for k,shape,color in [('motor',drive(),(.13,.14,.15)),('prop',props,(.16,.18,.20)),('nut',prop_nut(),(.7,.49,.13))]:
            body=place(shape,t)
            assert body.isValid() and body.Volume()>0 and len(body.Solids())==1,k
            additions[k+'_'+t]=body
            new.add(body,name=k+'_'+t,color=cq.Color(*color))
        for j,(dx,dy) in enumerate([(x,y) for x in (-9.5,9.5) for y in (-9.5,9.5)]):
            bolt=place(lug_bolt(dx,Y+dy),t)
            additions['bolt_'+t+str(j)]=bolt
            new.add(bolt,name='T7_mount_'+t+str(j),color=cq.Color(.51,.52,.54))
    print('new',len(additions),flush=True)
    dst=D/'cad/Twin7-backpack.step'
    new.export(str(dst))
    alternative=cq.Assembly(name='T7_shoulder_only')
    for b,name,loc,col in new:
        k=name.split('/')[-1]
        if not back_mount(k):alternative.add(b,name=k,loc=loc,color=col)
    otherfile=D/'cad/Twin7-shoulder-only.step'
    alternative.export(str(otherfile))
    print('exported',flush=True)
    boxes={k:bounds(a) for k,a in {**keep,**additions}.items()}
    overlaps=[]
    for k,obj in additions.items():
        for n,other in keep.items():
            lo=np.maximum(boxes[k][0],boxes[n][0])
            hi=np.minimum(boxes[k][1],boxes[n][1])
            if np.min(hi-lo)<.0001:continue
            vol=obj.intersect(other).Volume()
            if vol>.001:overlaps.append([k,n,round(vol,4)])
        keep[k]=obj
        print(k,overlaps[-1:],flush=True)
    for t in 'LR':
        for key,obj,mat in cage:
            b=place(obj,t)
            box=bounds(b)
            for k,other in keep.items():
                if np.min(np.minimum(box[1],boxes[k][1])-np.maximum(box[0],boxes[k][0]))<.0001:continue
                vol=b.intersect(other).Volume()
                if vol>.001:overlaps.append([key+'_'+t,k,round(vol,4)])
    loaded=cq.importers.importStep(str(dst)).val().Solids()
    print('solids',len(loaded),overlaps,flush=True)
    assert len(loaded)==len(keep)+2*len(cage)
    secondary=cq.importers.importStep(str(otherfile)).val().Solids()
    assert len(secondary)==sum(not back_mount(k) for k in keep)+2*len(cage)
    (D/'checks/assembly.json').write_text(json.dumps(dict(guard_per_side=len(cage),guard_solid_volume_mm3=round(sum(a.Volume() for _,a,_ in cage),2),shoulder_only_solids=len(secondary),relocated=shifted,replaced=skip,unchanged=len(keep)-len(shifted)-len(additions),solids=len(loaded),volume_mm3=metrics,overlaps_mm3=overlaps),indent=1))
if __name__=='__main__':main()
