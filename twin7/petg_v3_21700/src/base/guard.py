"""Guard rings, load-bearing spider and raised stand-offs, local to the left prop."""
from link import *

def circle(r1,r0,z,h):
    return cylinder(0,0,z,r1,h).cut(cylinder(0,0,z-.3,r0,h+.6))
def bar(x0,x1,t,z,height):
    return block((x0+x1)/2,0,z,x1-x0,t,height,min(t*.41,2))
def spin(b,angle):
    return b.rotate((0,0,0),(0,0,1),angle)
def cage():
    for j,(z,h) in enumerate([(-20.,4.5),(-2.5,5),(15.5,4.5)]):
        yield f'rail_{j}',circle(100,95.5,z,h),'black' if j!=1 else 'skirt'
    yield 'yellow_pinstripe',circle(100.27,100.,-.68,1.36),'yellow'
    for j in range(16):
        ang=11.25+22.5*j
        post=bar(96.1,99.65,3.8 if j%2==0 else 2.2,2.5,13)
        for k,off in enumerate([-18.,0.]):
            yield f'web_{j}_{k}',spin(post.translate((0,0,off)),ang),'bridge'
    # The axial pads bear on the perimeter and stand clear of the screens.
    trim=cylinder(0,0,-.69,100.28,1.38)
    for j in range(8):
        ang=j*45
        for s in (-1,1):
            p=block(97.8,0,20 if s>0 else -33.5,6.45,12.4,13.5,2.72,.79)
            yield f'stop_{s}_{j}',spin(p,ang),'yellow'
            q=block(97.8,0,33.5 if s>0 else -35,5.8,11.8,1.5,2.66,.46)
            yield f'pad_{s}_{j}',spin(q,ang),'boot'
        # Tangential sacrificial pads at the outer edge.
        rail=block(101.2,0,-19.7,2.4,12.5,39.4,.97,.55)
        yield f'rub_{j}',spin(rail.cut(trim),ang),'yellow'
    for j,r in enumerate((14.,29.,44.,59.,74.,88.)):
        yield f'upper_hoop_{j}',circle(r+.61,r-.61,21.7,1.28),'bridge'
        if j>=1:yield f'lower_hoop_{j}',circle(r+.61,r-.61,-22.98,1.28),'bridge'
    yield 'top_crown',cylinder(0,0,21.7,10,1.28),'black'
    yield 'inlay',cylinder(0,0,22.98,7.55,.53),'yellow'
    for j in range(16):
        ang=j*22.5+11.25
        yield f'top_rib_{j}',spin(bar(8.2 if j%2==0 else 27.8,98.8,1.35,20,1.7),ang),'bridge'
        yield f'lower_rib_{j}',spin(bar(27.8,98.8,1.35,-21.7,1.7),ang),'bridge'
    plate=circle(19.25,5.5,-27.95,2.5)
    for i in [-9.5,9.5]:
        for j in [-9.5,9.5]:plate=plate.cut(cylinder(i,j,-29,1.71,5))
    for j in range(4):
        arm=bar(16.7,99.25,6.8,-27.95,2.5)
        arm=arm.cut(cq.Workplane('XY',origin=(56,0,-30)).slot2D(52,3.27).extrude(6).val())
        plate=plate.fuse(spin(arm,45+j*90))
        # Inboard seats connect spider to the lower grid, between radial ribs.
        for i,r in enumerate([44.,74.,98.]):
            seat=block(r,0,-25.45,3.5,5.6,5.45 if r==98 else 2.47,1.)
            yield f'standoff_{i}_{j}',spin(seat,45+90*j),'hub'
    yield 'spider',plate.clean(),'hub'

def elements():
    for k,s,m in cage():
        yield k,s.translate((0,Y,HUB)),m
def build():
    from collections import defaultdict
    materials=defaultdict(list);g=cq.Assembly(name='T7_guard')
    for k,a,mat in elements():
        assert a.isValid() and a.Volume()>0 and len(a.Solids())==1,k
        materials[mat].append(a)
        g.add(a,name=k,color=cq.Color(.98,.62,.04) if mat=='yellow' else cq.Color(.13,.145,.16))
    g.export(str(D/'cad/guard-reference.step'))
    for side in 'LR':
        for mat,solids in materials.items():
            m=cq.Compound.makeCompound(solids)
            a=place(m,side)
            v,f=a.tessellate(.08,.09)
            obj=tm.Trimesh(np.asarray([p.toTuple() for p in v]),f,process=False)
            obj.merge_vertices(digits_vertex=4)
            obj.remove_unreferenced_vertices()
            np.savez(TMP/f'guard_{side}_{mat}.npz',v=obj.vertices,f=obj.faces)
            print(side,mat,len(solids),round(a.Volume(),1),len(f),flush=True)
    (TMP/'guard.json').write_text(json.dumps(list(materials)))
if __name__=='__main__':build()
