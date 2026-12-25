"""Fixed straight arm and separate pivoting motor shoe. Local +Y runs toward the left motor."""
from layout import *
import cadquery as cq
import trimesh as tm
from cadquery import Vector as V
def cylinder(x,y,z,r,h):return cq.Solid.makeCylinder(r,h,(x,y,z))
def along(x,y,z,r,h):return cq.Solid.makeCylinder(r,h,(x,y,z),(0,1,0))
def block(x,y,z,w,d,h,r=0,b=0):
    p=cq.Workplane('XY',origin=(x,y,z)).box(w,d,h,centered=(True,True,False))
    if r:p=p.edges('|Z').fillet(r)
    if b:p=p.edges('not |Z').fillet(b)
    return p.val()
def web(points,width,radius):
    p=cq.Workplane("YZ",origin=(-width/2,0,0)).polyline(points).close().extrude(width)
    return p.edges("|X").fillet(radius).val()
def arm():
    foot=block(0,72.12,56,31.2,11.3,8.65,2,.45)
    spine=block(0,121.2,59.2,24,97.2,10.8,5,1.7)
    flange=block(-4.70,144.52,62,55.1,6.7,19.8,1.95,.7)
    beam=foot.fuse(spine,flange)
    post=web([(141,63.6),(165.3,63.6),(171.9,70),(171.9,96),(160.9,96),(160.9,81),(143,69)],19.,2.0)
    crown=along(0,160.9,Z,9.5,11.)
    beam=beam.fuse(post,crown)
    cut=[along(0,160,Z,2.33,13),along(0,160,Z,4.59,4.93),along(0,160,Z,5.30,1.93),
         along(0,167.86,Z,4.59,5),along(0,170.87,Z,5.30,2)]
    for x in (-10.5,10.5):
        cut.append(cylinder(x,75,55,1.68,8))
        plane=cq.Plane(origin=(x,75,58.4),xDir=(0,1,0),normal=(0,0,1))
        cut.append(cq.Workplane(plane).polygon(6,5.74/math.cos(math.pi/6)).extrude(15).val())
    for x in (-26.409255,17.):
        cut.append(along(x,140,77,1.67,9))
        plane=cq.Plane(origin=(x,141.37,77),xDir=(0,0,-1),normal=(0,1,0))
        cut.append(cq.Workplane(plane).polygon(6,5.74/math.cos(math.pi/6)).extrude(10).val())
    for v in (87,97,107,117,127):
        cut.append(cq.Workplane('XY',origin=(0,v,58)).slot2D(15,4.6,19).extrude(14).val())
    cut.append(cq.Workplane('YZ',origin=(-15,165.4,80)).slot2D(9.4,4.55,90).extrude(30).val())
    return beam.cut(*cut).clean()
def shoe():
    plate=block(0,Y,MOUNT-7.2,34.8,33.6,4.7,7.1,.72)
    stem=web([(174.3,95),(178.4,88.5),(194.4,88.5),(202.8,122),(204.3,148),(175.5,148)],11.8,2.4)
    stem=stem.fillet(.85,[e for e in stem.Edges() if e.BoundingBox().xlen<1e-6])
    b=stem.fuse(plate,along(0,173.4,Z,7.8,21),block(4.2,185,90.2,12,10.95,9.6,1.42,.5))
    cut=[along(0,172,Z,2.06,29),cq.Solid.makeCylinder(1.63,11,(0,185,Z),(1,0,0)),cylinder(0,Y,MOUNT-9,4.25,11)]
    plane=cq.Plane(origin=(7.35,185,Z),xDir=(0,0,-1),normal=(1,0,0))
    cut.append(cq.Workplane(plane).polygon(6,5.72/math.cos(math.pi/6)).extrude(6).val())
    cut.append(cq.Workplane('YZ',origin=(-12,188.7,122.85)).slot2D(33.5,12.4,90).extrude(25).val())
    for i in (-9.5,9.5):
        for j in (-9.5,9.5):cut.append(cylinder(i,Y+j,MOUNT-8.6,1.7,9))
    return b.cut(*cut).clean()
def lug_bolt(x,y):
    shank=cylinder(x,y,MOUNT-7.2,1.5,10.5)
    head=(cq.Workplane('XY',origin=(x,y,MOUNT-10.2)).circle(2.75).extrude(3).edges('<Z').fillet(.24)
        .faces('<Z').workplane().polygon(6,2.9).cutBlind(-1.63).val())
    return head.fuse(shank)
def fairlead():
    return cq.Workplane("XY",origin=(17.1,Y,MOUNT+2.65)).box(4.9,11.5,4.12).edges("|X").fillet(1.34).edges(">X").fillet(.28).val()
def drive():
    shell=cylinder(0,Y,MOUNT,BELL_R,21.7)
    shell=shell.cut(*[cylinder(i,Y+j,MOUNT-1,1.5,5.3) for i in [-9.5,9.5] for j in [-9.5,9.5]])
    return shell.fuse(cylinder(0,Y,MOUNT+21.7,2.5,15),fairlead()).clean()
def pin():
    return along(0,150.12,Z,1.997,44.)
def mesh(body,name):
    vv,ff=body.tessellate(.029,.101)
    m=tm.Trimesh(np.array([p.toTuple() for p in vv]),ff,process=False)
    m.merge_vertices(digits_vertex=5)
    m.update_faces(m.unique_faces()&m.nondegenerate_faces(height=1e-7))
    m.remove_unreferenced_vertices()
    np.savez(TMP/(name+'.npz'),v=m.vertices,f=m.faces)
    return m
def place(m,t):
    if t=='R':m=m.mirror('XZ')
    return m.translate((X,0,0))
def build():
    for k,func in [('04_arm',arm),('05_shoe',shoe),('pin',pin),('boot',fairlead)]:
        if k=="04_arm":
            from mount import reinforcement
            b=reinforcement(func())
        else:b=func()
        print(k,b.isValid(),len(b.Solids()),b.Volume(),flush=True)
        assert b.isValid() and len(b.Solids())==1 and b.Volume()>0
        for t in 'LR':
            a=place(b,t)
            if k!='boot':cq.exporters.export(a,str(D/'cad'/(k+'_'+t+'.step')))
            m=mesh(a,k+'_'+t)
            print(t,m.bounds.round(2).tolist(),m.is_volume,flush=True)
    for t in 'LR':
        for j,(dx,dy) in enumerate([(x,y) for x in (-9.5,9.5) for y in (-9.5,9.5)]):
            mesh(place(lug_bolt(dx,Y+dy),t),'screw_'+t+str(j))
if __name__=='__main__':build()
