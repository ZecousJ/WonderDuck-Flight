"""Low-profile 112 degree bumper, with three tapered ribs."""
from arc import *
from layout import TMP
from dimensions import MOTOR_BOLT

def rib(straight):
    # Radius, azimuth, height, and ellipse semi-axes; keep the motor land flat.
    data=np.array([
        (16,29,-26.70,5.7,1.26),(19,29.3,-26.67,5.9,1.29),
        (23,30,-26.34,6,1.45),(29,31,-25.75,5.35,2.12),
        (44,36,-23.3,4.05,2.7),(67,45,-19.2,3.20,2.58),
        (84,51,-17.1,2.84,2.36),(91,54,-15.0,2.6,2.21),
        (96.6,55,-11.45,2.56,2.15),(97.8,55.25,-6.85,2.82,2.02),
        (98.,55.25,-2.15,3.44,1.87)])
    data[:,3]*=np.interp(data[:,0],[16,23,44,84,98],[1,1.08,1.13,1.09,1.04])
    data[:,4]*=np.interp(data[:,0],[16,23,44,84,98],[1,1,1.30,1.10,1])
    if straight:
        data[:,1]=90
        data[:,3]*=.78
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(data[:,[0,2]],axis=0),axis=1))]
    interp=PchipInterpolator(dist,data,axis=0)
    sections=[]
    for u in np.linspace(0,dist[-1],44):
        r,az,z,w,h=interp(u)
        dr,_,dz,*_=interp(u,1)
        x,y=np.cos(np.radians(az)),np.sin(np.radians(az))
        plane=cq.Plane(origin=(r*x,r*y,z),xDir=(-y,x,0),normal=(x*dr,y*dr,dz))
        sections.append(cq.Workplane(plane).ellipse(w,h).val())
    return cq.Solid.makeLoft(sections,ruled=True)
def guard():
    base=cylinder(0,0,-27.95,18.55,2.5).cut(cylinder(0,0,-29,5.5,5))
    for i in (-MOTOR_BOLT,MOTOR_BOLT):
        for j in (-MOTOR_BOLT,MOTOR_BOLT):base=base.cut(cylinder(i,j,-29,1.71,5))
    ring=(cq.Workplane('XZ').moveTo(95.5,-1.25).lineTo(95.5,1.25)
          .threePointArc((98,3.75),(100.5,1.25)).lineTo(100.5,-1.25)
          .threePointArc((98,-3.75),(95.5,-1.25)).close()
          .revolve(SPAN,(0,0),(0,1)).val().rotate((0,0,0),(0,0,1),90-SPAN/2))
    rim=ring.fillet(1.6,[e for e in ring.Edges() if e.geomType()=='LINE' and e.Center().Length<97])
    side=rib(False)
    part=base.fuse(side,side.mirror('YZ'),rib(True),rim).clean()
    assert part.isValid() and len(part.Solids())==1
    part=part.cut(cylinder(0,0,-25.45,18.6,5)).clean()
    part=part.cut(cq.Solid.makeBox(240,150,10,(-120,-25,-37.95))).clean()
    return part.translate((0,Y,HUB))
if __name__=='__main__':
    from dimensions import X
    shape=guard().translate((X,0,0))
    for sign,t in [(1,'L'),(-1,'R')]:
        b=shape if sign==1 else shape.mirror('XZ')
        b.exportBrep(str(TMP/f'guard_{t}.brep'))
        cq.exporters.export(b,str(D/'petg_v3_21700/cad'/f'Guard-{t}.step'))
