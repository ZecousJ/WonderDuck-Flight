"""Outboard bumper, mm. Local origin on the propeller shaft at blade midplane."""
import math
from scipy.interpolate import PchipInterpolator
import cadquery as cq
import numpy as np
from layout import D, R, Y, X, HUB
from link import place, mesh, cylinder
OUT=D/'arc'
INNER=95.5
OUTER=99.3
SPAN=112.
HEIGHT=6.4

def strut():
    # Streamlined transverse sections rise outside the blade disk.
    stations=[
        (16, 29,-26.70,4.0,1.10),
        (20, 29.25,-26.70,3.92,1.14),
        (24, 30,-26.54,3.8,1.28),
        (43, 36,-24.25,2.93,1.42),
        (67, 45,-19.20,2.43,1.53),
        (83, 51,-15.88,2.04,1.55),
        (91, 54,-13.67,1.99,1.56),
        (95, 55,-10.40,2.07,1.62),
        (97, 55.25,-6.85,2.29,1.66),
        (97.38,55.25,-2.15,2.76,1.57)]
    stations=np.array(stations)
    parameter=np.r_[0,np.cumsum(np.linalg.norm(np.diff(stations[:,:3],axis=0),axis=1))]
    stations=PchipInterpolator(parameter,stations,axis=0)(np.linspace(0,parameter[-1],39))
    sections=[]
    for i,(r,deg,z,w,h) in enumerate(stations):
        a=math.radians(deg)
        x,y=math.cos(a),math.sin(a)
        r0,_,z0,*_=stations[max(0,i-1)]
        r1,_,z1,*_=stations[min(len(stations)-1,i+1)]
        slope=math.atan2(z1-z0,r1-r0)
        plane=cq.Plane(origin=(r*x,r*y,z),xDir=(-y,x,0),normal=(x*math.cos(slope),y*math.cos(slope),math.sin(slope)))
        sections.append(cq.Workplane(plane).ellipse(w,h).val())
    return cq.Solid.makeLoft(sections,ruled=True)

def rail():
    flat=HEIGHT/2-(OUTER-INNER)/2
    profile=(cq.Workplane('XZ').moveTo(INNER,-flat).lineTo(INNER,flat)
        .threePointArc((97.4,HEIGHT/2),(OUTER,flat))
        .lineTo(OUTER,-flat)
        .threePointArc((97.4,-HEIGHT/2),(INNER,-flat)).close())
    arc=profile.revolve(SPAN,(0,0),(0,1)).val().rotate((0,0,0),(0,0,1),90-SPAN/2)
    return arc.fillet(1.24,[e for e in arc.Edges() if e.geomType()=="LINE" and e.Center().Length<97])

def guard():
    spider=cylinder(0,0,-27.95,18.55,2.5).cut(cylinder(0,0,-29,5.5,5))
    for i in (-9.5,9.5):
        for j in (-9.5,9.5):
            spider=spider.cut(cylinder(i,j,-29,1.71,5))
    a=strut()
    shape=spider.fuse(a,a.mirror('YZ'),rail()).clean()
    assert shape.isValid() and len(shape.Solids())==1
    return shape.translate((0,Y,HUB))

def build():
    s=guard()
    for t in 'LR':
        b=place(s,t)
        cq.exporters.export(b,str(OUT/f'Arc-{t}.step'))
        m=mesh(b,'arc_'+t)
        print(t,len(m.faces),b.Volume(),m.bounds.round(2),flush=True)
if __name__=='__main__':build()
