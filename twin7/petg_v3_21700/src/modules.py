"""Bought-in modules, modelled from the real parts: ESC, battery, UBEC and the three boards.

solid(k)   one closed solid for the STEP assembly.
layers(k)  [(scene material, solid)] for the Blender scene, with printed text and lead colours.
"""
import json
from pathlib import Path
from link import *
from dimensions import PACK

FONT='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
ESC_GRAMS=40.
SEAT=54.                # underside of the two cross bars in 04
ESC_X,ESC_Y=-51.,131.   # XRotor 40A OPTO, 56 x 25.2 x 12.4 mm, centred between the straps
POWER=((-59.,'w1',1.98),(-51.,'w0',1.98),(-45.,'w4',.46),(-42.2,'w0',.46))
PHASE=(-59.,-51.,-43.)
SCENE={'ESC_XRotor40A_L':'Hardware','ESC_XRotor40A_R':'Hardware.001','UBEC_Hobbywing_5A':'UBEC_Hobbywing_5A_body',PACK:PACK}
BOARDS=dict(FC_MicoAir405v2=('FC',2,73.5,75.1),BusLinker_V3=('BUS',2,73.6,75.2),MicoAir_MTF02P=('MTF',2,-38.,-37.))

def box(a,b):
    a,b=np.array(a,float),np.array(b,float)
    return cq.Workplane('XY',origin=tuple((a+b)/2)).box(*(b-a)).val()

def tube(p,d,h,r):
    return cq.Solid.makeCylinder(r,h,V(*p),V(*d))

def union(parts):
    b=parts[0].fuse(*parts[1:]).clean()
    s=b.Solids()
    assert len(s)==1 and s[0].isValid(),(len(s),[round(x.Volume(),3) for x in s])
    return s[0]

def skin(sections,plane):
    """Ruled loft through rounded rectangles: (station, u0, u1, w0, w1, radius)."""
    wires=[]
    for t,u0,u1,w0,w1,r in sections:
        q=.7071067811865476*r
        c=[(u1-r,w0+r),(u1-r,w1-r),(u0+r,w1-r),(u0+r,w0+r)]
        a=[((0,-r),(q,-q),(r,0)),((r,0),(q,q),(0,r)),((0,r),(-q,q),(-r,0)),((-r,0),(-q,-q),(0,-r))]
        rows=[[plane(t,u+x,w+y) for x,y in arc] for (u,w),arc in zip(c,a)]
        edges=[]
        for i in range(4):
            edges.append(cq.Edge.makeThreePointArc(*[V(*p) for p in rows[i]]))
            edges.append(cq.Edge.makeLine(V(*rows[i][2]),V(*rows[(i+1)%4][0])))
        wires.append(cq.Wire.assembleEdges(edges))
    return cq.Solid.makeLoft(wires,True)

def letters(rows,origin,x,n,depth=.05):
    """rows: (text, size, u, v). Raised print, readable along x when seen against n."""
    plane=cq.Plane(origin=origin,xDir=x,normal=n)
    out=[]
    for text,size,u,v in rows:
        w=cq.Workplane(plane).center(u,v).text(text,size,depth,fontPath=FONT,halign='center',valign='center',combine=False)
        out.extend(w.val().Solids() if hasattr(w.val(),'Solids') else w.solids().vals())
    return cq.Compound.makeCompound(out)

def frame(plane,w,h,t,depth):
    return cq.Workplane(plane).rect(w,h).rect(w-2*t,h-2*t).extrude(depth).val()

def esc(s):
    """Shrink-wrapped XRotor 40A with its own leads. The label step hangs between the straps."""
    at=lambda t,u,w:(u,s*t,w)
    def row(y,wide,bottom,top=SEAT,r=2.2):return (y,ESC_X-wide/2,ESC_X+wide/2,bottom,top,r)
    y0,y1=ESC_Y-28,ESC_Y+28
    rows=[row(y0,22.0,45.9,53.1),row(y0+1.2,22.7,45.4,53.6),row(y0+3.2,23.6,45.05),row(y0+7,24.4,45.),
          row(y0+11.4,25.0,44.95),row(y0+13.4,25.2,43.3),row(y0+14.8,25.2,41.75),
          row(y1-14.8,25.2,41.75),row(y1-13.2,25.2,43.3),row(y1-11.2,25.0,44.95),
          row(y1-6.5,24.0,45.),row(y1-3,23.2,45.1),row(y1-1.2,22.5,45.5,53.5),row(y1,22.0,45.9,53.1)]
    if s<0:rows=rows[::-1]
    body=skin(rows,lambda t,u,w:at(t,u,w))
    # Open shrink mouths, with the leads leaving a dark recess.
    for y in (y0,y1):
        lo,hi=(y-1,y+1.1) if y==y0 else (y-1.1,y+1)
        body=body.cut(box((ESC_X-10.3,min(s*lo,s*hi),46.7),(ESC_X+10.3,max(s*lo,s*hi),52.3)))
    yc=s*ESC_Y
    label=cq.Workplane('XY',origin=(ESC_X,yc,41.6)).rect(22.6,25.4).extrude(.2).edges('|Z').fillet(1.6).val()
    leads=[(m,tube((x,s*88.5,49.5),(0,s,0),y0+2.5-88.5,r)) for x,m,r in POWER]
    leads+=[('T7 • wire',tube((x,s*(y1-2.5),49.5),(0,s,0),173.5-y1+2.5,1.59)) for x in PHASE]
    plane=cq.Plane(origin=(ESC_X,yc,41.6),xDir=(0,s,0),normal=(0,0,-1))
    # Read from below with the motor leads on the right on both sides.
    up=np.cross([0,0,-1],[0,s,0])
    ink=[('gold',frame(plane,23.4,20.6,.32,.04)),
         ('gold',letters([('40A',6.4,5.2,1.6),('2-6S LiPo',2.1,5.2,-3.4),('No BEC',2.1,5.2,-6.4)],plane.origin.toTuple(),(0,s,0),(0,0,-1))),
         ('gold',letters([('X',9.,-6.2,-1.2)],plane.origin.toTuple(),(0,s,0),(0,0,-1))),
         ('ivory',letters([('XRotor',3.2,-3.4,7.0)],plane.origin.toTuple(),(0,s,0),(0,0,-1)))]
    return [('Black silicone',body),('case',label)]+leads,ink

def battery():
    """2 x 3 21700 pack: 46 x 76 x 68 mm film, cells along Y."""
    cx,cz,R=-94.,2.,12.
    dip=.7
    def profile(o,y):
        # o insets the film outline. Shallow valleys follow the gaps between cells.
        r=R-o
        x,z=23-o,34-o
        P=lambda a,b:V(cx+a,y,cz+b)
        q=.7071067811865476*r
        e=[]
        def arc(a,b,c):e.append(cq.Edge.makeThreePointArc(P(*a),P(*b),P(*c)))
        arc((11,z),(11+q,22+q),(x,22))
        arc((x,22),(x-dip,11),(x,0));arc((x,0),(x-dip,-11),(x,-22))
        arc((x,-22),(11+q,-22-q),(11,-z))
        arc((11,-z),(0,-z+dip),(-11,-z))
        arc((-11,-z),(-11-q,-22-q),(-x,-22))
        arc((-x,-22),(-x+dip,-11),(-x,0));arc((-x,0),(-x+dip,11),(-x,22))
        arc((-x,22),(-11-q,22+q),(-11,z))
        arc((-11,z),(0,z-dip),(11,z))
        return cq.Wire.assembleEdges(e)
    film=cq.Solid.makeLoft([profile(o,y) for y,o in [(-38,3.2),(-37.7,1.6),(-36.6,.5),(-34.8,0),(34.8,0),(36.6,.5),(37.7,1.6),(38,3.2)]],True)
    ends=[]
    for s in (-1,1):
        # The film leaves the insulator visible in the middle of each end.
        pocket=cq.Solid.extrudeLinear(profile(6.2,s*37.55),[],V(0,s*2,0))
        film=film.cut(pocket)
        paper=cq.Solid.extrudeLinear(profile(6.25,s*37.3),[],V(0,s*.35,0))
        cells=[tube((cx+i*11,s*37.5,cz+22*j),(0,s,0),.3,4.6) for i in (-1,1) for j in (-1,0,1)]
        ends.append((paper,cells))
    return film,ends

def pack_layers():
    film,ends=battery()
    out=[('slate',film)]
    for paper,cells in ends:
        out.append(('ivory',paper))
        out.extend(('ivory',c) for c in cells)
    return out,[]

def pack_label():
    """Printed sleeve on the rear face, clear of the lead exits above it."""
    o,x,n=(-117.12,0,-7.5),(0,-1,0),(-1,0,0)
    base=box((-117.12,-31,-27),(-116.6,31,12))
    ink=letters([('6S1P  21700',7.4,-1.,9.6),('22.2 V  Li-ion',4.6,-1.,1.2),('XT60  ·  XH 7P',3.4,-1.,-5.2)],o,x,n)
    band=box((-117.16,-31,-25.2),(-116.9,31,-19.6))
    tag=letters([('4000–5000 mAh   ≥70 A',3.3,0,-14.9)],(-117.16,0,-7.5),x,n)
    balance=box((-117.14,-27.2,19.2),(-116.5,-12.8,24.8))  # tape around the seven balance leads
    return [('ivory',base),('ink',ink),('amber',band),('ink',tag),('ink',balance)]

def pack_exits():
    """Heat-resistant tape where the two main leads leave the film."""
    return [('amber',box((-117.14,19.5,16.2),(-116.5,28.5,31.8)))]

def ubec():
    """Shrink-wrapped 50 x 17 x 10 mm regulator. Input and jumper pins face the tail."""
    at=lambda t,u,w:(t,u,w)
    rows=[(-120,53.2,60.6,14.4,28.4,1.6),(-118.6,52.5,61.4,13.6,29.3,2.),(-113.4,52.4,61.6,13.5,29.5,2.4),
          (-111.6,52.9,60.9,14.3,28.8,2.4),(-110.2,52.2,61.7,13.2,29.8,1.2),(-109.6,52.,61.9,13.,30.,.9),
          (-77.4,52.,61.9,13.,30.,.9),(-76.6,52.3,61.5,13.4,29.4,1.2),(-73.8,53.2,60.6,15.2,26.6,1.4),(-70,53.5,60.4,14.4,27.4,1.)]
    body=skin(rows,at)
    body=body.cut(box((-121,54,19.6),(-118.4,60,26.6)))
    can=tube((-119.6,56.9,17.0),(1,0,0),3,2.4)
    body=body.cut(tube((-121,56.9,17.),(1,0,0),1.6,2.5))
    pins=[box((-119.9,54.6+2.0*i,24.4),(-117.6,55.1+2.0*i,24.9)) for i in range(3)]
    wires=[(m,tube((-120,y,23),(1,0,0),3,.48)) for y,m in ((55.,'w0'),(59.,'w1'))]
    wires+=[(m,tube((-73,y,20),(1,0,0),3,.58)) for y,m in ((55.,'w0'),(59.,'w1'))]
    label=cq.Workplane(cq.Plane(origin=(-95,61.8,21.5),xDir=(-1,0,0),normal=(0,1,0))).rect(22.4,14.6).extrude(.18).edges('|Y').fillet(1.1).val()
    o,x,n=(-95,61.98,21.5),(-1,0,0),(0,1,0)
    rows=[('UBEC 5A',3.5,-2.5,4.4),('2-8S',1.8,8.1,4.),('5.0V',1.7,-7,-5.6),('6.0V',1.7,0,-5.6),('7.4V',1.7,7,-5.6)]
    ink=[letters(rows,o,x,n,.02)]
    plane=cq.Plane(origin=o,xDir=x,normal=n)
    for i,u in enumerate((-7,0,7)):
        # The jumper mark is filled on the 7.4 V setting used by this kit.
        w=cq.Workplane(plane).center(u,-1.9).rect(2.6,2.6)
        ink.append((w if i==2 else w.rect(2.1,2.1)).extrude(.02).val())
    return [('Black silicone',body),('case',label),('nickel',can)]+[('gold',p) for p in pins]+wires,[('ivory',t) for t in ink]

def board(k,old):
    """Laminate from the drilled envelope, plus every body that is large enough to see."""
    key,_,z0,z1=BOARDS[k]
    b=old.BoundingBox()
    slab=old.intersect(box((b.xmin-1,b.ymin-1,z0),(b.xmax+1,b.ymax+1,z1)))
    parts=[]
    for kind,name,lo,hi,*fill in json.loads((Path(__file__).parent/'boards.json').read_text())[key]:
        lo,hi=np.array(lo),np.array(hi)
        # Seat mounted bodies slightly into the laminate, as solder does.
        if z1-.01<=lo[2]<z1+.3:lo[2]=z1-.05
        if z0-.3<hi[2]<=z0+.01:hi[2]=z0+.05
        e,c=hi-lo,(lo+hi)/2
        if kind=='box':parts.append(box(lo,hi))
        elif kind=='diamond':parts.append(box(c-e*[.3536,.3536,.5],c+e*[.3536,.3536,.5]).rotate(V(*c),V(*(c+[0,0,1])),45))
        else:
            a=[abs(e[(i+1)%3]-e[(i+2)%3]) for i in range(3)].index(min(abs(e[(i+1)%3]-e[(i+2)%3]) for i in range(3)))
            p=c.copy();p[a]=lo[a];r=e[(a+1)%3]/2
            t=tube(p,np.eye(3)[a],e[a],r)
            if kind=='ring':t=t.cut(tube(p,np.eye(3)[a],e[a],r*(1-fill[0]*4/np.pi)**.5))
            parts.append(t)
    whole=slab.fuse(*parts)
    solids=sorted(whole.Solids(),key=lambda q:-q.Volume())
    # Bodies stacked on a component without touching it are dropped from the solid.
    assert sum(q.Volume() for q in solids[1:])<.02*solids[0].Volume(),[(round(q.Volume(),2),q.Center().toTuple()) for q in solids[1:]]
    return solids[0]

def layers(k):
    if k.startswith('ESC_'):return esc(1 if k.endswith('L') else -1)
    return dict(zip((PACK,'UBEC_Hobbywing_5A'),(pack_layers,ubec)))[k]()

def solid(k,old=None):
    if k in BOARDS:return board(k,old)
    return union([b for _,b in layers(k)[0]])

def write_layers(path):
    """Triangles, one material index per face, for install_modules.py inside Blender."""
    data={}
    def add(obj,rows):
        names=[];vv=[];ff=[];mm=[];n=0
        for m,b in rows:
            v,f=b.tessellate(.03,.12)
            v=np.array([p.toTuple() for p in v]);f=np.array(f)
            t=tm.Trimesh(v,f,process=False);t.merge_vertices(digits_vertex=5)
            t.update_faces(t.unique_faces()&t.nondegenerate_faces(height=1e-7));t.remove_unreferenced_vertices()
            if m not in names:names.append(m)
            vv.append(t.vertices);ff.append(t.faces+n);mm.append(np.full(len(t.faces),names.index(m)));n+=len(t.vertices)
        for key,a in dict(v=np.vstack(vv).astype('f4'),f=np.vstack(ff).astype('i4'),m=np.concatenate(mm).astype('i4'),s=np.array(names)).items():data[obj+'|'+key]=a
    for k,obj in SCENE.items():
        a,b=layers(k)
        add(obj,a+b)
    add('silver jacket',pack_label())
    add('hazard stripe',pack_exits())
    np.savez(path,**data)

if __name__=='__main__':write_layers(TMP/'modules.npz')
