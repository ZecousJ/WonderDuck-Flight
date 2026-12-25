"""Combined saddle, square tube and load transfer into the tilt bearing on each side."""
from link import *
from origin import Original

def reinforcement(shape):
    beam=shape
    for lo,hi,reach,tail in [(82.4,103.4,92.,110.),(139.4,164.0,144.,169.)]:
        sleeve=block(-41,(lo+hi)/2,54.35,10.3,hi-lo,10.3,1.48,.56)
        pts=[(-39.,lo+.9),(-30.,lo+.9),(-7.,reach),(-7.,tail),(-14.,tail),(-39.,hi-1.2)]
        brace=cq.Workplane('XY',origin=(0,0,59.68)).polyline(pts).close().extrude(7.14).edges('|Z').fillet(1.8).edges('not |Z').fillet(.62).val()
        brace=brace.cut(cq.Workplane('XY',origin=(-24.,(lo+hi)*.5+2,58)).slot2D(17.2,6.2,18).extrude(12).val())
        beam=beam.fuse(sleeve,brace).clean()
    return beam.cut(block(-41,124,56.35,6.3,99,6.3)).clean()

def beam_tube():
    return block(SPAR_X,0,56.5,6,SPAR_LENGTH,6).cut(block(SPAR_X,0,57.5,4,SPAR_LENGTH+2,4))
def shoulder(a):
    solid=a
    cut=[]
    for s in [1,-1]:
        ear=block(-4,29.35*s,49.9,25.4,18.2,5.6,3.,.8)
        pts=[(-20.3,6.24),(-9.6,6.24),(-9.6,17.7),(-6.2,21),(5.8,21),(8.2,24),(8.2,31.5),(-20.3,31.5)]
        pedestal=(cq.Workplane('XY',origin=(0,.00226,38.)).polyline([(x,s*y) for x,y in pts]).close()
                  .extrude(13.4).edges('|Z').fillet(1.60).edges('not |Z').fillet(.5).val())
        solid=solid.fuse(ear,pedestal)
    for i,x,y,bottom in SEATS.values():
        small=cylinder(x,y,bottom,1.8,30.6-bottom)
        land=cylinder(x,y,30.55,3.8,8.65)
        solid=solid.fuse(small,land)
        cut.extend((cylinder(x,y,bottom-.4,1.15,11),cylinder(x,y,32.1303,2.38,26)))
    return solid.cut(*cut).clean()

def screw(x,y):
    shaft=cylinder(x,y,24.2,1,8)
    head=(cq.Workplane('XY',origin=(x,y,32.1303)).circle(1.8).extrude(1.15).edges('>Z')
         .fillet(.11).faces('>Z').workplane().polygon(6,1.84).cutBlind(-.65).val())
    return shaft.fuse(head).clean()
def export(k,a):
    print(k,len(a.Solids()),a.isValid(),round(a.Volume(),2),flush=True)
    assert len(a.Solids())==1 and a.isValid() and a.Volume()>0,k
    cq.exporters.export(a,str(D/'cad'/(k+'.step')))
    mesh(a,k)
def torso():
    o=Original(os.environ['O'])
    md=[]
    for i,(_,b,ps,tr) in o.nodes.items():
        if b!='trunk_base' or i in BASE_REMOVE:continue
        v,f=o.raw(i)
        u='oem_'+str(i)
        np.savez(TMP/(u+'.npz'),v=v,f=f)
        m={0:'black',1:'yellow',2:'alloy',3:'skirt',4:'coil',5:'ivory',6:'amber',7:'bridge',8:'rim',9:'amber',10:'ivory',11:'black',13:'board',14:'board',18:'board'}.get(ps[0].get('material'),'hub')
        md.append((u,m))
    (TMP/'torso.json').write_text(json.dumps(md))
    for k,(i,x,y,z) in SEATS.items():
        v,f=o.raw(i)
        print(k,((v.max(0)+v.min(0))/2)[:2],flush=True)
        mesh(screw(x,y),'seat_'+k)
    for i in [1956,1965,1958]:
        v,f=o.raw(i);np.savez(TMP/f'stock_{i}.npz',v=v,f=f)
def build():
    torso()
    export('CF328',beam_tube())
    stock=cq.Assembly.load(str(ROOT/'cad/backpack.step'))
    a=next(b.located(loc) for b,n,loc,c in stock if n.endswith('/01_saddle'))
    export('01_shoulder',shoulder(a))
if __name__=='__main__':build()
