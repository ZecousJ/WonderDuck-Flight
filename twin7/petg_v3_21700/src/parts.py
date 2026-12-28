from source import *
from link import block,cylinder,along
from dimensions import *

def box(x0,x1,y0,y1,z0,z1):
    return cq.Solid.makeBox(x1-x0,y1-y0,z1-z0,(x0,y0,z0))

def beam():
    b=read('02_short_beam')
    seat=box(-68.25,0,-51,51,40,75)
    center=b.intersect(seat)
    x,y,*_=ANCHORS[0]
    for s in (-1,1):
        center=center.fuse(cylinder(x,s*34,55.5,1.9,4)).cut(cylinder(x,s*y,55,1.68,6))
    outer=b.cut(seat).translate((DX,0,0))
    web=box(-68.25+DX,-68.25,-51,51,55.5,60)
    wall=box(CX+5,CX+8.45,-51,51,53,65.4)
    core=center.fuse(web,wall,outer).clean()
    core=core.fuse(box(-97.95,-81.05,-54.75,54.75,51.15,67.65),
                   box(-96.5,-82.5,-71.25,71.25,51.15,54.25))
    core=core.fuse(box(-68.25,-65.05,-46,46,54,56))
    for sign in (-1,1):
        notch=box(-65.05,-63,30,35.5,55,58.2)
        core=core.cut(notch if sign>0 else notch.mirror('XZ'))
        land=box(-68.25,-58.5,44,46.8,53,60)
        core=core.fuse(land if sign>0 else land.mirror("XZ"))
    # Terminate on the full wall, before the rounded end of the stock collar.
    core=core.cut(box(-102,-79,79.5,82,48,70),box(-102,-79,-82,-79.5,48,70))
    for sign in (-1,1):
        roof=box(-65.05,-40.47,27.8,35.5,58.2,61.1)
        core=core.fuse(roof if sign>0 else roof.mirror('XZ'))
        core=clamp(core,sign*63)
        core=core.fuse(box(CX-7,CX+7,*sorted([sign*70,sign*77]),51.15,54.25))
    for s in (-1,1):
        core=core.cut(box(-24.523,-16.4,*sorted([s*45.65,s*47]),51.9,54))
        core=core.fuse(box(-40.52,-37.22,*sorted([s*62.85,s*65.4]),56,59.5))
    for s in (-1,1):
        core=core.fuse(box(-70,-67.5,*sorted([s*13,s*21]),60,65.4))
        core=core.fuse(box(X-14,X+14,*sorted([s*78.4,s*79.3]),53,56))
    for y in [-32,32]:core=core.cut(cylinder(-50.5,y,55,1.5,3.6))
    return sleeve(core,-79.5,79.5,(-1,1))

def sleeve(body,low,high,entrances):
    for y in [low if s==-1 else high for s in entrances]:
        body=body.fuse(box(CX-8.45,CX+8.45,max(low,y-2.6),min(high,y+2.6),51.15,67.65))
    cutters=[box(CX-5.15,CX+5.15,low,high,54.25,64.55)]
    for x in (CX-5.15,CX+5.15):
        for z in (54.25,64.55):
            cutters.append(hole((x,low,z),(0,1,0),high-low,.35))
    for sign in entrances:
        y=low if sign<0 else high
        cutters.append(cq.Workplane('XZ',origin=(CX,y,59.4)).rect(11.5,11.5)
                       .workplane(offset=.6*sign).rect(10.3,10.3).loft().val())
    for tool in cutters:body=body.cut(tool)
    return body.clean()

def clamp(body,y):
    body=body.fuse(box(CX-16.2,CX+16.2,y-7.9,y+7.9,53,63.65))
    for x in BOLTS:
        nut=hexagon((x,y,49),(0,0,1),6.75).rotate((x,y,0),(x,y,1),90)
        body=body.cut(nut,cylinder(x,y,51,1.68,15))
    return body

def outboard(t,s):
    def moved(k):return read(k).translate((DX,0,0))
    def side(b):return b if s==1 else b.mirror('XZ')
    arm=side(moved('04_arm_esc_'+t))
    for face in arm.Faces():
        if face.geomType()!='PLANE' or face.Area()<400:continue
        x=face.Center().x
        if min(abs(x+69.2),abs(x+32.8))<.001:
            arm=arm.fuse(cq.Solid.extrudeLinear(face.outerWire(),face.innerWires(),face.normalAt()*.15))
    # Carrier suffixes follow the servo, opposite the arm naming convention.
    for i in range(2):
        key=f"carrier_{'R' if s>0 else 'L'}_{i}"
        x=moved('nut_'+key).BoundingBox().center.x
        arm=arm.fuse(box(x-5.4,x+5.4,141.17,149.0,71.8,82.2))
        seat=143.77
        pocket=hexagon((x,seat,77),(0,1,0),2.63).rotate((x,0,77),(x,1,77),90)
        arm=arm.cut(hole((x,141,77),(0,1,0),10 if x>X else 7.25,1.67),pocket,
                    box(x-2.9,x+2.9,seat,146.4,77,84))
        for name,b in fasteners(key,(x,135.77,77),(0,1,0),12,8.0):
            yield name,side(b.rotate((x,0,77),(x,1,77),90))
        yield f'ear_bolt{i}_{t}',next(fasteners('ear',(X+14*(2*i-1),210*s,77.5),(0,0,-1),18,14.5))[1]
    arm=arm.cut(box(-102,-79,81,83,48,70))
    for x in (X-10.5,X+10.5):
        foot=box(x-5.42,x+5.42,68.5,81,56,64.3)
        socket=hexagon((x,75,58.4),(0,0,1),8).rotate((x,75,0),(x,75,1),90)
        arm=arm.fuse(foot).cut(cylinder(x,75,55,1.68,10),socket)
    arm=arm.fuse(box(-83,-74,102.25,105,63.65,67.7),box(-83,-74,83,85.75,63.65,67.7))
    # The flange is loaded from inside the loose ear. The fixed arm closes
    # that path when the ear drops into its seat.
    arm=arm.fuse(box(X-4.75,X+4.75,202.2,204.7,64,90.85))
    arm=arm.fuse(along(X,164.9,Z,8,2.65).cut(along(X,164.8,Z,2.4,3),along(X,164.8,Z,4.59,.15)))
    arm=arm.fuse(box(CX-7,CX+7,164.2,166.85,52,66))
    for cy in CLAMPS[1:]:arm=clamp(arm,cy)
    for z in (77.,92.):
        comb=box(-86.5,-60.8,148,157.75,z,z+4)
        arm=arm.fuse(comb.cut(along(X,147,Z,11.3,13)))
        for x in (-81.2,-73.5,-65.8):
            arm=arm.cut(cylinder(x,154,z-1,2.89,6),box(x-2.59,x+2.59,154.5,158,z-1,z+5))
    for i,cy in enumerate(CLAMPS):
        cap=block(CX,cy,64.25,30,15.4,5,2)
        for j,x in enumerate(BOLTS):
            cap=cap.cut(cylinder(x,cy,64,1.68,6))
            for key,b in fasteners('clamp',(x,cy,69.25),(0,0,-1),18,13.5):
                kind='bolt' if key.startswith('fixing') else 'nut'
                yield f'clamp_{kind}{i}{j}_{t}',side(b.rotate((x,cy,0),(x,cy,1),90))
        yield f'cap{i}_{t}',side(cap)
    yield '04_arm_esc_'+t,side(sleeve(arm,83,164.2,(-1,)))
    ear=side(moved('04d_outer_ear_'+t))
    def seat(y,r,h):return hole((X,y,Z),(0,1,0),h,r)
    ear=ear.fuse(seat(204.9,6,7.95)).cut(seat(203,5.3,3.05),
        seat(206,4.59,3),seat(209,4.1,1.2),seat(209,3.25,4))
    ear=ear.cut(box(X-5.1,X+5.1,202,205.05,70,92.1))
    yield '04d_outer_ear_'+t,side(ear.clean())
    yield 'bearing_outboard_'+t,moved('bearing_outboard_'+t).mirror('XZ',(0,207*s,0))


def hole(p,d,l,r=1.68):
    return cq.Solid.makeCylinder(r,l,p,d)

def hexagon(p,d,h,af=5.8):
    xdir=(0,1,0) if d[0] else (1,0,0)
    return cq.Workplane(cq.Plane(origin=p,xDir=xdir,normal=d)).polygon(6,af/math.cos(math.pi/6)).extrude(h).val()

def screw(p,d,length,flat=False):
    def at(h):return tuple(np.array(p)+h*np.array(d))
    if flat:
        head=cq.Solid.makeCone(3,1.5,1.5,p,d)
        shaft=hole(at(1.5),d,length-1.5,1.5)
    else:
        head=hole(at(-3),d,3,2.75)
        shaft=hole(p,d,length,1.5)
    socket=-.1 if flat else -3.1
    return head.fuse(shaft).cut(hexagon(at(socket),d,1.25 if flat else 1.65,2.05 if flat else 2.55))

def fasteners(key,p,d,length,seat,flat=False):
    def at(h):return tuple(np.array(p)+h*np.array(d))
    yield 'fixing_'+key,screw(p,d,length,flat)
    yield 'nut_'+key,hexagon(at(seat),d,2.4,5.5).cut(hole(at(seat-.1),d,2.6,1.52))

def xz(x,z,w,h,y,depth,r):
    return cq.Workplane('XZ',origin=(x,y,z)).rect(w,h).extrude(-depth).edges('|Y').fillet(r).val()

def saddle():
    b=read('01_saddle_base')
    # The inner quarter-circle follows the R5.2 transition on the OEM shell.
    cheek=(cq.Workplane('YZ',origin=(-33,0,0)).moveTo(21,49.57).lineTo(28.2,49.57)
        .radiusArc((34.17,43.6),5.97).lineTo(34.17,40.8).lineTo(40.5,40.8)
        .lineTo(40.5,52).lineTo(21,52).close().extrude(20).val())
    rail=block(-13,37.335,40.8,40,6.33,12,2)
    cheek=cheek.fuse(rail,block(-4,33,49.8,24,24,5.7,4),
        block(-2,33,54,18,24,4,4)).cut(xz(-16,44.5,16.5,2.6,32,10,1.2))
    tongue=(cq.Workplane('XZ').polyline([(-53,48.6),(-52,48.6),(-49,49.55),
        (-44,49.55),(-44,51),(-53,51)]).close().extrude(24.4,both=True).val())
    b=b.fuse(tongue,cheek,cheek.mirror('XZ')).cut(block(-5,0,49,15,33,8,3))
    b=b.fuse(box(-52,-46,-25,25,50.12,50.55))
    x,y,_,_,z=ANCHORS[0]
    for s in (-1,1):
        b=b.fuse(block(x,s*y,46.8,12,11,4.2,1.8))
        b=b.cut(cylinder(x,s*y,46,1.68,11),hexagon((x,s*y,46),(0,0,1),z-46))
        b=b.cut(box(-56,-44,*sorted([s*35.3,s*45]),55.95,58),box(-56,-44,*sorted([s*27.8,s*36.1]),54.9,58))
        b=b.fuse(box(-56,-44.6,*sorted([s*35.3,s*36.1]),53,55.5))
    return b.clean()

def reinforced_bridge():
    bridge=read('11_frame_bridge')
    keel=(cq.Workplane('XZ').polyline([(-66,-31),(-61,-31),(-61,-37.65),
        (-37,-37.65),(-37,-46),(-60,-52),(-66,-52)]).close().extrude(11,both=True).val())
    bridge=bridge.fuse(keel,box(-66.6,-60,-19,19,-38,28))
    # Taper the underside into the bottom screw seat between the hips.
    profile=(cq.Workplane('XZ').polyline([(-70,-47),(-57,-47),(-49,-41.7),(-40,-41.7),(-36,-43.85),(-26,-43.85),
        (-26,-30),(-70,-30)]).close().extrude(22,both=True).edges('|Y').fillet(1.5).val())
    plan=(cq.Workplane('XY',origin=(0,0,-60)).polyline([(-70,-20),(-60,-20),(-60,-11),
        (-49,-3.55),(-43,-3.55),(-38,-5.7),(-26,-5.7),(-26,5.7),(-38,5.7),(-43,3.55),(-49,3.55),(-60,11),(-60,20),(-70,20)])
        .close().extrude(30).val())
    bridge=bridge.fuse(box(-50,-26.97,-6,6,-45,-37.65).cut(cylinder(-32.67,-.02,-46,3.1,4.5),cylinder(-32.67,-.02,-42,1.7,6)))
    bridge=bridge.cut(box(-70,-26,-21,21,-55,-37.65).cut(profile.intersect(plan)))
    bridge=bridge.fuse(box(-57,-37,-3.5,3.5,-40,-36.2))
    for y in (-22.62,22.61):
        s=np.sign(y)
        rib=(cq.Workplane('XZ',origin=(0,47.5*s,0)).polyline([(-66.6,28),(-66.6,51),
            (-57,51),(-53.8,48),(-53.8,43),(-61,28)]).close().extrude(8*s)
            .edges('|Y').fillet(1.8).val())
        bridge=bridge.fuse(rib,box(-61,-60,*sorted([s*25,s*29]),32,37.5),
            box(-54,-46,*sorted([s*35.25,s*37.65]),48.2,52.5),
            box(-51.8,-48.2,*sorted([s*45.3,s*45.9]),48.2,53),
            box(-60.45,-59.8,*sorted([s*36.2,s*39.5]),49,52.7)).cut(hole((-69,y,34.85),(1,0,0),27.15,3.1))
        blend=(cq.Workplane('YZ',origin=(-66.6,0,0)).moveTo(17,16).lineTo(19,16)
               .radiusArc((28,25),9).lineTo(28,30).lineTo(17,30).close().extrude(6.6).val())
        bridge=bridge.fuse(blend if s>0 else blend.mirror('XZ'))
    bridge=bridge.cut(box(-68.2,-55,35.5,39.5,52.7,53.01),box(-68.2,-55,-39.5,-35.5,52.7,53.01))
    bridge=bridge.cut(box(-60,-37,-12,12,-37.65,-37.34).cut(box(-60,-37,-3.5,3.5,-38,-37)))
    for f in bridge.Faces():
        if f.geomType()=='PLANE' and abs(f.Center().z-55)<1e-5:
            bridge=bridge.fuse(cq.Solid.extrudeLinear(f.outerWire(),f.innerWires(),cq.Vector(0,0,.16)))
    bridge=bridge.cut(box(-37,-26,-7,7,-37.65,-37.35).cut(plan))
    for cy in (22.61,-22.62):
        sign=np.sign(cy)
        bridge=bridge.fuse(box(-60,-38.65,*sorted([19.84*sign,26.9*sign]),24.8,38.65),
                           hole((-41.85,cy,34.85),(1,0,0),6.57,4.2))
        bridge=bridge.cut(hole((-68,cy,34.85),(1,0,0),26.15,3.1),
                          hole((-42,cy,34.85),(1,0,0),8,1.65),
                          box(-60,-41.85,*sorted([19.5*sign,27.1*sign]),31.7,40))
    # Straight insertion between the metal tray and the two shell returns.
    return bridge.cut(box(-60,-34,-19.84,19.84,23.5,40),
                      box(-60,-34,26.9,33,23.5,40),box(-60,-34,-33,-26.9,23.5,40),
                      box(-60,-34,-30,30,38.1,40)).clean()

def bay():
    bridge=reinforced_bridge()
    shelf=box(-119,-71,-44.5,44.5,-36,-32)
    shelf=shelf.fuse(box(-71,-67.6,-44.5,44.5,-36,23),box(-68,-66.6,-18,18,-30,22),
                     box(-96,-75,-13,13,-37,-36))
    for y in [-25,25]:
        shelf=shelf.cut(block(-96,y,-38,30,15,8,4))
    for y in [-11,11]:
        for z in (-18,13):
            d=(1,0,0)
            p=(-71,y,z)
            cut=hole(p,d,12)
            shelf=shelf.cut(cut,cq.Solid.makeCone(3.2,1.68,1.52,p,d))
            lead=(cq.Workplane('YZ',origin=(-60.5,y,z)).polygon(6,5.8/math.cos(math.pi/6))
                  .workplane(offset=.8).polygon(6,7.4/math.cos(math.pi/6)).loft().val())
            bridge=bridge.cut(cut,hexagon((-64.0,y,z),d,5),lead)
            yield from fasteners(f'bay_{y}_{z}',p,d,10,7.0,True)
    bridge=bridge.clean().Solids()[0]
    rim=[e for e in bridge.Edges() if e.geomType()=='CIRCLE' and abs(e.radius()-1.7)<.001 and abs(e.Center().z+41.5)<.01]
    bridge=bridge.fillet(.55,rim)
    for s in (-1,1):
        channel=box(-57.4,-41.85,*sorted([s*19.3,s*27.1]),29.1,35)
        bend=[e for e in channel.Edges() if e.Center().x>-42 and e.Center().z<29.11]
        bridge=bridge.cut(channel.fillet(2.5,bend))
    yield '11_frame_bridge',bridge.clean()
    lid=block(-98,0,38.5,41,98,3,3)
    for y in [-15,15]:
        lid=lid.cut(block(-98,y,37,27,21,6,4))
    rear=box(-126,-122,-49,49,-29,36)
    for y in (-21,21):
        for z in (-15,21):
            rear=rear.cut(block(-124,y,z-11,9,32,22))
    rear=rear.fuse(box(-122,-121,-38,38,-3,9))
    strap=box(-121,-119.5,-46,46,-6,9)
    for side,s in [('L',1),('R',-1)]:
        def mirror(b):return b if s==1 else b.mirror('XZ')
        rail=box(-119,-71,40.5,44.5,-32,38.5)
        rail=rail.cut(xz(-94,4,27,29,39,8,4))
        # Reuse the OEM relief and the two upper hanger seats.
        ear=read('03_battery_shelf').intersect(box(-78,-44,27,39.4,42,54))
        rail=rail.fuse(ear.cut(box(-60.5,-45,35.2,36.4,48.2,53)),box(-76,-69,28,44.5,42.5,49.5),box(-77,-70,40.5,44.5,32,47))
        for x in (-85,-111):
            rail=rail.fuse(box(x-5.7,x+5.7,40.2,49.0,30,38.5),box(x-5.7,x+5.7,40.2,41,27,31))
            rail=rail.cut(cylinder(x,45,27,1.68,14),hexagon((x,45,29),(0,0,1),4),box(x-3.4,x+3.4,45,51,29,33))
            lid=lid.cut(cylinder(x,s*45,38,1.68,6))
            yield from fasteners(f'battery_cap_{side}_{-x}',(x,s*45,41.5),(0,0,-1),12,8.5)
        # Rear-access screws and transverse strap loops.
        rail=rail.fuse(box(-122,-107.8,40.5,49,11,24),box(-119,-109,40.5,49,-12,11))
        rail=rail.cut(hole((-123,45,18),(1,0,0),17),
            hexagon((-113,45,18),(1,0,0),2.6),box(-113,-110.4,45,51,15.1,20.9),box(-116,-113,39,51,-6.5,9.5))
        rear=rear.cut(hole((-127,s*45,18),(1,0,0),6))
        strap=strap.fuse(mirror(box(-121,-113.5,49,50.5,-6,9).fuse(box(-115,-113.5,41,50,-6,9),box(-121,-119.5,45,50,-6,9))))
        yield from fasteners('rear_shell_'+str(s),(-126,s*45,18),(1,0,0),16,13)
        skid=xz(-124,-2,104,68,71,5,6).cut(xz(-127,0,85,49,70,7,6))
        skid=skid.fuse(xz(-98,-21,44,13,71,5,3))
        for x in (-84,-111):
            rail=rail.fuse(box(x-5,x+5,44.5,71,-26,-16))
            rail=rail.cut(along(x,39,-21,1.68,34),hexagon((x,40,-21),(0,1,0),4))
            skid=skid.cut(along(x,70,-21,1.68,9))
            yield from fasteners(f'skid_{side}_{-x}',(x,s*76,-21),(0,-s,0),35,32)
        yield 'skid_rear_'+side,mirror(skid.clean())
        shelf=shelf.fuse(mirror(rail))
    yield 'battery_rear_strap',strap.clean()
    yield '10_battery_cowl',lid.clean()
    yield '13_rear_shell',rear.clean()
    yield PACK,block(-94,0,-32,46,76,68,2,1)
    shelf=shelf.fuse(box(-77.35,-75.3,-10,10,-40,-36),
                     box(-100,-93,-13,13,-37,-36))
    for sign in (-1,1):
        rail=box(-100,-75.6,11.05,13.25,-41.35,-36).fuse(
            box(FLOW_PLUG[1] if sign>0 else -94,-75.6,8.7,13.25,-41.35,-38.9))
        rail=rail.cut(box(-97,-94,8,14,-39.35,-38.15))
        # The SH plug enters from +Y after the bare board is home. A 1 mm rail still locates the board.
        if sign>0:rail=rail.cut(box(*FLOW_PLUG,8,14,-42,-38))
        shelf=shelf.fuse(rail if sign>0 else rail.mirror('XZ'))
    yield 'MTF_strap',box(-96.75,-94.25,-14.15,14.15,-42.25,-38.35).cut(
        box(-97,-94,-13.35,13.35,-41.45,-39.15))
    mount=box(-118,-72,50,66,10,13).fuse(box(-115,-110,44,52,10,13),box(-80,-74,44,52,10,13))
    for s in (-1,1):
        x=-95+s*13
        tie=box(x-1.25,x+1.25,49.2,66.8,9.2,30.8).cut(box(x-2,x+2,50,66,10,30))
        yield 'UBEC_tie_'+str(s),tie
    yield 'UBEC_Hobbywing_5A',box(-120,-70,52,62,13,30)
    shelf=shelf.fuse(mount)
    bar=box(-131.8,-123.2,-74,-69.6,-14,19)
    for i,h in enumerate((-12,12)):
        tray=box(-124.5,-74,-69.6,-49.5,h-2,h)
        tray=tray.fuse(box(-81,-74,-52,-44,h-2,h),
                       box(-112.8,-109.2,-50.4,-48.5,h-2,h+5),
                       box(-112.8,-85,-50.4,-48.6,h,h+5),
                       box(-112.8,-85,-51.4,-48.6,h-2,h))
        if i:
            for x in (WAGO['B'][0],WAGO['A'][0]):
                tray=tray.cut(box(x-9.2,x+9.2,-62.1,-51.4,h-3,h+1))
            tray=tray.cut(box(-113.2,-110.4,-51,-48,15.1,21))
        # C channels capture both top shoulders. The central web is shared.
        for a,b,left,right in [(-124.5,-122.65,0,1),(-103.35,-101.45,1,1),(-82.15,-80.3,1,0)]:
            tray=tray.fuse(box(a,b,-69.6,-51,h,h+8.6),
                           box(a-.65*left,b+.65*right,-68,-52,h+8.6,h+10.55))
        boss=box(-132.35,-122.65,-69.6,-62,h-2.5,h+7.5)
        x,z=WAGO_POST_X,h+2.5
        d=(0,1,0)
        bore=hole((x,-75,z),d,14)
        pocket=hexagon((x,-65,z),d,16,6.0)
        shelf=shelf.fuse(tray,boss).cut(bore,pocket)
        bar=bar.fuse(box(-131.8,-89,-74,-69.6,h-2,h+1.45)).cut(bore)
        yield from fasteners(f'wago_{i}',(x,-74,z),d,12,9)
    bar=bar.fuse(box(-104.25,-101.75,-74,-69.6,-12,12))
    yield 'wago_retainer',bar.clean()
    yield '03_battery_shelf',shelf.clean()
    for label,(x,h) in WAGO.items():
        shell=box(x-9.35,x+9.35,-69.3,-50.7,h,h+8.3)
        for u in (x-5.75,x,x+5.75):
            shell=shell.fuse(box(u-2.58,u+2.58,-68.15,-52.45,h+7.22,h+8.78))
            shell=shell.cut(hole((u,-70,h+3.84),(0,1,0),10,1.86))
        yield 'WAGO_221_413_'+label,shell.clean()


MOTOR_SEAT=146.2

def motor_holes():
    return [(x,Y+y) for x in (-MOTOR_BOLT,MOTOR_BOLT) for y in (-MOTOR_BOLT,MOTOR_BOLT)]

def motor(t):
    # The stock model has its threads on a 19 mm square. Plug them and drill the real circle.
    s=1 if t=='L' else -1
    b=read('motor_'+t).translate((DX,0,0))
    for x in (-9.5,9.5):
        for y in (-9.5,9.5):b=b.fuse(cylinder(X+x,s*(Y+y),MOUNT,1.5,4.3))
    for x,y in motor_holes():b=b.cut(cylinder(X+x,s*y,MOUNT-1,1.5,5.3))
    return b.clean()

def motor_support():
    from route import PITCH
    plate=block(0,Y,145.8,34.8,33.6,4.7,6,.65)
    stem=block(0,188,94,20,26,53,4,2.4)
    # The motor screws sit over the hub, so their heads stand in side bays open to +X and -X.
    # A central web and three cross ribs carry the plate; a ball-end driver leans in from outside.
    web,bay=3.4,3.3
    for sx in (-1,1):
        for y0,y1 in ((Y-MOTOR_BOLT-bay,Y-MOTOR_BOLT+bay),(Y+MOTOR_BOLT-bay,206)):
            pocket=box(*sorted([sx*web,sx*24]),y0,y1,109,MOTOR_SEAT)
            inner=[e for e in pocket.Edges() if abs(abs(e.Center().x)-web)<1e-6 and e.Center().z<MOTOR_SEAT-1 and
                   (e.Center().z<110 or e.Center().y<205)]
            stem=stem.cut(pocket.fillet(1.2,inner))
    hub=along(0,174,Z,11,28)
    b=stem.fuse(hub,plate,block(0,188,93,22,26,13,3,2)).clean()
    haunch=cq.Workplane("XZ",origin=(0,Y+MOTOR_BOLT-bay,0)).moveTo(9,140).lineTo(10,140).threePointArc((11.699,144.101),(15.8,145.8)).lineTo(15.8,147).lineTo(9,147).close().extrude(2*(MOTOR_BOLT-bay)).val()
    b=b.fuse(haunch,haunch.mirror("YZ"))
    guide=(cq.Workplane('YZ',origin=(-7.6,0,0)).moveTo(161.45,123.5)
           .lineTo(161.45,146.65).lineTo(163.3,146.65).radiusArc((170.45,153.8),7.15)
           .lineTo(170.45,149.8).lineTo(177,149.8).lineTo(177,123.5)
           .close().extrude(15.2).val())
    for x in (-PITCH,0,PITCH):
        guide=guide.cut(cylinder(x,161.45,123,1.85,25))
    for z in (127.25,140):
        guide=guide.cut(block(0,166.5,z-1.6,20,1.65,3.2))
    b=b.fuse(guide)
    cuts=[along(0,173,Z,2.06,31),cylinder(0,Y,146.5,4.25,5)]
    for y in LOCKS:
        cuts.extend([cq.Solid.makeCylinder(1.65,13,(0,y,Z),(1,0,0)),hexagon((7.05,y,Z),(1,0,0),6)])
    for x,y in motor_holes():
        cuts.extend([cylinder(x,y,140,1.7,12),cylinder(x,y,112,3.18,MOTOR_SEAT-112)])
    return b.cut(*cuts).clean().translate((X,0,0))

def shoe(t,s):
    def side(b):return b if s==1 else b.mirror('XZ')
    b=motor_support()
    for i,(x,y) in enumerate(motor_holes()):
        yield f'T7_mount_{t}{i}',side(screw((X+x,y,MOTOR_SEAT),(0,0,1),10))
    yield '05_shoe_'+t,side(b.clean())

def shorten(b):
    """Remove a prismatic slice of the front posts, keeping their arched tops."""
    top=POD_CUT+POD_DROP
    foot=b.intersect(box(-200,100,-200,200,0,POD_CUT))
    head=b.intersect(box(-200,100,-200,200,top,200)).translate((0,0,-POD_DROP))
    out=foot.fuse(head).clean()
    assert out.isValid() and len(out.Solids())==1
    return out

def lower_lid(lid):
    """Lower the frame ahead of LID_BREAK. The rear roof and all fixings stay in place."""
    x0,x1=LID_BREAK,-24.
    def column(z,a,b,lo,hi):
        """Extrude the plan section at z between lo and hi."""
        cut=lid.intersect(box(a,b,-60,60,z,z+.1))
        faces=[f for f in cut.Faces() if f.geomType()=='PLANE' and f.normalAt().z<-.99 and abs(f.Center().z-z)<1e-6]
        solids=[cq.Solid.extrudeLinear(f.outerWire(),f.innerWires(),cq.Vector(0,0,hi-lo)).translate((0,0,lo-z)) for f in faces]
        return solids[0].fuse(*solids[1:]) if len(solids)>1 else solids[0]
    def profile(points):
        return cq.Workplane('XZ',origin=(0,60,0)).polyline(points).close().extrude(120).val()
    front=90.8-POD_DROP
    roofline=[(x0,94.3),(-51.623,LID_MID),(-47.5,LID_MID)]
    rear=lid.intersect(box(-200,x0,-60,60,0,200))
    foot=lid.intersect(box(x0,x1,-60,60,0,83))
    wall=column(87,x0,x1,83,95).intersect(profile([(x0,83),*roofline,(-47.5,front),(x1,front),(x1,83)]))
    roof=column(93,x0,-47.5,80,95).intersect(profile([*roofline,(-47.5,LID_MID-2.5),(-51.623,LID_MID-2.5),(x0,91.8)]))
    lip=column(89.5,-50,-47.5,LID_LIP,LID_MID)
    frame=column(89.5,-47.5,x1,front-2.5,front)
    lid=rear.fuse(foot,wall,roof,lip,frame)
    # Close the shortened louvres and their slots.
    for s in (-1,1):
        y=sorted([s*15,s*23])
        lid=lid.fuse(box(x0-1.8,x0,*y,91.8,96.8))
        lid=lid.fuse(box(x0,-51.7,*sorted([s*17.2,s*20.8]),80,95).intersect(profile([*roofline,(-47.5,LID_MID-2.5),(-51.623,LID_MID-2.5),(x0,91.8)])))
    # The regulator lead turns down between the terminal block and the side wall.
    lid=lid.cut(box(-47.5,-37.5,30,40.4,80,95)).clean()
    assert lid.isValid() and len(lid.Solids())==1,(lid.isValid(),len(lid.Solids()))
    return lid

def controller():
    lower=read('07_controller_lower')
    for k in json.loads((TMP/'source.json').read_text()):
        if k.startswith(('nut_fc_','nut_bus_')):
            x,y,z=bounds(read(k)).mean(0)
            fc=k.startswith('nut_fc')
            z0,z1,r,r0=(70,73.5,3.43,1.60) if fc else (69.6,73.6,3.35,1.4)
            collar=cylinder(x,y,68.1,4.85 if fc else 4.9,z0-68.1)
            collar=collar.cut(cylinder(x,y,68,4.35 if fc else 4.15,2.1))
            lower=lower.fuse(collar,cylinder(x,y,z0,r,z1-z0).cut(cylinder(x,y,z0-.1,r0,z1-z0+.2)))
    for k in ('nut_lid_1','nut_lid_-1'):
        x,y,z=bounds(read(k)).mean(0)
        foot=box(x-4,x+4,*sorted([np.sign(y)*39.5,np.sign(y)*42.2]),64.8,65.65)
        lower=lower.fuse(foot)
    relief=(cq.Workplane('XY',origin=(0,0,68.1)).polyline([
        (-67.373,-5.25),(-74,-5.95),(-70.1,-12)]).close().extrude(7.4).val())
    lower=lower.cut(relief)
    yield '07_controller_lower',shorten(lower.clean())
    lid=read('08_controller_lid')
    for s in (-1,1):
        lid=lid.fuse(box(-74.123,-54.123,*sorted([s*17.25,s*23]),94.85,95.3))
    yield '08_controller_lid',lower_lid(lid.clean())

def servo_parts(t):
    def local(name):return read(name+'_L').translate((DX,0,0))
    def side(b):return b.clean() if t=='L' else b.clean().mirror('XZ')
    cover=local('09_servo_cover')
    for x in (X-14.67,X+3.33):
        for z in (87,103):
            cover=cover.cut(box(x-2.7,x+2.7,-111.6,-109,*sorted([95,z+(.9 if z<95 else -.9)])))
    yield '09_servo_cover_'+t,side(cover)
    mount=local('04b_servo_mount')
    mount=mount.cut(box(-69,-43,-136.67,-135,84,89))
    mount=mount.fuse(box(X+8,X+8.8,-140.67,-136.67,89,101))
    for x in (-76.93221083,X+17):
        mount=mount.fuse(hole((x,-141.17,77),(0,1,0),5.4,6.15).cut(hole((x,-142,77),(0,1,0),7,5.85)))
    for x in (X-14.67,X+3.33):
        for z in (87,103):
            mount=mount.cut(box(x-.85,x+.85,-141,-136.67,*sorted([z,95])))
    yield '04b_servo_mount_'+t,side(mount)
    plate=local('06_horn_plate')
    plate=plate.cut(hole((X,-149,95),(0,1,0),7,4.08))
    yield '06_horn_plate_'+t,side(plate)
