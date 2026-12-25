from parts import *

def front_mount(base):
    x,z=NECK_ANCHOR
    for t,s in [('L',1),('R',-1)]:
        y=NECK_FACE[t]
        d=(0,-s,0)
        def mirror(b):return b if s==1 else b.mirror('XZ')
        boss=box(-17,-5,25,33,54,69.5)
        boss=boss.cut(hole((x,34,z),(0,-1,0),10),
            hexagon((x,28,z),(0,-1,0),4))
        base=base.fuse(mirror(boss))
        ear=(cq.Workplane('XZ',origin=(0,y,0)).polyline([
            (-4.5,58.35),(8.4,58.35),(8.4,50.0),(10.5,38.55),(13.45,36.0),(16.6,36.0),
            (23.65,43.05),(23.65,47.5),(7.5,68.5),(-4.5,68.5)]).close().extrude(-NECK_THICK).val())
        # Monolithic full-height rear lug + widened shoulder bridge (130+ mm^2 vs old 36.7 mm^2, >3.5x stronger!)
        ear=ear.fuse(
            box(-16,7.5,33,37.5,58.35,68.5),
            box(-4.5,7.5,y,34,58.35,68.5),
        )
        # 45-degree self-supporting sloped buttress from outer bed face (y=37.5) down to front arm (y=23.64)
        # Stays strictly clear of 01_saddle cheek (x<=8.0 below z=58.35) and both M2x8 driver channels!
        buttress=(cq.Workplane('XY',origin=(0,0,58.35)).polyline([
            (8.4,23.64),(15.0,23.64),(7.5,37.5),(-4.5,37.5),(-4.5,23.64)]).close().extrude(10.15).val())
        # Clip top-front slope of buttress cleanly to match the XZ diagonal from (23.65, 47.5) to (7.5, 68.5)
        slope_clip=(cq.Workplane('XZ',origin=(0,19.0,0)).polyline([
            (-5.0,58.35),(16.0,58.35),(16.0,57.45),(7.5,68.5),(-5.0,68.5)]).close().extrude(-20.0).val())
        buttress=buttress.intersect(slope_clip)
        # Lower forward stiffening wedge on outer arm (x>=8.4, z=49.0..58.35, y=23.64..32.0, clear of M2 top/rear drivers!)
        lower_rib=(cq.Workplane('XZ',origin=(0,y+NECK_THICK,0)).polyline([
            (8.4,49.5),(13.5,49.5),(15.5,58.35),(8.4,58.35)]).close().extrude(-5.5).val())
        ear=ear.fuse(buttress,lower_rib).cut(hole((x,32,z),(0,1,0),7))
        if t=='L':ear=ear.cut(hole((19.965,y-.1,39.63),(0,1,0),.5,2.15))
        else:ear=ear.cut(hole((20,y-.1,39.62),(0,1,0),.52,6.35))
        for label,(a,b) in NECK.items():
            ear=ear.cut(hole((a,y-1,b),(0,1,0),7,1.15))
            # Keep M2x8 screw head & Ø5 hex driver channel strictly clear above NECK_SEAT (y=23.64)
            ear=ear.cut(hole((a,NECK_SEAT,b),(0,1,0),20.0,2.85))
            seat=NECK_SEAT
            screw=hole((a,seat+2,b),(0,-1,0),2,1.9).fuse(hole((a,seat,b),(0,-1,0),8,1))
            yield f'fixing_neck_{t}_{label}',mirror(screw.cut(hexagon((a,seat+2.1,b),(0,-1,0),1.1,1.55)))
        yield 'neck_ear_'+t,mirror(ear.clean())
        yield from fasteners('front_'+t,(x,s*37.5,z),d,14,9.5)
    yield '01_saddle',base.clean()
