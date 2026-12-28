"""Insertion envelopes and mating sections from installed STEP solids, in mm."""
from scipy.spatial import ConvexHull
import math
from parts import OUT, X, Z, CX, CLAMPS, cq, json, np, box, hole, bounds

def overlap(body,tool):
    return round(sum(abs(s.Volume()) for s in body.intersect(tool).Solids()),7)

def sweep_nut(nut,axis,travel):
    # The outer hexagon bounds the entire nut, including the threaded bore.
    v=np.array([u.Center().toTuple() for u in nut.Vertices()])
    v=np.vstack([v,v+travel])
    j,k=(axis+1)%3,(axis+2)%3
    uv=v[:,[j,k]]
    pl=cq.Plane(origin=tuple(np.eye(3)[axis]*v[:,axis].min()),xDir=tuple(np.eye(3)[j]),normal=tuple(np.eye(3)[axis]))
    return cq.Workplane(pl).polyline(uv[ConvexHull(uv).vertices].tolist()).close().extrude(np.ptp(v[:,axis])).val()

def ray(body,p,axis,sign=1,length=15):
    end=np.array(p)+sign*length*np.eye(3)[axis]
    hits=body.intersect(cq.Edge.makeLine(p,end.tolist())).Vertices()
    return sorted(round((v.Center().toTuple()[axis]-p[axis])*sign,5) for v in hits)

def run():
    parts={name.split('/')[-1]:a.located(loc) for a,name,loc,_ in cq.Assembly.load(str(OUT/'cad/T7-PETG-v3-21700.step'))}
    shelf,beam,bridge=[parts[n] for n in ('03_battery_shelf','02_short_beam','11_frame_bridge')]
    nuts={}
    for name,nut in parts.items():
        if not name.startswith('nut_'):continue
        x,y,z=bounds(nut).mean(0)
        s=1 if y>0 else -1
        t='L' if s>0 else 'R'
        if name.startswith('nut_bay_'):body,axis,travel=bridge,0,[40,0,0]
        elif name.startswith('nut_rear_shell_'):body,axis,travel=shelf,0,[0,40*s,0]
        elif name.startswith('nut_wago_'):body,axis,travel=shelf,1,[0,75,0]
        elif name.startswith('nut_carrier_'):body,axis,travel=parts['04_arm_esc_'+t],1,[0,0,40]
        elif name.startswith('nut_battery_cap_'):body,axis,travel=shelf,2,[0,40*s,0]
        else:continue
        item=nuts[name]=dict(from_offset_mm=travel,intersection_mm3=overlap(body,sweep_nut(nut,axis,travel)))
        if 'carrier' in name:
            bolt=parts[name.replace('nut_','fixing_')]
            seat=min(abs(bounds(nut)[:,1]))
            face=max(abs(bounds(parts['04b_servo_mount_'+name.split('_')[2]])[:,1]))
            lands=[ray(body,[x+u,s*(face-.5),z],1,s)[0:2] for u in (-2.25,2.25)]
            item.update(wall_mm=round(min(b-a for a,b in lands),4),seat_to_mount_mm=round(seat-face,4),
                        tail_mm=round(max(abs(bounds(bolt)[:,1]))-max(abs(bounds(nut)[:,1])),4),
                        across_flats_mm=sum(ray(body,[x,y,z],0,d)[0] for d in (-1,1)))
        if 'battery_cap' in name:
            item['bottom_open']=not ray(shelf,[x+2,s*47,31],2,-1,3)
    print('nuts',nuts,flush=True)
    # Rectangular prisms conservatively enclose PCB corners, optics and SH shell.
    sensor=parts['MicoAir_MTF02P']
    profiles=[(-93.6,-77.6,-10.8,10.8,-38.6,-37),(-91.8,-79.6,-8,8,-43.5,-38.6),(-88.6,-82.6,6.9,10.9,-41.6,-37.9)]
    assert sensor.cut(*(box(*p) for p in profiles)).Volume()<1e-6
    optical=dict(travel_mm=50,intersection_mm3=sum(overlap(shelf,box(a-50,*p)) for a,*p in profiles),
        slot_width_mm=sum(ray(shelf,[-79,0,-38],1,d)[0] for d in [-1,1]),
        # Real socket, 0.3 mm wider at both ends than the vendor view, slid in with the bare board.
        socket_mm3=overlap(shelf,box(-139.1,-81.6,8,10.9,-41.6,-38.1)),
        # Plug and lead, entering along -Y with the board seated.
        plug_mm3={k:v for k,v in ((k,overlap(b,box(-91.4,-81.3,10.9,30,-42.2,-38.1))) for k,b in parts.items() if k!='MicoAir_MTF02P') if v},
        forward_stop_mm3=overlap(shelf,sensor.translate((1,0,0))),
        rear_stop_mm3=overlap(parts['MTF_strap'],sensor.translate((-2,0,0))))
    sections={}
    caps={}
    bearings={}
    stops=[]
    motor_fit={}
    hub_fit={}
    entrances={}
    for t,s in [('L',1),('R',-1)]:
        arm=parts['04_arm_esc_'+t]
        motor=parts['motor_'+t]
        for i in range(4):
            name=f'T7_mount_{t}{i}'
            bolt=parts[name]
            x,y,_=bounds(bolt).mean(0)
            seat=max(bounds(f)[1,2] for f in bolt.Faces() if f.geomType()=='CYLINDER' and f.BoundingBox().xlen>5)
            diameter=round(bolt.BoundingBox().xlen,4)
            height=round(seat-bounds(bolt)[0,2],4)
            grip=round(bounds(motor)[0,2]-seat,4)
            length=round(bounds(bolt)[1,2]-seat,4)
            support=parts['05_shoe_'+t]
            guard=parts['Arc_'+t]
            depth=round(length-grip,4)
            plate,top=ray(guard,[x+2.2,y,seat],2)[:2]
            assert top==grip and round(top-plate,4)==2.5
            land=hole((x,y,seat),(0,0,1),plate,diameter/2).cut(hole((x,y,seat),(0,0,1),plate,1.7))
            assert abs(overlap(support,land)-land.Volume())<1e-5,name
            # The head clears the hub sideways: slide in along X below the plate, then lift into the bore.
            out=1 if x>X else -1
            low=seat-length-height-.6  # plate underside is 0.4 mm below the seat
            r=diameter/2
            slide=cq.Solid.makeBox(24,diameter,length+height,(x if out>0 else x-24,y-r,low))
            swept=hole((x,y,low),(0,0,1),seat-low,r).fuse(slide,hole((x,y,seat),(0,0,1),length,1.5))
            a=math.radians(15)
            driver=hole((x,y,seat-1.5),(out*math.sin(a),0,-math.cos(a)),95,2.)
            volume=sum(overlap(body,swept) for body in (support,guard,motor))+overlap(support,driver)
            # Static neighbours with the shoe upright. The bolt itself is excluded.
            blocked=sorted(k for k,b in parts.items() if k!=name and overlap(b,driver)>.001)
            motor_fit[name]=dict(grip_mm=grip,step_length_mm=length,seat_z_mm=round(seat,4),
                head_diameter_mm=diameter,head_height_mm=height,plate_mm=plate,
                bearing_area_mm2=round(land.Volume()/plate,4),guard_mm=round(grip-plate,4),
                insertion_intersection_mm3=volume,motor_depth_mm=depth,driver_tilt_deg=15,driver_diameter_mm=4,driver_hits=blocked)
            assert (diameter,height,length)==(5.5,3,10) and grip==6.8 and plate>=4.1
            assert 3<=depth<=3.3 and volume==0 and not blocked,(name,motor_fit[name])
        # Hub L is on negative Y. Removing the washer moves the bolt toward the servo.
        for i in range(4):
            k=f'{t}_{i}'
            bolt,nut,washer=[parts[p+k] for p in ('fixing_hub_','nut_hub_','washer_hub_')]
            thickness=washer.BoundingBox().ylen
            bare=bolt.translate((0,s*thickness,0))
            neighbours=[parts[p+t] for p in ('06_horn_adapter_','06_horn_plate_','donor_horn_','tilt_servo_')]
            def protrusion(body):return round(max(s*bounds(body)[:,1])-max(s*bounds(nut)[:,1]),4)
            hub_fit[k]=dict(installed_tail_mm=protrusion(bolt),bare_tail_mm=protrusion(bare),
                bare_static_intersection_mm3=sum(overlap(bare,m) for m in neighbours),
                bare_servo_gap_mm=round(bare.distance(neighbours[-1]),4))
        for label,member,y,direction in [('02',beam,79.5,-1),('04',arm,83.,1)]:
            lip=[]
            for axis in (0,2):
                for sign in (-1,1):
                    def profile(inset):
                        return ray(member,[CX,(y+direction*inset)*s,59.4],axis,sign)
                    mouth=profile(.01)
                    depth=round(mouth[0]+.01-profile(.65)[0],4)
                    assert .5<=depth<=.8 and mouth[1]-mouth[0]>=1.6
                    lip.append(dict(chamfer_mm=depth,remaining_mm=round(mouth[1]-mouth[0],4)))
            entrances[label+'_'+t]=lip
        stops.append(ray(arm,[CX,160*s,59.4],1,s)[0]+160)
        for y in (0,12,39,52,63,75,84,94,110,126,153):
            body=beam if y<81 else arm
            p=[CX,s*y,59.4]
            row=sections[str(y*s)]=dict(width_mm=sum(ray(body,p,0,d)[0] for d in [-1,1]))
            down=ray(body,p,2,-1)
            row['floor_z_mm']=round(59.4-down[0],4)
            if y not in CLAMPS:
                up=ray(body,p,2)
                row.update(height_mm=round(down[0]+up[0],5))
                if y<55:row.update(skins_mm=[round(a[1]-a[0],4) for a in (down,up)])
            else:
                name=f'cap{CLAMPS.index(y)}_{t}'
                cap=parts[name]
                gaps=[]
                for dx in [-7,7]:
                    probe=[CX+dx,y*s,64]
                    gaps.append(round(ray(cap,probe,2)[0]+ray(body,probe,2,-1)[0],4))
                caps[name]=dict(wing_gaps_mm=gaps,tube_gap_mm=round(cap.distance(parts['CF328']),5))
        ear=parts['04d_outer_ear_'+t]
        bearing=parts['bearing_outboard_'+t]
        bolt_tails=[]
        for j in range(2):
            bolt,nut=[parts[f'ear_{k}{j}_{t}'] for k in ('bolt','nut')]
            tip=bounds(bolt)[0,2]
            bolt_tails.append(dict(length_mm=round(bounds(bolt)[1,2]-3-tip,4),
                engagement_mm=round(bounds(nut)[1,2]-tip,4),tail_mm=round(bounds(nut)[0,2]-tip,4)))
        def cyl(y,r,h):return hole((X,y*s,Z),(0,s,0),h,r)
        envelope=cyl(190,5.15,16).fuse(cyl(206,4.5,3))
        # The D flat extends over the full shaft length. Slide before fitting set screws.
        pin=parts['pin_'+t]
        start=min(abs(bounds(pin)[:,1]))
        shaft=cyl(start,1.997,130).cut(box(X+1.497,X+4,-290,290,Z-4,Z+4))
        assert pin.cut(shaft).Volume()<1e-5
        path=[arm,ear,bearing,parts['bearing_inboard_'+t],parts['05_shoe_'+t],
              parts['06_horn_adapter_'+('R' if s>0 else 'L')]]
        # Drop into the gap under the motor table before inserting the pin.
        lo,hi=bounds(ear)
        drop=box(*[q for i in range(3) for q in (lo[i],hi[i]+(35 if i==2 else 0))])
        slot=box(X-5.1,X+5.1,*sorted([s*202,s*205.05]),70,92.1)
        assert overlap(ear,slot)==0
        drop=drop.cut(slot)
        # Flange sweeps upward in the slot, clear of the fixed stop.
        flange=box(X-5.15,X+5.15,*sorted([s*205,s*206]),Z-5.15,Z+40.15)
        inward_gap=round(bearing.distance(arm),4)
        r0,r1=[ray(ear,[X,s*y,Z],0)[0] for y in (209.5,211)]
        bearings[t]=dict(bolts=bolt_tails,flange_inboard_mm=round(ray(bearing,[X+4.8,s*204,Z],1,s)[0]+204,4),
            bearing_install_mm3=overlap(ear,envelope),ear_drop_35_mm3=overlap(arm,flange)+sum(overlap(m,drop) for m in (arm,parts['05_shoe_'+t])),
            pin_install_mm3=sum(overlap(m,shaft) for m in path),
            inward_gap_mm=inward_gap,
            inward_block_mm3={str(d):overlap(arm,bearing.translate((0,-s*d,0))) for d in (.5,2)},
            outward_block_mm3={str(d):overlap(ear,bearing.translate((0,s*d,0))) for d in (.5,2,5)},
            lip_bore_mm=2*r1,relief_mm=2*r0,shaft_radial_mm=r1-2,
            inner_ring_reference='https://nmbtc.com/parts/lf-940zz/',inner_ring_reference_od_mm=5.2,
            inner_ring_face_radial_mm=round(r0-2.6,4),
            inner_ring_min_distance_mm=round(ear.distance(cyl(205,2.6,4)),5),
            inner_ring_limit_od_mm=round(2*(r0-1.1),4),relief_depth_mm=ray(ear,[X+3.6,209*s,Z],1,s)[0])
        print(t,bearings[t],flush=True)
    edges=[e.Length() for e in beam.Edges() if abs(e.Center().y)<46 and -98<e.Center().x<-64.7]
    sleeve=beam.intersect(box(-98,-81.05,-54.75,54.75,51,67))
    central=dict(min_edge_mm=min(edges),sleeve_neighbours_mm={k:sleeve.distance(parts[k]) for k in ('03_battery_shelf','07_controller_lower','10_battery_cowl')})
    tails={}
    for n,nut in parts.items():
        if n.startswith('clamp_nut'):bolt,axis,sign=n.replace('nut','bolt'),2,-1
        elif n.startswith(('nut_beam_','nut_shelf_','nut_bay_')):
            bolt,axis,sign=n.replace('nut_','fixing_'),(0 if 'bay' in n else 2),1
        else:continue
        tails[n]=round(max(bounds(parts[bolt])[:,axis]*sign)-max(bounds(nut)[:,axis]*sign),4)
    assert len(tails)==20 and min(tails.values())>=.4,tails
    result=dict(protrusion_mm=tails,entrances=entrances,motor_fit=motor_fit,hub_fit=hub_fit,nuts=nuts,flow=optical,sleeves=sections,central=central,clamps=caps,stop_pitch_mm=sum(stops),outboard=bearings)
    print(optical,central,caps,flush=True)
    assert len(nuts)==16 and all(v['intersection_mm3']==0 and v.get('bottom_open',True) for v in nuts.values())
    for k,v in nuts.items():
        if 'carrier' in k:assert min(v['wall_mm'],v['seat_to_mount_mm'])>=2.4 and v['tail_mm']>=.4 and v['across_flats_mm']==5.8
    assert optical['intersection_mm3']==optical['socket_mm3']==0 and not optical['plug_mm3'] and optical['slot_width_mm']==22.1 and min(optical['forward_stop_mm3'],optical['rear_stop_mm3'])>0
    assert central['min_edge_mm']>=.5 and min(central['sleeve_neighbours_mm'].values())>0
    assert abs(sum(stops)-328.4)<1e-5
    for v in sections.values():
        assert abs(v['width_mm']-10.3)<1e-5 and v['floor_z_mm']==54.25 and v.get('height_mm',10.3)==10.3
        if 'skins_mm' in v:assert min(v['skins_mm'])>=2
    for v in caps.values():assert v['tube_gap_mm']==0 and min(v['wing_gaps_mm'])>=.6
    for v in bearings.values():
        assert v['flange_inboard_mm']==205 and 6.2<=v['lip_bore_mm']<=6.5
        assert .2<=v['inward_gap_mm']<=.4 and min(v['inward_block_mm3'].values())>0
        assert min(v['outward_block_mm3'].values())>0 and v['bearing_install_mm3']==v['ear_drop_35_mm3']==v['pin_install_mm3']==0
        assert v['shaft_radial_mm']>=1.1 and v['inner_ring_limit_od_mm']>=6 and v['relief_depth_mm']>=1.1
        assert min(v['inner_ring_min_distance_mm'],v['inner_ring_face_radial_mm'])>=1.1
        for b in v['bolts']:assert b==dict(length_mm=18,engagement_mm=3.5,tail_mm=1.1)

    (OUT/'checks/installation.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run()
