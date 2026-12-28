"""Publish geometry, structural comparison and fabrication data."""
from loadpath import OUT,D,TMP,CASES,MATERIALS,PRELOAD
from dimensions import CLAMPS,LOCKS,REUSED,MOTOR_BOLT
from layout import Z,HUB,MOUNT
from dimensions import X,DX,CX,PACK,BAY
import json,math
import numpy as np
from route import paths, RADIUS
from PIL import Image
from test_fit import part
from electrical import LEAD,FC_PLUG,RK_PLUG

def read(path):return json.loads(path.read_text())
def check(name):return read(OUT/'checks'/(name+'.json'))
def save(name,obj):
    (OUT/'checks'/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))

guide={
'neck_ear_':('Y','耳板 4.28','M2 通孔 Ø2.30，M3 通孔 Ø3.36','外侧面朝下，支撑横肩','背架锁紧后侧装，每侧两颗 DIN 912 M2×8，侧肩 M3×14'),
'04b_':('Y','机臂舵机座加强环 1.90','原孔位','按原舵机座支撑','配 M3×12'),
'06_horn_plate':('Y','舵盘中心通孔 Ø8.16','原孔位','大面平放','按舵机孔位锁紧'),
'09_':('Y','护盖通孔修整','原孔位','开口朝上','舵机就位后装'),
'wago_retainer':('Y','压条厚 4.4，高 3.45','M3 通孔 Ø3.36，孔距 24','外侧平面贴床','从 −Y 锁两颗 M3×12'),
'03_battery_shelf':('Z','底托 4，侧框 4，上耳双肋，WAGO 中隔筋 1.90，扣边厚 1.95、伸入 0.65','M3 通孔 Ø3.36，沉头 Ø6.4，MTF 插槽净宽 22.1，−X 滑入，+Y 侧壁插头缺口宽 11，2.5 mm 黑色扎带防脱','托面水平，光流卡边、侧托和上耳局部支撑，清空滑槽与螺母窝','先嵌螺母再装架，正面四处沉头与仓内壁齐平'),
'10_battery_cowl':('Z','顶板 3','M3 通孔 Ø3.36','大面贴床','从上锁四颗 M3×12，再装 02'),
'13_rear_shell':('Z','门板 4，承压横档 5','M3 通孔 Ø3.36','下窄边加裙边，支撑窗顶','从后方拆 M3×16 两颗'),
'skid_rear':('Y','侧板 5','孔距 27，M3 通孔 Ø3.36','外侧大面贴床','从外侧旋入 M3×35，仓内侧放螺母'),
'01_saddle':('Z','顶板 5.0，护颊 6.33，舌端承压区 3.10','Ø3.36，六角窝对边 5.8，带槽 16.5 × 2.6','局部支撑板底和护颊圆弧，清空舌槽和螺母窝','预放 M3 螺母，舌板向后插入 11，两侧锁 M3×8，02 前排锁 M3×12'),
'11_frame_bridge':('Z','立柱 6.6，耳肋 8，底脚宽 11.4，上孔内壁 1.12 / 1.13','ST3 上孔 Ø3.30、底孔 Ø3.40，侧装槽宽 5.8','支撑桥底，清空横向螺母槽','电池仓螺母从 +X 侧向 −X 装入，空仓装机后锁三颗 ST3×12，02 后排锁 M3×16'),
'02_short_beam':('Z','中央上下壁各 3.10，角部避空 R0.35','方孔 10.30，夹座缺口长 16.5','底托支撑，方孔使用可抽芯支撑','前排孔 Y = ±39，锁紧后装控制仓，保留原滑移锁紧件。压盖从 +Z 拆装'),
'04_arm_esc':('X','套筒侧壁 3.30，外端止挡厚 2.65，舵机座承压壁 2.60，外轴承内挡舌 2.50','方孔 10.30，轴承 Ø9.18，螺孔 Ø3.36','机臂 YZ 面平放，支撑下托、梳槽及方孔','舵机座 M3 螺母从顶部装入，配 M3×12，两处压盖从 +Z 拆装'),
'cap':('Z','厚 5，宽 30，长 15.4','孔 Ø3.36，孔距 21.2，夹紧后两翼悬空 0.60','大平面贴床，免支撑','从 +Z 使用 2.5 内六角，Ø6.1 × 95 批杆通道已核对'),
'04d_outer_ear':('Y','轴承座径向 5.41，底座 6.00','轴承 Ø9.18，法兰 Ø10.60，止口 Ø8.20 深 1.20，出口 Ø6.50，螺孔 Ø3.34','外端朝上，支撑底座，清空轴承孔和内侧挡舌槽','法兰朝内，轴承自内装入，外耳自上落座，锁两颗 M3×18，再由外穿轴'),
'05_shoe':('Y','中央腹板 6.80，三道横肋，电机螺钉承压厚度 4.30','轴孔 Ø4.12，电机孔 Ø3.40，位于 Ø19 圆周，沉孔 Ø6.36，顶丝孔 Ø3.30，六角对边 5.80','外侧朝下，支撑翼缘，槽口与两道穿带孔朝上','从两侧敞口放入 DIN 912 M3×10，用 2.5 球头内六角外倾 10°–20° 锁紧。从 +X 装螺母和顶丝，穿带口 1.65 × 3.20'),
'Guard':('Z','安装盘 2.50，肋根短轴 2.50','安装孔 Ø3.42，位于 Ø19 圆周','肋下及弧端用树状支撑','与电机共用底面四颗螺钉'),
'07_controller_lower':('Z','仓壁 2.50，前立柱顶 Z = 84.0','原 PCB 孔位，USB-C 侧螺母座扇形让位','底面贴床，窗口搭桥处局部支撑','锁肩背后装下仓'),
'08_controller_lid':('Z','顶盖和台阶 2.50，X = −61 以前的部分降低 4.0–4.8 mm','沿用原盖螺钉孔','开口向下，支撑内顶面和后通风罩','先锁盖再接 USB-C')}

def instructions(mass,assembly):
    rows={}
    for key in mass['parts']:
        n=key.replace('Arc_','Guard-')
        axis,wall,holes,support,access=next(v for k,v in guide.items() if n.startswith(k))
        rows[n]=dict(reused=key.startswith(REUSED),build_normal=axis,wall_mm=wall,fit_mm=holes,support=support,tool_access=access)
    updated=assembly['updated']
    groups=[
        ('neck','DIN 912 M2×8','fixing_neck_',4),
        ('front','DIN 912 M3×14','fixing_front_',2),('front_nuts','DIN 934 M3','nut_front_',2),
        ('motor_screws','DIN 912 M3×10 电机圆柱头内六角，直接落座','T7_mount_',8),
        ('carrier','舵机座 DIN 912 M3×12','fixing_carrier_',4),
        ('mtf','光流防脱，黑色 2.5 mm 尼龙扎带','MTF_strap',1),
        ('bay','03 对 11，DIN 7991 M3×10，90°，头径 ≤ Ø6.0，勿买 ISO 10642','fixing_bay_',4),
        ('skid','后防撞架 M3×35 圆柱头内六角','fixing_skid_',4),
        ('wago','WAGO 221-413 三位接线端子，沿用','WAGO_221_413_',4),
        ('wago_screws','WAGO 压条 M3×12 圆柱头内六角','fixing_wago_',2),
        ('wago_nuts','WAGO 压条 DIN 934 M3，03 立柱六角窝','nut_wago_',2),
        ('cowl','顶盖 M3×12 圆柱头内六角','fixing_battery_cap_',4),
        ('shell','后壳 M3×16 圆柱头内六角','fixing_rear_shell_',2),
        ('bay_nuts','电池仓及防撞架 DIN 934 M3',('nut_bay_','nut_skid_','nut_battery_cap_','nut_rear_shell_'),14),
        ('pack','市售成品 6S1P 21700，2×3，XT60 与 XH 7P',PACK,1),
        ('regulator','Hobbywing UBEC 5A 50×17×10','UBEC_Hobbywing_',1),
        ('regulator_ties','UBEC 2.5 mm 尼龙扎带','UBEC_tie_',2),
        ('strap','15×200 mm 穿环电池绑带','battery_rear_strap',1),
        ('CF328','标准方碳管 10 × 10 × 1.5，截长 328 mm，内孔 7 × 7','CF328',1),
        ('shaft','304 或 45# 钢 Ø4 × 60 mm 通体单面 D 轴，扁深 0.50 mm','pin_',2),
        ('motor','标准 2809，4×M3 位于 Ø19 mm 圆周（相邻孔 13.44 mm），水平内出线，复用原桨与桨螺母','motor_',2),
        ('cap_screws','压盖用 M3×18 圆柱头内六角螺钉','clamp_bolt',12),
        ('ear_screws','外耳用 M3×18 圆柱头内六角螺钉','ear_bolt',4),
        ('bridge_screws','02 对 11 用 M3×16 圆柱头内六角螺钉','back_bolt1',2),
        ('stock_frame','原机背架 ST3×12，原位复用','fixing_frame_',3),
        ('saddle_lock','01 对 11，原套件 M3×8','fixing_saddle_',2),
        ('saddle_nuts','01 对 11，DIN 934 M3 防转螺母','nut_saddle_',2),
        ('saddle_screws','02 对 01 用 M3×12 圆柱头内六角螺钉','back_bolt0',2),
        ('locks','轮毂用 M3×8 平端顶丝','lock',4),
        ('nuts','DIN 934 M3 螺母，压盖 12、外耳 4、鞍座与桥架 4、轮毂 4',('clamp_nut','ear_nut','back_nut','d_nut'),24),
        ('ties','2.5 mm 尼龙扎带，带厚 0.8 mm，锁头置于 +X 侧','tie',4),
        ('esc','好盈 XRotor 40A 6S OPTO，56 × 25.2 × 12.4 mm，单只 40 g','ESC_XRotor40A_',2)]
    items=[]
    covered=set(mass['parts'])
    for key,spec,prefix,qty in groups:
        names=[n for n in updated if n.startswith(prefix)]
        assert len(names)==qty,(key,names)
        covered.update(names)
        items.append(dict(id=key,spec=spec,quantity=len(names),parts=names))
    baseline=read(TMP/'source.json')
    extra=sorted(set(updated)-covered-set(baseline))
    assert not extra
    for t in 'LR':
        pin=part('pin_'+t)
        shaft=pin.bounds
        flat=pin.vertices[np.isclose(pin.vertices[:,0],X+1.497)]
        assert abs(shaft[1,1]-shaft[0,1]-60)<1e-4 and abs(np.ptp(flat[:,1])-60)<1e-4
        motor=part('motor_'+t)
        assert abs(motor.bounds[0,2]-MOUNT)<1e-4 and abs(abs(motor.vertices[:,1]).min()-170.45)<1e-4
        for name in [f'lock0_{t}',f'lock1_{t}',f'fixing_hub_lock_{t}_front']:
            assert abs(part(name).bounds[0,0]-shaft[1,0])<1e-4
    assert not any(n.startswith(('seat_','01_shoulder')) for n in updated)
    items.append(dict(id='usb_c',quantity=1,parts=[FC_PLUG,LEAD,RK_PLUG],
                      spec='USB-C to USB-C 196 mm 双 90° 弯头超软硅胶圆线，外径 3.0 mm，芯线 D+、D−、GND、CC，5 V VBUS 断开'))
    bom=dict(custom_nonstandard_parts=extra,adhesive_joints=[],
        oem_shoulder='原机肩部 6 颗自攻钉无需拆卸、官方肩壳完整保留。六孔均不使用。',
        anti_sway='可选 1 mm 无背胶硅胶或 EVA 薄垫，机械夹持。护颊各留一个 15 mm 织带槽。',standard_parts=items,
        stock_motor=dict(size='2809',mount_z_mm=MOUNT,hub_z_mm=HUB,exit_y_mm=170.45,exit_z_mm=155.65),
        d_shaft=dict(diameter_mm=4,length_mm=60,flat_depth_mm=.5,full_length=True,model_diameter_mm=3.994),
        carbon=dict(section_mm=[10,10,1.5],length_mm=328,drilled=False,cap_count=6),
        DIN934_M3=66,DIN934_M2_5=12,
        removed_vs_petg_v2=['4 × M3×16 外耳','4 × M3×8 舵机座','6 × Ø2×8 肩孔安装件（原机螺钉留在壳内）','4 × M2.5×8 + DIN 934 M2.5 (10/13)','GNB 6S 2200'],
        battery=dict(config='6S1P 21700 2x3, cell axes Y',pack_mm=[46,76,68],cavity_mm=BAY,mass_g=[435,465],
                     example=dict(model='GNB45006S10M',mounted_mm=[43,78,64],rated_g=460,tolerance_g=15,limit_g=465,
                     url='https://www.gaoneng.shop/products/gaoneng-gnb-6s-22.2v-4500mah-10c-xt60-li-ion-battery-made-with-molicel-21700-p45b'),
                     candidates_mAh={'EVE 40PL':4000,'EVE 50PL':5000,'Molicel P45B':4500,'Molicel P50B':5000}),
        retained_stock=sorted(set(updated)-covered),
        reused='四颗 F684ZZ、两套 Ø4 钢法兰和两套桨及螺母',
        scope='按总装统计改动范围的装机数量。打印件另列。采购规格不代表卖家实时库存。')
    ledger=[
        ('DIN 912 M2×8 左右前耳','fixing_neck_',4),
        ('M3×14 前耳','fixing_front_',2),
        ('M2.5×9 仓架','fixing_shelf_',2),('M3×10 滑座','fixing_beam_',2),
        ('ST3×12 原机背架','fixing_frame_',3),
        ('M2×5 护盖及舵盘',('fixing_servocap_','fixing_horn_'),16),
        ('M2×6 舵机','fixing_servo_',8),
        ('M2.5×8 电路板及控制仓盖',('fixing_pcb_','fixing_bus_','fixing_lid_'),10),
        ('DIN 934 M2.5',('nut_pcb_','nut_bus_','nut_lid_','nut_shelf_'),12),
        ('M3×5 法兰顶丝','fixing_hub_lock_',4),
        ('M3×8 平端顶丝','lock',4),
        ('M3×8 飞控圆柱头','fixing_fc_',4),
        ('M3×8 鞍座、臂根、法兰',('fixing_saddle_','fixing_yoke_','fixing_hub_L','fixing_hub_R'),14),
        ('M3×10 DIN 7991 沉头','fixing_bay_',4),
        ('M3×12 舵机座','fixing_carrier_',4),
        ('M3×12 圆柱头',('back_bolt0','fixing_wago_','fixing_battery_cap_'),8),
        ('M3×16 圆柱头',('back_bolt1','fixing_rear_shell_'),4),
        ('M3×18 圆柱头',('ear_bolt','clamp_bolt'),16),
        ('M3×35 圆柱头','fixing_skid_',4),
        ('DIN 912 M3×10 电机','T7_mount_',8),
        ('DIN 433 M3 法兰垫片','washer_hub_',8),
        ('DIN 934 M3',('clamp_nut','back_nut','ear_nut','d_nut','nut_fc_','nut_saddle_','nut_beam_','nut_yoke_',
                       'nut_carrier_','nut_hub_','nut_skid_','nut_bay_','nut_battery_cap_','nut_wago_','nut_rear_shell_','nut_front_'),66),
        ('桨螺母',('nut_L','nut_R'),2),
        ('电调绑带','band_',4),('2.5 mm 黑色尼龙扎带',('tie','MTF_strap','UBEC_tie'),7),('电池绑带','battery_rear_strap',1)]
    all_parts={}
    for spec,prefix,qty in ledger:
        names=sorted(k for k in updated if k.startswith(prefix))
        assert len(names)==qty,(spec,names)
        all_parts[spec]=dict(quantity=qty,parts=names)
    names=[k for row in all_parts.values() for k in row['parts']]
    assert len(names)==len(set(names)) and not any(k.startswith(('nut_','fixing_','washer_')) and k not in names for k in updated)
    study=check('oem')['neck_study']
    mount=check('installation')['motor_fit']['T7_mount_L0']
    bom.update(fasteners_from_zero=all_parts,neck_study=dict(installed=study['installed'],passed=study['passed'],
        spec='DIN 912 M2×8 不锈钢',quantity=len(study['screws']),parts=sorted(study['screws'])),
        motor_grip_mm=mount['grip_mm'],motor_step_shank_mm=mount['step_length_mm'],
        motor_depth_mm=mount['motor_depth_mm'],motor_seat_z_mm=mount['seat_z_mm'],
        hub_washers='保留 8 片 DIN 433 M3，法兰 M3×8 去垫后露出螺母 1.10 mm，现装 0.60 mm。')
    bom['battery'].update(preferred_70A=['EVE 40PL','EVE 50PL'],P50B_A=60)
    save('bom_delta',bom)
    hardware=[f"{item['spec']}，共 {item['quantity']} 件。" for item in items]
    save('print_guide',dict(units='mm',print_count=len(rows),reused_count=sum(r['reused'] for r in rows.values()),parts=rows,hardware=hardware,fasteners_from_zero=all_parts,neck_study=bom['neck_study'],tooling=assembly['clamp_tool_access'],
        process='PETG 0.4 喷嘴，0.2 层高，4 壁，5 层顶底，25% 填充。用实测方管试配方孔、用实物试配轴承和螺母窝。'))
    return hardware

def fea(mass):
    fresh=(TMP/'v2bounded.json').is_file()
    meshes=([read(TMP/f'v2{h}.json') for h in (2.2,1.5,'bounded')] if fresh else
            check('loadpath_fea')['petg_v3_21700']['meshes'])
    for item in meshes:
        item['longest_edge_mm']=max(r['longest_edge_mm'] for r in item['domains'])
        assert {r['mat'] for r in item['domains']}==set(MATERIALS)
    _,a,b=meshes
    shift={n:{metric:100*(q[metric]/a['with_neck'][n][metric]-1) for metric in ['peak_MPa','p99_MPa','motor_mm']} for n,q in b['with_neck'].items()}
    k=13/b['with_neck']['hover_vertical']['motor_mm']
    new=dict(meshes=meshes,change_percent=shift,k_N_mm=k)
    result=dict(formulation='TET4, static condensation, positive Y half. N mm MPa',materials_E_nu=MATERIALS,
        case_force_N_angle_deg_pitch_Nmm=CASES,allowable_MPa=dict(XY=42.8,Z=16),
        supports='Rear supports on 11: frame_rear_+22.61 and half frame_bottom. Uy=0 on symmetry cuts. 01 unconstrained in rear_only. Separate left and reflected right half solves use installed neck_ear_L/R and a steel M3 anchor. Both M2 screw seats constrained in translation.',
        shell_contact='cases: none. with_pad: unilateral frictionless stop at the area-mean Z displacement of the seated top pad. No initial preload. Side cheeks free in both solves.',
        tongue_contact='Two independent compression-only patches on the flat underside of the bridge shoulder.',
        connectors='Steel fastener shanks, rigid bearing lands. Outer journal axially free. Y torque closes through servo mount.',
        tube_contact='0.15 mm lateral, 0.30 mm roof clearance except caps, seated floor. Unilateral frictionless normal patches on all four walls. Active set allows opening. +Z at clamps acts on cap. Face keys give station, axis, half and normal sign.',
        clamp_y_mm=CLAMPS,preload_per_clamp_screw_N=PRELOAD,adhesive_joints=[],
        petg_v3_21700=new,with_pad=b['with_pad'],with_neck=b['with_neck'],neck_installed=True,installed_sides=b["installed_sides"],
        max_edge_verified=b['longest_edge_mm']<=1.500001,checks={})
    for item in meshes:
        fixed={d['name']:set(d['restraints']) for d in item['domains'] if d['restraints']}
        assert fixed=={'11':{'frame_rear_+22.61','frame_bottom'}}
    for item in meshes:
        for mode,rows in [(k,item[k]) for k in ('cases','with_pad','with_neck')]+list(item['installed_sides'].items()):
            checks={}
            for n,(peak,p99,disp) in zip(CASES,[(14,6,1.8),(24,11,3.5),(26,None,4),(26,None,4),(34,16,4.5),(34,16,4.5)],strict=True):
                c=rows[n]
                reactions=c['contact_compression_N']
                checks[n]=dict(peak=c['peak_MPa']<peak,p99=p99 is None or c['p99_MPa']<p99,
                    displacement=c['max_displacement_mm']<disp,compression_only=min(reactions.values())>=-1e-7,
                    layer=c['layer_MPa']<16)
                if mode=='with_pad':
                    checks[n]['unilateral']=c['pad_opening_mm']>=-1e-7 and abs(c['pad_opening_mm']*reactions['pad'])<1e-6
                if n in ('shock_2p5g','landing_2p5g'):checks[n]['bearing']=max(c['bearing_N'])<21.
            item[mode+'_checks']=checks
    result['checks']=b['with_neck_checks']
    result['with_neck_checks']=b['with_neck_checks']
    normals={r['name']:('X' if r['name']=='arm' else 'Y' if r['name'] in ('ear','shoe','neck_ear_L','neck_ear_R') else 'Z') for r in b['domains'] if r['mat']=='PETG' and r['name']!='neck'}
    result['print_normals']=normals
    result['cases']=b['with_neck']
    result['rear_only']=b['cases']
    worst=max(force for side in b['installed_sides'].values() for case in side.values() for force in case['m2_shear_N_per_side'].values())
    result['neck_shear_estimate']=dict(max_N=worst,assumed_material='A2-70',proof_MPa=450,
        nominal_thread_area_mm2=2.07,pure_shear_equivalent_MPa=math.sqrt(3)*worst/2.07,
        oem_bracket_allowable_N=None)
    mass['print_normals']=normals
    mass['layer_tension_MPa']={n:{k:c['parts'][k]['normal_tension_MPa'] for k in normals if k in c['parts']} for n,c in b['with_neck'].items()}
    save('mass',mass)
    result['passed']=all(all(r.values()) for item in meshes for mode in ('cases','with_pad','with_neck','L','R') for r in item[mode+'_checks'].values())
    result['landing_targets']={key:dict(target_MPa=limit,measured_MPa=[m[key]['landing_2p5g']['layer_MPa'] for m in meshes])
                               for key,limit in [('cases',14.5),('with_neck',14.5),('with_pad',9.5)]}
    result['passed'] &= all(max(r['measured_MPa'])<r['target_MPa'] for r in result['landing_targets'].values())
    result['installed_layer_peak_by_mesh_MPa']=[max(row['layer_MPa'] for row in item['with_neck'].values()) for item in meshes]
    result['passed'] &= max(result['installed_layer_peak_by_mesh_MPa'])<16
    seats=check('installation')['motor_fit'].values()
    area=min(q['bearing_area_mm2'] for q in seats)
    # Rigid square bolt group on the 19 mm circle, normal force and pitch moment at the mounting face.
    axial={k:abs(f*math.cos(math.radians(a)))/4+abs(moment)/(4*MOTOR_BOLT)
           for k,(f,a,moment) in CASES.items()}
    result['motor_bearing']=dict(area_mm2=area,external_N_per_screw=axial,
        max_mean_external_MPa=max(axial.values())/area,
        mean_MPa_per_N_preload=1/area,
        scope='Nominal annular contact, axial load and pitch only. Motor screw preload unknown.')
    save('loadpath_fea',result)
    return result

def harness_views():
    from render import Scene,FILE,objects,view
    from PIL import ImageDraw,ImageFont
    s=Scene(FILE)
    groups=dict(s.objects())
    bay=[]
    ports=[]
    circuits=('Wire • Distribution','Wire • FC supply','Wire • PWM return','Wire • 7V4','Wire • XT60',
              'Wire • Flow','Harness • WAGO','Harness • XT60','Harness • splitter','Harness • JR',
              'Harness • VBAT','Harness • UART2','01 •','02 •')
    structure=('03_battery','10_battery','13_rear','UBEC','wago_retainer','battery_6S',
               'fixing_bay_group','skid_rear','07_controller')
    for item in objects(s):
        n,v,f,c,moving=item
        if moving or n.startswith('lead_'):continue
        g=groups[n]
        if n in ('03_battery_shelf','wago_retainer') or g.startswith('Harness • WAGO') or n.startswith(('gA3 ', 'gB3 ')):
            ports.append(item)
        if n=='fixing_bay_group_R':
            select=v[f][:,:,0].max(1)<-123
            ports.append((n,v,f[select],c[select],moving))
        if n.startswith('cap • grip'):continue
        if g.startswith(circuits) or n.startswith(structure):
            bay.append(item)
    a=view(ports,{},'panel',(.23,-1,-.31),(-103,-73,3.8),65,3200,2560)
    b=view(bay,{},'panel',(-1,.27,1.12),(-110,0,46),192,3200,2560)
    path=OUT/'views/rear.png'
    with Image.open(path) as base:
        sheet=Image.new('RGB',(3200,4500),'#142735')
        sheet.paste(base.crop((0,base.height-3000,3200,base.height)),(0,1500))
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',46)
    sub=ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',30)
    for x,pic,title,detail in [
        (0,a,'WAGO    /    负极跳线','单独显示两根跳线。下排 A3 至 B1 回弯，B3 从两排之间绕至上排 C1。'),
        (1600,b,'后舱    /    电池顶盖上方','移去机架与控制仓盖。分电、UBEC 和光流线束绕过两路 XT60。')]:
        sheet.paste(pic,(x,0))
        draw.text((x+68,1324),title,font=font,fill='#f5c15d')
        draw.text((x+68,1405),detail,font=sub,fill='#e5edf1')
    draw.line((1598,0,1598,1500),fill='#142735',width=6)
    sheet.save(path)

def report():
    assembly=check('assembly')
    source=read(TMP/'source.json')
    stations={}
    for side in 'LR':
        box=source['bearing_inboard_'+side]['box']
        inner=abs(box[0][1]+box[1][1])/2
        outer=abs(part('bearing_outboard_'+side).bounds[:,1].mean())
        stations[side]=dict(inner_mm=round(inner,3),outer_mm=round(outer,3),span_mm=round(outer-inner,3))
        assert abs(outer-inner-44.1)<.001 and inner<190<outer
    save('mount',dict(bearing_stations_abs_y=stations,arm_tube_mm=dict(section=[10,10,1.5],length=328,center_x=CX,center_z=59.25),prop_center_z_mm=HUB,motor_mount_z_mm=MOUNT,clamp_stations_mm=CLAMPS,lock_y_mm=LOCKS))
    sweep=check('sweep')
    from scipy.spatial import cKDTree
    feed_points=np.vstack([part('short_L'+str(j)).vertices.reshape(-1,16,3).mean(1) for j in range(3)])
    tree=cKDTree(feed_points)
    cross=min(tree.query(v.reshape(-1,3)+[DX,0,0])[0].min() for d,v in paths())-1.59-1.42
    for q in sweep.values():
        q.update(tied_bend_radius_mm=RADIUS,feed_to_motor_lead_gap_mm=cross,
                 min_wire_separation_mm=min(q['min_wire_separation_mm'],cross))
    save('sweep',sweep)
    anim=check('animation')
    mass=check('mass')
    instructions(mass,assembly)
    fe=fea(mass)
    head=check('head')
    guard=check('guard')
    after=fe['rear_only']
    views=['hero','saddle','inner','top','minus','zero','plus','bottom','rear','usb_c']
    harness_views()
    sizes={}
    for v in views:
        with Image.open(OUT/'views'/(v+'.png')) as pic:
            sizes[v]=pic.size
            pic.verify()
    save('views',dict(resolution=sizes,renderer='CPU triangle rasterization of Blender 5.2 mesh and shape-key data'))
    assert assembly['source_parts']==assembly['step_solids'] and assembly['valid'] and not assembly['intersection_mm3']
    bom=check('bom_delta')
    assert all(assembly['single_solid_valid'].values()) and not bom['custom_nonstandard_parts'] and not bom['adhesive_joints']
    save('audit',dict(assembly,custom_nonstandard_parts=bom['custom_nonstandard_parts'],
                      adhesive_joints=bom['adhesive_joints']))
    harness=check('fit')
    usb=harness['usb_c']
    assert not usb['legacy_objects'] and LEAD in harness['wire_bend_radius_mm']
    assert set(sweep)==set('LR') and not harness['hits'] and not harness['wire_to_wire_hits']
    bends=harness['wire_bend_radius_mm']
    # 60 wires: the OPTO ESC has no BEC, so its two red leads and their two parked tails are gone.
    assert len(bends)==60 and all(r['min_bend_radius_mm']>=r['required_mm'] for r in bends.values())
    assert FC_PLUG in sweep['R']['fixed'] and RK_PLUG in sweep['L']['fixed']
    for q in sweep.values():
        assert LEAD in q['fixed']
        assert q['poses']==181 and not q['hits'] and q['free_clearance_mm']>=40 and q['tied_clearance_mm']>=14
        assert q['max_tied_center_z_local_mm']<=155.65+1e-8 and q['min_free_bend_radius_mm']>=10
        assert q['min_wire_separation_mm']>=1.2 and q['min_bend_radius_mm']>=8.5 and q['max_length_error_mm']<=.2
    assert anim['max_endpoint_error_mm']<.05 and guard['clearance_mm']>=5.5
    assert fe['max_edge_verified']
    assert assembly['nut_pocket_wall_mm']>=1.8 and not assembly['clamp_tool_access']['hits']
    final=guard['meshes'][-1]['cases']
    assert final['centre']['radial_loss_mm']<=.40 and final['end']['radial_loss_mm']<=.85 and final['axial_end']['max_mm']<=2.8
    guard.update(tip_radial_gap_mm=6.6,load_N=1,
        centre_side_mm=final['centre']['radial_loss_mm'],
        end_side_mm=final['end']['radial_loss_mm'],
        end_axial_mm=final['axial_end']['max_mm'])
    save('guard',guard)
    assert len(check('stl'))==len(mass['parts'])==33
    for k in mass['parts']:
        assert (OUT/'stl'/(k.replace('Arc_','Guard-')+'.stl')).is_file()
    swap=check('battery_swap')
    assert not swap['hits'] and not swap['shell_hits'] and not swap['optical_flow_ToF']['hits']
    assert min(np.subtract(swap['cavity_mm'],[48,80,70]))>=0 and swap['travel_mm']>=90
    assert not any(s['hits'] for s in head['petg_v3_21700']['samples'][:4])
    assert min(head['petg_v3_21700']['upright_all_yaw_roll17_lower_bounds_mm'].values())>0
    balance=check('balance')
    assert len(balance['scenarios'])==4 and max(abs(r['offset_mm']) for r in balance['scenarios'])<=1.5
    bay=check('battery_fea')
    assert len(bay['cases'])==3 and all(r['passed'] for r in bay['cases'].values())
    for level in (bay,bay['coarse']):
        fixed={d['name']:set(d['restraints']) for d in level['domains'] if d['restraints']}
        assert fixed=={'B11':{'frame_rear_+22.61','frame_rear_-22.62','frame_bottom'}}
    oem=check('oem')
    assert not oem['hits'] and not oem['tool_access']['hits'] and not oem['insertion']['hits']
    assert all(not r['home_hits'] and not r['hits'] and not r['all_hv_hits'] for r in oem['hips'].values())
    home_delta=min(r['home_delta_deg'] for r in oem['hips'].values())
    wire_poses=[len({tuple(a) for angles in r['wire_hits'].values() for a in angles}) for r in oem['hips'].values()]
    hip_limits=(f"左侧 {wire_poses[0]} 组、右侧 {wire_poses[1]} 组与原有固定走线干涉。具体角度与线名见 [髋部检查](checks/oem.json) 的 wire_hits，不能按全行程使用。"
                if any(wire_poses) else "两侧均无新增干涉。")
    def table(rows):return '\n'.join(rows)
    trim=table(f"| {('四壁' if q['printing']=='sliced' else '实心')} | {q['battery_g']} | {q['total_g']:.1f} | {q['before_trim']['X_com']:.3f} | {q['original_axis_offset_mm']:+.3f} | {', '.join(f'{v:.3f}' for v in q['com_mm'])} | {q['offset_mm']:+.3f} |" for q in balance['scenarios'])
    power=table(f"| {q['total_g']:.1f} | {q['hover_W']:.0f} | {q['hover_A_at_21p6V']:.1f} | {q['bench_TWR']:.2f} | {q['TWR_45A_21p6V']:.2f} | {' / '.join(f'{v:.2f}' for v in q['hover_minutes'].values())} |" for q in balance['scenarios'])
    forces=table(f"| {n} | {q['peak_MPa']:.2f} | {q['p99_MPa']:.2f} | {q['z_tension_MPa']:.2f} | {q['max_displacement_mm']:.3f} |" for n,q in bay['cases'].items())
    chain=table(f"| {n} | {q['peak_MPa']:.2f} | {q['p99_MPa']:.2f} | {q['layer_MPa']:.2f} | {q['motor_mm']:.3f} | {max(q['bearing_N']):.2f} |" for n,q in after.items())
    padded=table(f"| {n} | {q['peak_MPa']:.2f} | {q['p99_MPa']:.2f} | {q['layer_MPa']:.2f} | {q['motor_mm']:.3f} | {q['pad_opening_mm']:.4f} | {q['contact_compression_N']['pad']:.3f} |" for n,q in fe['with_pad'].items())
    medium=table(f"| {n} | {q['peak_MPa']:.2f} | {q['p99_MPa']:.2f} | {q['layer_MPa']:.2f} | {q['motor_mm']:.3f} |" for n,q in fe['petg_v3_21700']['meshes'][1]['cases'].items())
    motion=table(f"| {side} | {q['poses']} | {len(q['hits'])} | {q['free_clearance_mm']:.3f} | {q['tied_clearance_mm']:.3f} | {q['min_wire_separation_mm']:.3f} | {q['min_free_bend_radius_mm']:.3f} |" for side,q in sweep.items())
    holder=check('wago_holder')
    gap=min(l['continuous_lower_bound_mm'] for c in holder['cells'].values() for l in c['levers'])
    assert sum(len(c['levers']) for c in holder['cells'].values())==12
    assert gap>=.35 and not holder['sweep']['hits'] and not holder['driver']['hits']
    assert len(holder['wire_gap_mm'])==10 and min(holder['wire_gap_mm'].values())>.5
    heavy=balance['scenarios'][-1]
    before=heavy['before_trim']
    ledger=table(f"| {name} | {line['quantity']} |" for name,line in check('bom_delta')['fasteners_from_zero'].items())
    comparison=[]
    for case in CASES:
        for label,mode in [('三孔','rear_only'),('三孔及前耳','with_neck')]:
            v=fe[mode][case]
            force=v['m2_shear_N_per_side']
            shear=f"{force['top']:.2f} / {force['rear']:.2f}" if force else '—'
            comparison.append(f"| {case} | {label} | {v['peak_MPa']:.2f} | {v['layer_MPa']:.2f} | {v['XY_SF']:.2f} / {v['Z_SF']:.2f} | {v['motor_mm']:.3f} | {v['pad_opening_mm']:.4f} | {shear} |")
    neck=oem['neck_study']
    estimate=fe['neck_shear_estimate']
    assert len(neck['screws'])==4
    dynamic=head['petg_v3_21700']['usb_c']
    walls=check('walls')
    neck_status=f"两侧间隙分别为 {neck['plate_gap_mm']['L']:.3f}、{neck['plate_gap_mm']['R']:.3f} mm，侧装干涉 {len(neck['insertion']['hits'])} 处，批杆干涉 {len(neck['driver']['hits'])} 处。"
    ratios=[v['TWR_45A_21p6V']/math.sqrt(2) for v in balance['scenarios']]
    fit=check('installation')
    motor=[q['insertion_intersection_mm3'] for q in fit['motor_fit'].values()]
    assert len(motor)==8 and max(motor)==0
    stock=check('stl')
    assert all(q['watertight'] and q['bodies']==1 and q['non_manifold_edges']==0 for q in stock.values())
    window=usb['window_clearances_mm']
    # Poses beyond the firmware pitch stop are reported, not gated.
    limits=head['firmware_deg']
    stop=limits['pitch_limit']
    poses=head['petg_v3_21700']['samples']
    inside=[r for r in poses if r['angles'][0]<=stop]
    outside=[r for r in poses if r['angles'][0]>stop]
    assert len(inside)>=7 and len(outside)==1
    head_ok=not any(r['hits'] for r in inside) and limits['head_pitch_neck20_yaw0_roll0']>=stop
    gates=dict(usb_window=window['07_controller_lower']['plug_sweep']>=1.2 and min(q['cy_12p6x6p6_sweep'] for q in window.values())>=.30,
               neck=neck['passed'] and neck['installed'],walls=walls['passed'],loadpath=fe['passed'],
               cable=dynamic['passed'],head=head_ok,
               fc_supply=harness['fc_supply_gap_mm']>=.5,phase=anim['min_skin_mm']>=1.2 and anim['max_length_error_mm']<=.2,
               lid=not harness['lid_seating_hits'],sweep=not any(q['hits'] for q in sweep.values()))
    blockers=[k for k,ok in gates.items() if not ok]
    save('release',dict(ready_for_sampling=not blockers,neck_installed=neck['installed'],neck_study_passed=neck['passed'],
         main_model='three ST3 mounts and two removable neck ears',vertical_TWR_at_45deg_45A=ratios,
         neck=dict(screws=neck['screws'],plate_gap_mm=neck['plate_gap_mm'],insertion_hits=neck['insertion']['hits'],
                   driver_hits=neck['driver']['hits'],home_hits=neck['home_hits'],poses=len(neck['head']),
                   pose_hits=[row for row in neck['head'] if row['hits']],center_ligament_mm=neck['ligament_to_center_mm']),
         print_count=len(stock),reused_count=sum(row['reused'] for row in stock.values()),
         upper_ST3=walls['upper_ST3'],motor_sweeps_mm3=motor,wago_continuous_mm=gap,
         window_clearances_mm=window,usb_c={k:v for k,v in dynamic.items() if k!='samples'},firmware_deg=limits,
         head_gate='Poses within the firmware pitch stop. v2 also gated 45 deg pitch, which stays unreachable.',
         beyond_stop=[dict(angles=r['angles'],hits=r['hits']) for r in outside],
         installed_layer_MPa={k:v['layer_MPa'] for k,v in fe['cases'].items()},
         phase_skin_mm=anim['min_skin_mm'],phase_length_error_mm=anim['max_length_error_mm'],
         fc_supply_mm=harness['fc_supply_gap_mm'],min_thread_protrusion_mm=min(fit['protrusion_mm'].values()),
         adhesive_joints=bom['adhesive_joints'],custom_nonstandard_parts=bom['custom_nonstandard_parts'],blockers=blockers))
    doc=(OUT/'src/guide.md').read_text()
    baseline_landing=[[16.6242, 16.0457, 10.0063], [15.3438, 14.9015, 9.2532], [15.8931, 15.2804, 9.8727]]
    landing_rows=[]
    for label,m,prior in zip(('v22.2','v21.5','v2bounded'),fe['petg_v3_21700']['meshes'],baseline_landing,strict=True):
        for support,key,stress in zip(('后架','后架及前耳','后架及垫片'),('cases','with_neck','with_pad'),prior,strict=True):
            row=m[key]['landing_2p5g']
            landing_rows.append(f"| {label} | {support} | {stress:.3f} | {row['layer_MPa']:.3f} | {16/stress:.3f} | {row['Z_SF']:.3f} |")
    baseline_mass=[(2488.71, 0.443), (2518.71, -0.08), (2772.08, -0.943), (2802.08, -1.399)]
    mass_rows=[]
    for q,(g,offset) in zip(balance['scenarios'],baseline_mass,strict=True):
        mode='四壁' if q['printing']=='sliced' else '实心'
        mass_rows.append(f"| {mode} | {q['battery_g']} | {g:.2f} | {q['total_g']:.2f} | {offset:+.3f} | {q['offset_mm']:+.3f} |")
    neck_rows=[]
    for name,r in neck['screws'].items():
        ref='右侧网格' if '_R_' in name else '右侧镜像估算'
        neck_rows.append(f"| `{name}` | {r['length_mm']:.0f} | {r['tip_abs_y_mm']:.3f} | {r['engagement_mm']:.3f} | {r['moving_case_gap_mm']:.3f} | {ref} |")
    doc=doc.replace('{{landing_rows}}',table(landing_rows)).replace('{{mass_rows}}',table(mass_rows)).replace('{{neck_rows}}',table(neck_rows))
    doc=doc.replace('{{print_mass}}',f"{sum(r['sliced_g'] for r in mass['parts'].values()):.2f} / {sum(r['solid_g'] for r in mass['parts'].values()):.2f}")
    contact=fe['motor_bearing']
    doc=doc.replace('{{motor_area}}',f"{contact['area_mm2']:.2f}").replace('{{motor_pressure}}',f"{contact['max_mean_external_MPa']:.2f}")
    race=min(v['inner_ring_min_distance_mm'] for v in check('installation')['outboard'].values())
    issues=[]
    for name,row in walls['parts'].items():
        if not row['undersize']:continue
        v=min(row['undersize'],key=lambda q:q['mm'])
        issues.append(f"| {name} | {v['mm']:.3f} | {v['required_mm']:.2f} | {v['axis']} | "+', '.join(f'{x:.2f}' for x in v['origin'])+' |')
    blocked=dynamic['head_blocked']
    cable_text=(f"直立、HOME 和头俯仰 {stop}° 三组共 {dynamic['poses']-75} 个姿态中，头部自身可到达 {dynamic['usable_poses']} 个，"
                f"其中圆线碰撞 {dynamic['colliding_poses']} 个，最小弯曲半径 {dynamic['min_bend_mm']:.1f} mm，最小净距 {dynamic['min_gap_mm']:.2f} mm")
    full=limits['home_abs_yaw_at_roll17']>=120 and limits['home_abs_roll_at_yaw120']>=17
    head_text=('HOME 两俯仰角下，转头 ±120° 与歪头 ±17° 可同时到位。' if full else
               f"HOME 两俯仰角下，歪头 ±17° 时转头限 ±{limits['home_abs_yaw_at_roll17']:.1f}°，转头 ±120° 时歪头限 ±{limits['home_abs_roll_at_yaw120']:.1f}°。")
    head_text+=(f"颈俯仰 20° 时头俯仰上限为 {stop}°，此时歪头归零可转头 ±{limits['pitch_limit_abs_yaw_at_roll0']:.0f}°，"
                f"歪头 ±17° 时转头限 ±{limits['pitch_limit_abs_yaw_at_roll17']:.1f}°。"
                f"转头与歪头归零时，实测首次接触前留 2° 的角度为 {limits['head_pitch_neck20_yaw0_roll0']:.1f}°。")
    beyond=f"头俯仰 45°、颈俯仰 20° 的 75 个姿态中仍有 {blocked['beyond_limit']} 个碰控制仓或机臂，头俯仰 {stop}° 时有 {blocked['pitch_limit']} 个歪头且大角度转头的姿态会碰。"
    for tag,value in dict(head_limits=head_text,beyond=beyond,cy_lower=f"{window['07_controller_lower']['cy_12p6x6p6_sweep']:.3f}",cy_lid=f"{window['08_controller_lid']['cy_12p6x6p6_sweep']:.3f}",thin_rows=table(issues) or '| 无低于分区下限的截段 | — | — | — | — |',landing=', '.join(f'{q:.3f}' for q in fe['installed_layer_peak_by_mesh_MPa']),skin=f"{anim['min_skin_mm']:.4f}",length_error=f"{anim['max_length_error_mm']:.4f}",fc_gap=f"{harness['fc_supply_gap_mm']:.3f}",wall_l=walls['upper_ST3']['L']['inner_mm'],wall_r=walls['upper_ST3']['R']['inner_mm'],status='暂缓打印' if blockers else '可打样',dynamic=cable_text,usb_length=f"{usb['length_mm']:.1f}",usb_bend=f"{usb['min_bend_radius_mm']:.2f}",
                          usb_gap=f"{usb['nearest']['lead']['gap_mm']:.2f}",
                          lid=f"{window['08_controller_lid']['plug_sweep']:.2f}",
                          lower=f"{window['07_controller_lower']['plug_sweep']:.2f}",
                          race=f"{race:.3f}",peak_shear=f"{estimate['max_N']:.2f}",shear_eq=f"{estimate['pure_shear_equivalent_MPa']:.2f}",ledger=ledger,comparison=table(comparison),neck_status=neck_status,
                          vertical=f"{min(ratios):.2f}–{max(ratios):.2f}",driver=f"{min(harness['rear_driver_gap_mm'].values()):.3f}",trim=trim,power=power,forces=forces,chain=chain,motion=motion,padded=padded,medium=medium,
                          hip_limits=hip_limits,home_delta=f"{home_delta:.1f}",edge=f"{fe['petg_v3_21700']['meshes'][-1]['longest_edge_mm']:.4f}",
                          bridge_gap=f"{oem['nearby_gaps_mm']['11_outside_mounting_lands'][0]:.3f}",
                          saddle_gap=f"{oem['nearby_gaps_mm']['01_saddle'][0]:.3f}",
                          layer01=f"{after['shock_2p5g']['parts']['01']['normal_tension_MPa']:.2f}",
                          layer11=f"{after['shock_2p5g']['parts']['11']['normal_tension_MPa']:.2f}",
                          **{'home_'+k:f"{poses[0]['clearances_mm'][k][0]:.2f}" for k in ('mount','pod','arm','wire')},
                          maxoffset=f"{max(abs(r['offset_mm']) for r in balance['scenarios']):.3f}",
                          before=f"{before['total_g']:.1f} g，X_COM = {before['X_com']:.3f} mm",
                          hover=f"{heavy['total_g']*.00981/2:.2f}",stls=str(len(check('stl'))),
                          lever=f"{gap:.3f}",wire=f"{min(holder['wire_gap_mm'].values()):.3f}",
                          tip=f"{holder['retainer_3g']['tip_mm']:.3f}",stress=f"{holder['retainer_3g']['bending_MPa']:.3f}",
                          parts=str(assembly['step_solids']),endpoint=f"{anim['max_endpoint_error_mm']:.5f}",
                          nodes=str(sum(q['nodes'] for q in bay['domains'])),tets=str(sum(q['tets'] for q in bay['domains']))).items():
        doc=doc.replace('{{'+tag+'}}',str(value))
    minima=harness['min_bend_radius_by_class_mm']
    wiring=f"""### 后舱走线与净距

A3 和 B1 之间的跳线沿 −Y 出孔，在下排外侧回弯。B3 至 C1 的跳线沿两排之间的空隙转入上排。这两根跳线的最小弯曲半径分别为 {bends['gA3 → gB1']['min_bend_radius_mm']:.2f} 和 {bends['gB3 → gC1']['min_bend_radius_mm']:.2f} mm。两路 XT60 绕过压盖螺钉，从 +Y 侧接入分线器。UBEC 输入和分电支路沿顶盖上方分层横跨，光流线从防撞架外侧绕到底托。

[线束检查](checks/fit.json)从 Blender 读回 {len(bends)} 条线路，逐对检测 {harness['wire_pair_count']:,} 组完整三角网格，包含端面。线间穿插和线束与结构件干涉均为 0。后舱中心线采用两端约束切向的 C² 三次样条，以连续三个截面中心的外接圆半径测量弯曲。细线最小 **{minima['thin']:.3f} mm**，粗电源线最小 **{minima['power']:.3f} mm**，验收下限分别为 4 和 8 mm。

"""
    doc=doc.replace('### 换电',wiring+'### 换电')
    doc=doc.replace('![WAGO 四格卡座、压条、后壳锁紧与电池后抽]', '![WAGO 负极跳线、电池顶盖布线、卡座与换电]')
    margin=min(swap['rear_support_mm']['power_leads'].values())
    doc=doc.replace('11.94 mm。',f'{margin:.2f} mm。')
    assert '{{' not in doc
    (OUT/'README.md').write_text(doc)
    if any(wire_poses):print('Hip grid poses contacting fixed leads (L/R):',wire_poses)
    print('Print release',gates,flush=True)
    if blockers:raise SystemExit('NO GO: '+', '.join(blockers))

if __name__=='__main__':report()
