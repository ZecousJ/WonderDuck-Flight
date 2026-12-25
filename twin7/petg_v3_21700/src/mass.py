"""Skin volume estimate by odd-even scan conversion and inner offset."""
from source import *
from numba import njit
from scipy.ndimage import distance_transform_edt
from test_fit import part

@njit
def fill(points,faces,grid):
    for row in faces:
        x,y,z=points[row[0]]
        u,v,w=points[row[1]]
        a,b,c=points[row[2]]
        det=(u-x)*(b-y)-(a-x)*(v-y)
        if abs(det)<1e-10:continue
        for i in range(math.ceil(min(x,u,a)),math.floor(max(x,u,a))+1):
            for j in range(math.ceil(min(y,v,b)),math.floor(max(y,v,b))+1):
                t=((i-x)*(b-y)-(j-y)*(a-x))/det
                q=((j-y)*(u-x)-(i-x)*(v-y))/det
                if t>=0 and q>=0 and t+q<=1:
                    grid[i,j,math.ceil(z+t*(w-z)+q*(c-z))]^=1
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            for k in range(1,grid.shape[2]):grid[i,j,k]^=grid[i,j,k-1]

def ratio(m,axis):
    pitch=.35
    v=m.vertices/pitch
    p=v-v.min(0)+[1.231,1.437,1.611]
    grid=np.zeros(np.ceil(p.max(0)).astype(int)+2,np.uint8)
    fill(p,m.faces,grid)
    skin=np.full(3,1.6)
    skin[axis]=1.
    core=distance_transform_edt(grid,sampling=pitch/skin)>1
    def center(a):
        return np.array([np.arange(n)@a.sum(axis=tuple(j for j in range(3) if j!=i)) for i,n in enumerate(a.shape)])/a.sum()
    fraction=.75*core.sum()/grid.sum()
    delta=(center(grid)-center(core))*pitch*fraction/(1-fraction) if fraction else np.zeros(3)
    return 1-fraction,delta

from dimensions import *
from modules import ESC_GRAMS
robot=json.load(open(ROOT/'results/mass.json'))
book={p['name']:p['mass_kg']*1000 for p in CFG['parts']}
stock=json.load(open(ROOT/'cad/analysis/petg-slicing.json'))['items']
def measured(k,v):
    if k.startswith('WAGO_'):return WAGO_GRAMS
    if k.startswith('ESC_'):return ESC_GRAMS
    if k.startswith('motor_'):return 62.
    if k.startswith('prop_'):return 8.
    if k.startswith(('band_','tie','UBEC_tie','MTF_strap')):return v*.00114
    if k=='CF328':return v*.00155
    if k in book and not k.startswith(('fixing_carrier','fixing_rear_shell','nut_rear_shell')):return book[k]
    assert k.startswith(('fixing_','nut_','pin_','seat_','clamp_','ear_','back_','d_nut','lock','T7_mount')),k
    return v*.00785

def run():
    data=json.load(open(TMP/'installed.json'))
    old=json.load(open(TMP/'source.json'))
    parts={}
    for k in json.load(open(OUT/'checks/assembly.json'))['printed_mm3']:
        axis=0 if k.startswith('04_') else 1 if k.startswith(('04d','05_','skid','wago_retainer','neck_ear','04b','06_horn_plate','09_')) else 2
        f,delta=ratio(part(k),axis)
        g=data[k]['volume']*.00127
        parts[k]=dict(solid_g=g,sliced_g=g*f,fill_ratio=f,centroid_shift_mm=delta.tolist(),build_axis='XYZ'[axis])
        print(k,round(g*f,2),flush=True)
    def ledger(sliced,original=False,untrimmed=False):
        rows={'OEM_HOME':(robot['catalog_robot_mass_kg']*1000,robot['duck_home_com_mm']),'harness_RX_allowance':(100. if original else 100.-len(WAGO)*WAGO_GRAMS,[-39.,0.,47.])}
        for k,b in (old if original else data).items():
            if k.startswith(('battery_GNB',PACK)):continue
            v=b['volume']
            p=np.array(b['center'])
            if original and k.startswith(('04b_', '06_horn_plate', '09_')):
                g=stock[k+'.stl']['part_g'] if sliced else v*.00127
            elif k in parts or k=='01_shoulder':
                r=parts['01_saddle' if k=='01_shoulder' else k]
                if (original or untrimmed) and k=='02_short_beam' or original and k.startswith(('01','03','10','11','13','skid')):
                    v=old[k]['volume']
                    p=np.array(old[k]['center'])
                    f,d=ratio(mesh(read(k),'old_'+k),'XYZ'.index(r['build_axis'])) if sliced else (1.,np.zeros(3))
                    g=v*.00127*f
                    p+=d
                else:
                    g=r['sliced_g' if sliced else 'solid_g']
                    if sliced:p+=r['centroid_shift_mm']
            else:g=measured(k,v)
            if untrimmed and wing(k):p[0]-=DX
            rows[k]=(g,p.tolist())
        return rows
    def weigh(rows,pack,pos):
        mass=sum(g for g,p in rows.values())+pack
        com=(sum(g*np.array(p) for g,p in rows.values())+pack*np.array(pos))/mass
        return dict(total_g=mass,com_mm=com.tolist(),X_com=com[0])
    scenarios=[];ledgers={};baseline={}
    for mode in ('sliced','solid'):
        sliced=mode=='sliced'
        ledgers[mode]=rows=ledger(sliced)
        pre=ledger(sliced,untrimmed=True)
        original=ledger(sliced,original=True)
        baseline[mode]={g:weigh(original,g,old['battery_GNB_6S_2200_100C']['center']) for g in (341,357)}
        for g in (435,465):
            pos=data[PACK]['center']
            before=weigh(pre,g,pos)
            after=weigh(rows,g,pos)
            thrust=[579,794,1094,1432,1722,2092]
            watts=[119.7,185.63,280.84,406.3,549.62,715.28]
            power=2*np.interp(after['total_g']/2,thrust,watts)+8
            r=dict(printing=mode,battery_g=g,**after,X_axis=X,offset_mm=after['X_com']-X,
                before_trim=before,original_axis_offset_mm=before['X_com']-BASE_X,
                hover_W=power,hover_A_at_21p6V=power/21.6,
                bench_TWR=2*thrust[-1]/after['total_g'],TWR_45A_21p6V=2*np.interp((45*21.6-8)/2,watts,thrust)/after['total_g'],
                hover_minutes={str(ah):60*.8*21.6*ah/power for ah in (4,4.5,5)})
            print(mode,g,after,r['offset_mm'],flush=True)
            scenarios.append(r)
    comparison=json.load(open(ROOT/'cad/analysis/balance.json'))
    result=dict(original_axis_mm=BASE_X,axis_shift_mm=DX,X_axis=X,scenarios=scenarios,petg_v2_softpack=baseline,
        reference_EDF_188g_each={k:comparison[k] for k in ('assembly_kg','integrated_com_mm')},
        assumptions='HOME, neutral tilt. Two 62 g motors and 8 g props. GF7040 static thrust interpolated by input power, 8 W auxiliary, 80% usable. Bench maximum excludes pack limits.',
        ledger_g_mm=ledgers,battery_center_mm=data[PACK]['center'])
    (OUT/'checks/balance.json').write_text(json.dumps(result,indent=2))
    (OUT/'checks/mass.json').write_text(json.dumps(dict(parts=parts,voxel_mm=.35,wall_mm=1.6,skin_mm=1.,infill=.25),indent=2))
    assert max(abs(r['offset_mm']) for r in scenarios)<=1.5
if __name__=='__main__':run()
