"""Twin 7 in, open cantilevers. Trunk frame coordinates in millimetres."""
from pathlib import Path
import json, os, math, re
import numpy as np
D=Path(__file__).resolve().parents[1]
ROOT=D.parent
TMP=Path(os.environ['TMPD'])
CFG=json.loads((ROOT/'cad/parts.json').read_text())
X,OLD_Y,OLD_Z=np.multiply(CFG['axis_m'],1000.)
Y,Z=190.,95.
R=88.9
BELL_R=35.33/2
MOUNT=153.
HUB=MOUNT+21.7+3.75
PITCH=19.
AZ={'L':-14,'R':14}
def sign(tag):return 1 if tag=='L' else -1
def removed(n,g=''):
    return n.startswith(('EDF_rotor_','EDF_reference_','05_clamp_','fixing_edf_','nut_edf_',
        '04_yoke_','04c_bearing_cap_','nut_bearingcap_','fixing_bearingcap_','pivot_pin_',
        'nut_pivot_lock_inboard_','fixing_pivot_lock_inboard_')) or g.startswith(('Wire • Fan','Wire • Tilt','Harness • clips'))
def moved(n,g=''):
    side=1 if re.search('(?:_| )L(?:_|$)',n) else -1
    if n.startswith('bearing_inboard_'):return (0,side*90.5,Z-OLD_Z)
    if n.startswith('bearing_outboard_'):return (0,side*(-9.4),Z-OLD_Z)
    if n.startswith(('nut_pivot_lock_outboard','fixing_pivot_lock_outboard')):return (0,side*(185.-170.),Z-OLD_Z)
    if g.startswith(('Harness • HX-08LCM','HX • ')):
        side=1 if g.endswith('L') else -1
        return (0,-side*341.82,Z-OLD_Z)
    if n.startswith(('04b_servo_mount_','06_horn_','fixing_hub_','washer_hub_','nut_hub_',
        'donor_horn_','fixing_horn_','tilt_servo_','09_servo_cover_','fixing_servocap_','fixing_servo_',
        'nut_carrier_','fixing_carrier_')):
        return (0,-side*341.82,Z-OLD_Z)
    return (0.,0.,0.)
def original(include_body=True):
    book=json.loads((TMP/'base.json').read_text())
    mesh=np.load(TMP/'base.npz')
    v=mesh['v'];f=mesh['f'];i=j=0
    for k,grp,n,c,role in book:
        if not removed(k,grp) and k not in ('01_saddle','cf_beam_spar') and not stock_body(k,grp):
            shift=moved(k,grp)
            if role in ('L','R') and abs(shift[1])>300:role='LR'[role=='L']
            yield k,grp,role,v[i:i+n]+np.array(shift,dtype=np.float32),f[j:j+c]
        i+=n;j+=c
    for n in ['01_shoulder','CF328']+SKIDS+['seat_'+k for k in SEATS]+([n for n,mat in json.load(open(TMP/'torso.json'))] if include_body else []):
        z=np.load(TMP/(n+'.npz'))
        yield n,'Mount','core',z['v'],z['f']
SPAR_X=X-41
SPAR_LENGTH=328.
BASE_REMOVE=(1440,1441,1946,1947,1948,1949,1950,1951,1954,1955,1956,1965,1958)
SEATS={
  'L1':(1915,-14.66882,25.50226,26.83030),
  'L2':(1906,3.33118,25.50226,26.83031),
  'R1':(1924,-14.66882,-25.49774,26.83030),
  'R2':(1929,3.33118,-25.49774,26.83031),
  'L3':(1901,-14.66882,9.50226,28.33030),
  'R3':(1902,-14.66882,-9.49774,28.33030)
}
def back_mount(n):
    return n=='11_frame_bridge' or n.startswith(('fixing_saddle_','fixing_frame_','nut_saddle_'))
def stock_body(n,g):
    return g=='Scene Collection' and (n.startswith(('p_trunk_base_', 'visual_trunk_base_')))

SKIDS=['skid_'+end+'_'+side for end in ('front','rear') for side in 'LR']
