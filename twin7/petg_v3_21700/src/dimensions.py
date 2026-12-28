from layout import X as BASE_X
DX=-16.0
X=BASE_X+DX
CX,CZ=-73.5+DX,59.25
CLAMPS=(63.,94.,126.)
BOLTS=(CX-10.6,CX+10.6)
LOCKS=(184.5,194.5)
# XING2 2809: 4x M3 on a 19 mm bolt circle at 45 deg (maker's drawing), so 13.435 mm between neighbours.
MOTOR_PCD=19.
MOTOR_BOLT=MOTOR_PCD/8**.5
ANCHORS=((-37.,39.,59.5,12,50.5),(-63.,17.,62.5,16,49.1))
PACK='battery_6S1P_21700'
FRONT=-71.
BAY=(48.,80.,70.)
def wing(k):
    return k.startswith(('04','05','06','09','fixing_yoke','nut_yoke','nut_carrier','fixing_carrier',
        'tilt_servo','fixing_servo','bearing','fixing_hub','washer_hub','nut_hub','donor_horn','fixing_horn',
        'T7_mount','ESC_','band_','CF328','pin_','motor_','ear_','lock','d_nut','cap','clamp','tie',
        'prop_','nut_L','nut_R','Arc_'))

WAGO={'A':(-91.8,-12),'B':(-113,-12),'C':(-91.8,12),'+':(-113,12)}
WAGO_POST_X=-127.5
WAGO_GRAMS=2.527

NECK={'top':(19.99,44.66),'rear':(14.99,39.66)}
NECK_FACE={'L':19.36,'R':19.36}
NECK_THICK=4.28
NECK_ANCHOR=(-11.,63.5)
REUSED=()
NECK_SEAT=NECK_FACE['L']+NECK_THICK

# Controller pod, lowered in front of X = -61 for the head sweep and the round USB-C lead.
POD_DROP=4.
POD_CUT=81.
LID_BREAK=-61.
LID_MID=89.5
LID_LIP=86.3

# MTF-02P plug opening in the +Y rail of 03. The socket spans 4.3-11.2 mm from the front board edge.
FLOW_PLUG=(-92.,-81.)  # 2.0 mm stays between this opening and the tie slot
