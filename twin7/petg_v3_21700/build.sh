#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p work views checks cad stl
export TMPDIR="$TMPD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

needs_build() {
    local output="$1" input
    shift
    for input in "$@"; do
        if [[ ! -s "$output" || "$input" -nt "$output" ]]; then return 0; fi
    done
    return 1
}
stage() {
    local target="$1" program="src/$2.py"
    shift 2
    if needs_build "$target" "$program" "$@"; then
        echo "$program"
        "$PY" "$program"
    fi
}
model=cad/T7-PETG-v3-21700.step
stock=(../petg_v2/cad/T7-PETG-v2.step ../../cad/backpack.step)
stage work/source.json source "${stock[@]}"
stage work/guard_L.brep rim
stage work/knots.npz route &
leads=$!
# Temporary meshes are disposable. Only mechanical inputs invalidate the STEP.
if needs_build "$model" src/assemble.py src/parts.py src/front.py src/rim.py src/dimensions.py src/source.py src/modules.py src/boards.json "${stock[@]}"; then
    "$PY" src/assemble.py
fi
common=("$model" cad/01_saddle.step cad/11_frame_bridge.step src/dimensions.py src/loadpath.py src/condense.c)
chain_inputs=("${common[@]}" cad/02_short_beam.step cad/neck_ear_L.step cad/neck_ear_R.step src/refine.py)
bay_inputs=("${common[@]}" cad/03_battery_shelf.step src/battery_bay_fea.py)
if needs_build checks/loadpath_fea.json "${chain_inputs[@]}" ||
   needs_build checks/battery_fea.json "${bay_inputs[@]}"; then
    clang -O3 -dynamiclib -framework Accelerate src/condense.c -o work/condense.dylib
fi
(
    if needs_build checks/loadpath_fea.json "${chain_inputs[@]}"; then
        "$PY" src/loadpath.py v22.2 v21.5 >checks/petg_v3_21700.log 2>&1
        "$PY" src/loadpath.py v2bounded >checks/petg_v3_21700-fine.log 2>&1
    fi
) &
chain=$!
if needs_build work/installed.json "$model"; then
    "$PY" - <<'PYTHON'
from source import OUT,TMP,cq,mesh,bounds,json
from dimensions import wing
data={}
for a,name,loc,_ in cq.Assembly.load(str(OUT/'cad/T7-PETG-v3-21700.step')):
    k=name.split('/')[-1].replace('Guard-','Arc_')
    b=a.located(loc)
    data[k]=dict(box=bounds(b).tolist(),volume=b.Volume(),center=b.Center().toTuple())
    if wing(k) or (OUT/'cad'/(k+'.step')).exists() or k.startswith('back_'):
        mesh(b,k)
expected=json.loads((OUT/'checks/assembly.json').read_text())['updated']
assert set(expected)==set(data),set(expected)^set(data)
(TMP/'installed.json').write_text(json.dumps(data))
PYTHON
fi
stage checks/guard.json guard_test cad/Guard-L.step
stage work/catalog.done catalog "$model" &
catalogue=$!
(stage checks/stl.json print_mesh "$model"; stage checks/walls.json walls checks/stl.json) &
prints=$!
stage checks/balance.json mass "$model" ../../results/mass.json ../../cad/parts.json &
mass=$!
(if needs_build checks/battery_fea.json "${bay_inputs[@]}"; then
    "$PY" src/battery_bay_fea.py >checks/battery_fea.log 2>&1
fi) &
battery=$!
wait "$leads"
stage checks/installation.json installation "$model" src/audit.py &
install=$!
stage checks/animation.json scene "$model" src/electrical.py src/motion.py src/animation.py src/motion.html work/knots.npz src/blenddata.py src/modules.py src/install_modules.py ../petg_v2/WonderDuck-T7-PETG-v2.blend ../../edf-studio/WonderDuck-70.blend
stage checks/sweep.json motion checks/animation.json &
sweep=$!
stage views/bottom.png render checks/animation.json &
images=$!
stage checks/oem.json oem checks/animation.json src/neck.py src/audit.py ../../design/home-frames.json ../../web/arena-wide/robot/wonderduck/kinematics.json
stage checks/assembly.json audit checks/animation.json
wait "$install"
stage checks/fit.json fit checks/animation.json
wait "$prints"
stage checks/wago_holder.json wago_holder checks/animation.json checks/installation.json
stage checks/battery_swap.json swap checks/animation.json
stage checks/head.json clearance checks/animation.json checks/oem.json src/electrical.py src/fit.py
for job in "$catalogue" "$battery" "$mass" "$images" "$sweep" "$chain"; do wait "$job"; done
"$PY" src/report.py
if [[ -f checks/release.json ]]; then find work -type f -delete; fi
