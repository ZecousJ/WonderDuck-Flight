#!/usr/bin/env bash
set -euo pipefail

# Sync WonderDuck 6S flight runtime, trained ONNX + policy.json assets, and MicoAir405v2 firmware
# to a WonderDuck RK3566 / RK3588 host (does NOT overwrite stock robotd or /etc/robot/).
#
# Usage:
#   ./deploy_to_robot.sh wonderduck@192.168.149.1
#   ./deploy_to_robot.sh hiwonder@192.168.149.1 /opt/robot/flight

ROBOT="${1:?Usage: $0 <user@robot-ip> [remote-dir]}"
REMOTE_DIR="${2:-/opt/robot/flight}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PKG_DIR/../.." && pwd)"
ASSETS_DIR="$REPO_ROOT/host/policies"
FC_BIN="$REPO_ROOT/firmware/micoair405v2_flight_node.bin"
FC_HEX="$REPO_ROOT/firmware/micoair405v2_flight_node.hex"
FC_BENCH_BIN="$REPO_ROOT/firmware/micoair405v2_bench_only_no_rc.bin"

ASSETS=("$ASSETS_DIR"/{policy.json,eso-wave.json,airframe.json,thrust_cal.json,ground.onnx,stand-loaded.onnx,heading-stand.onnx,glide-stand.onnx,touchdown-stand.onnx,post-rise.onnx,recover.onnx,spacewalk.onnx})
OPTIONAL_SIT_MODEL="$ASSETS_DIR/sit-to-stand.onnx"
if test -s "$OPTIONAL_SIT_MODEL"; then
  ASSETS+=("$OPTIONAL_SIT_MODEL")
else
  echo "[deploy] NOTE: Optional sit-to-stand.onnx not found in $ASSETS_DIR (pure-ground standup will fall back to soft homing)."
fi
FIRMWARE=("$FC_BIN" "$FC_HEX" "$FC_BENCH_BIN")
for item in "${ASSETS[@]}" "${FIRMWARE[@]}"; do
  test -s "$item" || { echo "[deploy] Missing or empty: $item" >&2; exit 1; }
done

echo "[deploy] Checking the robot's service interpreter ..."
ssh "$ROBOT" "/usr/bin/python3 -c 'import numpy, onnxruntime; print(onnxruntime.__version__)'"

echo "[deploy] Preparing $ROBOT:$REMOTE_DIR ..."
ssh "$ROBOT" "sudo mkdir -p '$REMOTE_DIR/assets' '$REMOTE_DIR/firmware' && sudo chown -R \$(id -un):\$(id -gn) '$REMOTE_DIR'"

echo "[deploy] Syncing wonderduck_flight Python package ..."
rsync -av --delete \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
  "$PKG_DIR/wonderduck_flight" "$PKG_DIR/pyproject.toml" "$PKG_DIR/systemd" \
  "$ROBOT:$REMOTE_DIR/"

echo "[deploy] Syncing trained policies (8 ONNX files, policy.json, eso-wave.json, airframe.json, and thrust_cal.json) ..."
rsync -av "${ASSETS[@]}" "$ROBOT:$REMOTE_DIR/assets/"

echo "[deploy] Testing all policies on target CPU without I/O ..."
ssh "$ROBOT" "cd '$REMOTE_DIR' && /usr/bin/python3 -B -m wonderduck_flight.check_models assets"

echo "[deploy] Copying compiled MicoAir405v2 Flight Node v3.1 firmware (.bin / .hex / bench-only .bin) ..."
scp "${FIRMWARE[@]}" "$ROBOT:$REMOTE_DIR/firmware/"

echo "[deploy] Transfer complete. Firmware and systemd units are staged only."
echo "XT60 1-to-3 splitter: disconnect and insulate both ESC power branches. Use the control branch only. No powered runs, thrust sweeps or liftoff."
echo "For bench use without RC, select micoair405v2_bench_only_no_rc.bin."
echo "Flight firmware requires UART1 ELRS/CRSF CH5. The PWM cap does not limit current."
echo "The mass default is the CAD estimate. Use the assembled mass in kg for --mass-kg."
echo ""
echo "On the robot (Hiwonder RK3566 USB-C OTG port -> C-to-C cable -> MicoAir405v2 rear USB-C):"
echo "  0. Switch RK3566 USB-C port to host mode (also done automatically by systemd units):"
echo "     echo host | sudo tee /sys/devices/platform/fe8a0000.usb2-phy/otg_mode"
echo "  1. Verify CDC device: ls -l /dev/ttyACM* /dev/serial/by-id/*"
echo "  2. Read telemetry: PYTHONPATH=$REMOTE_DIR python3 -m wonderduck_flight status --once"
echo "  3. With clear servo travel and ESC power disconnected:"
echo "     PYTHONPATH=$REMOTE_DIR python3 -m wonderduck_flight bench-check --spin-pct 0"
echo "  (Legacy I2C fallback: add --i2c-bus 3 or --i2c-bus 5)"
