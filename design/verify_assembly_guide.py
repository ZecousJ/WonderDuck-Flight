#!/usr/bin/env python3
"""Verify completeness, BOM reconciliation, links, and visual integrity of Twin-7 tutorial deliverables."""
from __future__ import annotations

import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "tutorial" / "组装图文教程.md"
WIRING_HTML = ROOT / "tutorial" / "wonderduck_6s_wiring_diagram.html"
IMAGES_DIR = ROOT / "tutorial" / "images"
MANIFEST_JSON = ROOT / "design" / "t7_guide_manifest.json"
BOM_DELTA = ROOT / "twin7" / "petg_v3_21700" / "checks" / "bom_delta.json"
ORDER_ZIP = ROOT / "twin7" / "petg_v3_21700" / "WonderDuck-T7-PETG-v3-21700-打样包.zip"

EXPECTED_STEP_IMAGES = [
    "step00_overview.png",
    "step01_bridge_saddle_bay.png",
    "step02_bay_accessories.png",
    "step02b_wago_holder.png",
    "step02w_wiring_of_ubec_wago.png",
    "step03_beam_tube_arms.png",
    "step03b_beam_to_frame.png",
    "step03w_wiring_esc_power.png",
    "step04_controller_bay.png",
    "step04w_wiring_fc_bay.png",
    "step05_outboard_ear_shoe.png",
    "step06_coupler_stack.png",
    "step06b_servo_mount_cover.png",
    "step06w_wiring_tilt_bus.png",
    "step07_motor_guard_prop.png",
    "step07w_wiring_motor_phase.png",
    "step08_oem_3points.png",
    "step08b_neck_ears.png",
    "step09_lid_usbc_harness.png",
    "step09w_wiring_cross_head_bench.png",
    "step10_battery_shell_swap.png",
]

DEPRECATED_TERMS = [
    "70 mm Pro",
    "PowerFun",
    "DoBoFo",
    "QS8-S",
    "Skywalker",
    "GNB2200",
    "VHB",
    "05_clamp",
    "04_yoke",
    "02_sliding_beam",
    "M2×6 右前耳",
    "6×6",
    "胶接",
    "Pico H",
    "X-Cross 50A",
    "铝合金转接架",
    "FPC USB-C",
    "双 90° 超软 FPC",
    "48.9°",
    "6.4°",
]

# Expected DIN 934 hex nuts per step (step_num, thread) -> count
EXPECTED_NUTS_BY_STEP = Counter(
    {
        (1, "M3"): 12,
        (1, "M2.5"): 2,
        (2, "M3"): 12,
        (3, "M3"): 18,
        (3, "M2.5"): 4,
        (4, "M3"): 4,
        (4, "M2.5"): 6,
        (5, "M3"): 8,
        (6, "M3"): 12,
    }
)


def main() -> int:
    errors: list[str] = []

    if not GUIDE.exists():
        print(f"FAIL: missing {GUIDE}")
        return 1
    if not WIRING_HTML.exists():
        print(f"FAIL: missing {WIRING_HTML}")
        return 1

    text = GUIDE.read_text(encoding="utf-8")
    html_text = WIRING_HTML.read_text(encoding="utf-8")
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    bom = json.loads(BOM_DELTA.read_text(encoding="utf-8"))

    # 1. Verify the 21 Twin-7 step PNG images: exact set, 1600x1000, >50 KB, dual-viewport variance > 180.
    actual_step_pngs = sorted(p.name for p in IMAGES_DIR.glob("step*.png"))
    if actual_step_pngs != sorted(EXPECTED_STEP_IMAGES):
        errors.append(
            f"Step image set mismatch: expected {len(EXPECTED_STEP_IMAGES)}, got {actual_step_pngs}"
        )

    min_var = float("inf")
    min_kb = float("inf")
    for name in EXPECTED_STEP_IMAGES:
        p = IMAGES_DIR / name
        if not p.exists():
            errors.append(f"Missing image: {p}")
            continue
        size_kb = p.stat().st_size / 1024.0
        min_kb = min(min_kb, size_kb)
        if size_kb <= 50.0:
            errors.append(f"Image too small ({size_kb:.1f} KB): {name}")
        with Image.open(p) as im:
            if im.format != "PNG":
                errors.append(f"Not PNG: {name}")
            if im.size != (1600, 1000):
                errors.append(f"Wrong resolution for {name}: {im.size}, expected (1600, 1000)")
            gray = np.asarray(im.convert("L"), dtype=np.float32)
            left, right = (float(gray[250:760, x + 8 : x + 752].var()) for x in (32, 808))
            print(f"{name:36} {im.width}×{im.height}  {size_kb:6.1f} KiB  L={left:6.1f}  R={right:6.1f}")
            var = min(left, right)
            min_var = min(min_var, var)
            if var <= 180.0:
                errors.append(f"Low viewport variance ({var:.1f}) in {name}")

    # 2. Verify all relative markdown links resolve on disk and all 21 PNGs are embedded.
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    referenced_images: set[str] = set()
    for target in link_re.findall(text):
        if target.startswith(("http://", "https://", "#")):
            continue
        clean_target = target.split("#", 1)[0].split("?", 1)[0]
        resolved = (GUIDE.parent / clean_target).resolve()
        if not resolved.exists():
            errors.append(f"Broken relative link in tutorial: {target}")
        if clean_target.startswith("images/") and clean_target.endswith(".png"):
            referenced_images.add(Path(clean_target).name)

    missing_refs = sorted(set(EXPECTED_STEP_IMAGES) - referenced_images)
    if missing_refs:
        errors.append(f"Unreferenced step images in tutorial: {missing_refs}")

    # 3. Verify Mermaid wiring graph block exists and covers core Twin-7 topology.
    if "```mermaid" not in text:
        errors.append("Missing Mermaid wiring diagram block")
    else:
        graph = text.split("```mermaid\n", 1)[1].split("\n```", 1)[0].splitlines()
        if graph[0].strip() != "flowchart LR":
            errors.append("Mermaid graph must begin with 'flowchart LR'")
        edges = [re.sub(r'\["[^"\n]+"\]|\|"[^"\n]+"\||\s+', "", ln) for ln in graph[1:] if ln.strip()]
        required_edges = {
            "BAT-->Y",
            "Y-->EL",
            "Y-->ER",
            "EL-->ML",
            "ER-->MR",
            "Y-->WP",
            "Y-->WA",
            "WP-->FC",
            "WA-->FC",
            "WP-->U",
            "WA-->U",
            "U-->BL",
            "FC-->EL",
            "FC-->ER",
            "WA-->EL",
            "WA-->ER",
            "FC<-->BL",
            "FC<-->OF",
            "RK<-->FC",
            "BL-->SPL",
            "SPL-->SL",
            "SPL-->SR",
        }
        if set(edges) != required_edges:
            errors.append(f"Mermaid topology mismatch: missing={required_edges - set(edges)}, extra={set(edges) - required_edges}")

    # 4. Split Steps 1..10 body vs Appendix.
    steps_body = text.split("## 附录", 1)[0]
    sections = re.split(r"^## 步骤 (\d+) · [^\n]*\n", steps_body, flags=re.M)
    step_nums = list(map(int, sections[1::2]))
    if step_nums != list(range(1, 11)):
        errors.append(f"Expected steps 1..10, got {step_nums}")

    # 4a. Printed STL parts (33/33 unique match against WonderDuck-T7-PETG-v3-21700-打样包.zip).
    with zipfile.ZipFile(ORDER_ZIP) as zf:
        expected_stls = sorted(Path(n).name for n in zf.namelist() if n.endswith(".stl"))
    assert len(expected_stls) == 33, f"Unexpected ZIP STL count {len(expected_stls)}"
    stl_counts = Counter(re.findall(r"`([A-Za-z0-9_-]+\.stl)`", steps_body))
    for stl in expected_stls:
        if stl_counts[stl] != 1:
            errors.append(f"STL {stl} count in steps = {stl_counts[stl]} (expected 1)")
    extra_stls = sorted(set(stl_counts) - set(expected_stls))
    if extra_stls:
        errors.append(f"Unexpected STL references in steps: {extra_stls}")

    # 4b. Fasteners (121/121 exact IDs and diameter×length match against manifest & bom_delta.json).
    expected_fasteners = {f["id"]: f for f in manifest["fasteners"]}
    bom_screws: set[str] = set()
    for k, v in bom["fasteners_from_zero"].items():
        if any(tok in k for tok in ("DIN 934", "垫片", "桨螺母", "绑带", "扎带")):
            continue
        bom_screws.update(v["parts"])
    assert len(expected_fasteners) == 121 and set(expected_fasteners) == bom_screws

    screw_table_re = re.compile(r"^\|\s*螺钉\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|$", re.M)
    seen_ids: Counter[str] = Counter()
    screw_qty_sum = 0
    for spec, qty_str, ids_col in screw_table_re.findall(steps_body):
        qty = int(qty_str)
        screw_qty_sum += qty
        ids = re.findall(r"`([^`]+)`", ids_col)
        if len(ids) != qty:
            errors.append(f"Screw row qty mismatch: spec={spec!r}, qty={qty}, parsed IDs={len(ids)}")
        for fid in ids:
            seen_ids[fid] += 1
            if fid not in expected_fasteners:
                errors.append(f"Unknown fastener ID in tutorial: {fid}")
                continue
            f = expected_fasteners[fid]
            needle = f"{f['nominal_diameter_mm']:g}×{f['underhead_length_mm']:g}"
            if not re.search(rf"(?:ST|M){re.escape(needle)}(?![\d.])", spec):
                errors.append(f"Spec mismatch for {fid}: table has {spec!r}, manifest requires {needle}")

    if screw_qty_sum != 121:
        errors.append(f"Total screw qty in step tables = {screw_qty_sum} (expected 121)")
    for fid in expected_fasteners:
        if seen_ids[fid] != 1:
            errors.append(f"Fastener ID {fid} count = {seen_ids[fid]} (expected 1)")

    # 4b'. Motor screws sit on the XING2 2809's Ø19 bolt circle (not a 19 mm square).
    for side in "LR":
        pts = [expected_fasteners[f"T7_mount_{side}{i}"]["seat_mm"][:2] for i in range(4)]
        cx, cy = (sum(p[k] for p in pts) / 4 for k in (0, 1))
        for p in pts:
            pcd = 2 * math.hypot(p[0] - cx, p[1] - cy)
            if abs(pcd - 19.0) > 0.05:
                errors.append(f"Motor screw bolt circle on {side} = {pcd:.2f} mm (expected 19.00)")

    # 4c. DIN 934 Hex nuts (66 M3 + 12 M2.5 = 78 total) checked per-step and globally.
    assert manifest["nut_m3_count"] == 66 and manifest["nut_m25_count"] == 12
    nut_table_re = re.compile(r"^\|\s*DIN 934\s*\|\s*(M3|M2\.5)\s*\|\s*(\d+)\s*\|", re.M)
    nut_totals: Counter[str] = Counter()
    actual_nuts_by_step: Counter[tuple[int, str]] = Counter()
    for step_s, section in zip(sections[1::2], sections[2::2]):
        step_n = int(step_s)
        for thread, qty_str in nut_table_re.findall(section):
            q = int(qty_str)
            nut_totals[thread] += q
            actual_nuts_by_step[(step_n, thread)] += q
        for names, qty_str in re.findall(r"^\| 打印件 \| ([^|]+) \| (\d+) \|", section, re.M):
            if len(re.findall(r"`[^`]+\.stl`", names)) != int(qty_str):
                errors.append(f"STL quantity mismatch in step {step_n}")

    if nut_totals["M3"] != 66 or nut_totals["M2.5"] != 12:
        errors.append(f"DIN 934 nut totals mismatch: {dict(nut_totals)} (expected M3=66, M2.5=12)")
    if actual_nuts_by_step != EXPECTED_NUTS_BY_STEP:
        errors.append(f"Per-step DIN 934 nuts mismatch: got {dict(actual_nuts_by_step)}")

    # 4d. Standard mechanical & electrical hardware rows check.
    for desc, pattern in [
        ("DIN 433 washer x8", r"^\|\s*平垫圈\s*\|\s*DIN 433 M3×6×0\.5[^|]*\|\s*8\s*\|"),
        ("F684ZZ bearing x4", r"^\|\s*轴承\s*\|[^|]*F684ZZ[^|]*\|\s*4\s*\|"),
        ("Ø4×60 D-shaft x2", r"^\|\s*钢轴\s*\|[^|]*Ø4×60 mm[^|]*\|\s*2\s*\|"),
        ("Ø4 steel coupler x2", r"^\|\s*钢法兰\s*\|[^|]*Ø4 mm[^|]*\|\s*2\s*\|"),
        ("328 mm square carbon tube x1", r"^\|\s*方碳管\s*\|[^|]*328 mm[^|]*\|\s*1\s*\|"),
        ("WAGO 221-413 x4", r"^\|\s*低流分电\s*\|[^|]*WAGO 221-413[^|]*\|\s*4\s*\|"),
        ("1 mm silicone pad x1", r"^\|\s*防滑缓冲垫\s*\|[^|]*100×100×1 mm[^|]*\|\s*1 张\s*\|"),
    ]:
        if not re.search(pattern, steps_body, re.M):
            errors.append(f"Missing required hardware row: {desc}")

    # 4e. Appendix reconciliation.
    suffix = text.partition("## 附录")[2].partition("## 已知限制")[0]
    appendix = dict(re.findall(r"^\| ([^|\n]+?) \| ([\d /]+) \|$", suffix, re.M))
    expected_appendix = {
        "打印件（PETG）": "33",
        "螺钉（含 8 颗顶丝与 3 颗原机 ST3×12）": "121",
        "DIN 934 六角螺母（M3 / M2.5）": "66 / 12",
        "DIN 433 平垫圈 / F684ZZ 轴承": "8 / 4",
        "Ø4×60 通体 D 轴 / Ø4 钢法兰 / M5 桨螺母": "2 / 2 / 2",
        "328 mm 方碳管 / 1 mm 硅胶片 / WAGO 221-413": "1 / 1 / 4",
        "电调绑带 / 2.5 mm 黑扎带 / 电池绑带": "4 / 7 / 1",
    }
    if appendix != expected_appendix:
        errors.append(f"Appendix table mismatch: got {appendix}")

    # 5. Deprecated terms guard across BOTH tutorial MD and interactive HTML.
    for term in DEPRECATED_TERMS:
        pat = rf"(?<![\d.]){re.escape(term)}" if term == "6×6" else re.escape(term)
        if re.search(pat, text):
            errors.append(f"Deprecated term found in tutorial MD: {term!r}")
        if re.search(pat, html_text):
            errors.append(f"Deprecated term found in wiring HTML: {term!r}")

    # 6. Verify all local image & anchor paths referenced inside wonderduck_6s_wiring_diagram.html exist on disk.
    for img_rel in re.findall(r"\['((?:wiring/)?[A-Za-z0-9_.-]+\.(?:png|jpg|webp))'", html_text):
        p = IMAGES_DIR / img_rel
        if not p.exists():
            errors.append(f"Missing image referenced in wiring HTML: images/{img_rel}")
    for href in re.findall(r'href="([^"]+)"', html_text):
        if href.startswith(("http://", "https://", "#")) or "${" in href:
            continue
        resolved = (WIRING_HTML.parent / href.split("#", 1)[0].split("?", 1)[0]).resolve()
        if not resolved.exists():
            errors.append(f"Broken relative href in wiring HTML: {href}")

    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        return 1

    print("\nVERIFICATION PASSED (ALL GATES GREEN):")
    print(f"  - Images: {len(EXPECTED_STEP_IMAGES)}/21 exact 1600×1000 PNGs (min size {min_kb:.1f} KiB, min viewport variance {min_var:.1f})")
    print(f"  - Printed STLs: {len(expected_stls)}/33 unique 1:1 match against print ZIP")
    print(f"  - Fasteners: {len(seen_ids)}/121 unique STEP IDs with exact diameter×length match")
    print(f"  - DIN 934 hex nuts: M3={nut_totals['M3']}, M2.5={nut_totals['M2.5']} (total {sum(nut_totals.values())}/78)")
    print("  - Standard hardware (8 washers, 4 bearings, 2 D-shafts, 2 flanges, 328 mm CF, 4 WAGO, 1 mm pad): OK")
    print("  - Mermaid topology, interactive HTML images/links, all relative links, and deprecated-term guard: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
