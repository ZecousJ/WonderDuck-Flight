"""从最新 STEP 导出 282 个独立零件。复用 design/export_t7_guide_assets.py，只改输出位置。"""
import sys
from pathlib import Path
R=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(R/'design'))
import export_t7_guide_assets as e
B=R/'tutorial/video/build'
e.OUT_GLB=B/'pack.glb'; e.OUT_MANIFEST=B/'manifest.json'
e.main()
