# Twin-7 装配教程视频

成片约 17 分钟，1080p，13 章，字幕已压入画面。文件超过 GitHub 单文件上限，放在 [Release](https://github.com/ZecousJ/WonderDuck-Flight/releases/tag/kit-v3-21700)，这里保留封面和字幕。

> Release 上目前是 2026-12-25 的版本，请用它附带的字幕。本目录的 `.srt` 和 `src/` 对应之后改用 Qwen3-TTS 配音的版本，两版时间轴不同。

模型为 2026-12-25 版 `twin7/petg_v3_21700`，包含 `03` 的光流插头缺口、机臂方孔清理和 XRotor 40A 电调。

## 重新制作

`src/` 是分镜、旁白和渲染代码。渲染还需要原机展示网格、字体和 three.js，这些不在本仓库。three.js 的目录用环境变量 `THREE_DIR` 指定。

改文案、镜头或动作：编辑 `src/storyboard.mjs`，然后在 `src/` 下依次执行

```bash
node voice.mjs            # 离线配音与时间线
node render.mjs beats .   # 可选：每段抽帧到 build/still
node render.mjs full 5    # 渲染，5 路并行
./finish.sh               # 合成 mp4 与 srt，响度统一到 -16 LUFS
```

CAD 更新后，先重跑 `src/export_pack.py`、`src/export_detail.py`（用法见文件头），并用 `src/check_paths.py` 复查装入路径。`build/` 里是中间文件，不入库。

## 配音

默认用 Qwen3-TTS 1.7B 克隆参考音色，再用 SenseVoice 识别质检。模型和参考音频不在本仓库，默认从 `~/video-kit` 读取，可用环境变量改：

| 变量 | 内容 | 默认 |
|---|---|---|
| `QWEN_KIT` | 下面各项的根目录 | `~/video-kit` |
| `QWEN_PYTHON` | 装好 TTS 依赖的 Python | `$QWEN_KIT/python/bin/python` |
| `QWEN_MODEL` | Qwen3-TTS 模型 | `$QWEN_KIT/models/tts` |
| `QWEN_REF_AUDIO` | 参考音频 | `$QWEN_KIT/voice/voice_ref.wav` |
| `QWEN_REF_TEXT` | 参考音频的文字稿 | `$QWEN_KIT/voice/voice_ref.txt` |
| `QWEN_SENSEVOICE` | SenseVoice 模型，没有时跳过质检 | `$QWEN_KIT/models/sensevoice` |

不想装这些，可以用 macOS 自带的婷婷：

```bash
TTS_ENGINE=tingting node voice.mjs
```
