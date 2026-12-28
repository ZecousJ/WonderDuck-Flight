#!/usr/bin/env python3
"""Batch voice-cloned TTS synthesis using Qwen3-TTS (CUDA PyTorch batched or macOS MLX) + SenseVoice ASR QC.

Usage:
  python synth_qwen.py --jobs jobs.json --out-dir build/voice_qwen \
      --ref-audio /path/to/voice_ref.wav --ref-text /path/to/voice_ref.txt \
      [--model Qwen/Qwen3-TTS-12Hz-1.7B-Base] [--sensevoice /path/to/sensevoice] \
      [--redo-ids id1,id2] [--seeds 11,12,13] [--batch-size 4]

jobs.json format: [{"id": "<hash>", "raw": "<subtitle text>", "say": "<spoken text>"}, ...]
"""
import argparse
import difflib
import json
import os
import re
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import soundfile as sf

CN_DIGITS = "零一二三四五六七八九"


def int_to_cn(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + int_to_cn(-n)
    if n >= 10000:
        w, rem = divmod(n, 10000)
        head = int_to_cn(w) + "万"
        if rem == 0:
            return head
        return head + ("零" if rem < 1000 else "") + int_to_cn(rem)
    units = [(1000, "千"), (100, "百"), (10, "十"), (1, "")]
    out = []
    zero = False
    for u, sym in units:
        d, n = divmod(n, u)
        if d:
            if zero and out:
                out.append("零")
            zero = False
            if not (u == 10 and d == 1 and not out):
                out.append(CN_DIGITS[d])
            out.append(sym)
        elif out:
            zero = True
    return "".join(out)


def num_to_cn_text(s: str) -> str:
    def _dec(m):
        a, b = m.group(1), m.group(2)
        return int_to_cn(int(a)) + "点" + "".join(CN_DIGITS[int(c)] for c in b)

    def _int(m):
        tok = m.group(0)
        if len(tok) > 1 and tok.startswith("0"):
            return "".join(CN_DIGITS[int(c)] for c in tok)
        val = int(tok)
        if val > 999999:
            return "".join(CN_DIGITS[int(c)] for c in tok)
        return int_to_cn(val)

    s = re.sub(r"(\d+)\.(\d+)", _dec, s)
    s = re.sub(r"\d+", _int, s)
    return s


def norm_for_sim(s: str) -> str:
    s = num_to_cn_text(s or "")
    s = s.replace("两", "二").replace("×", "乘")
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s).lower()


def sim_score(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_for_sim(a), norm_for_sim(b), autojunk=False).ratio()


def char_count(s: str) -> float:
    return sum(c > "\u4e00" for c in s) + sum(c.isascii() and c.isalnum() for c in s) * 0.6


def load_asr(sensevoice_dir: str):
    if not sensevoice_dir or not os.path.exists(os.path.join(sensevoice_dir, "model.int8.onnx")):
        return None
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=os.path.join(sensevoice_dir, "model.int8.onnx"),
        tokens=os.path.join(sensevoice_dir, "tokens.txt"),
        language="zh",
        use_itn=False,
        num_threads=4,
    )

    def hear(x: np.ndarray, sr: int) -> str:
        stream = rec.create_stream()
        stream.accept_waveform(sr, np.asarray(x, np.float32))
        rec.decode_stream(stream)
        return stream.result.text

    return hear


def load_tts(model_path: str, ref_audio: str, ref_text: str):
    if sys.platform == "darwin":
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        print(f"[qwen_tts] Loading MLX model: {model_path}", flush=True)
        model = load_model(model_path)
        sr = int(model.sample_rate)

        def speak_batch(texts, seed: int, max_sec: float):
            out = []
            for text in texts:
                mx.random.seed(seed)
                res = list(
                    model.generate(
                        text=text,
                        ref_audio=ref_audio,
                        ref_text=ref_text,
                        lang_code="Chinese",
                        max_tokens=int(12.5 * max_sec),
                    )
                )
                wav = np.concatenate([np.array(r.audio, dtype=np.float32) for r in res]) if res else np.zeros(1, dtype=np.float32)
                out.append(wav)
            return out, sr

        return speak_batch, False

    import torch
    from qwen_tts import Qwen3TTSModel

    cu = torch.cuda.is_available()
    print(f"[qwen_tts] Loading PyTorch model: {model_path} (cuda={cu})", flush=True)
    if not cu:
        torch.set_num_threads(int(os.environ.get("THREADS", max(1, (os.cpu_count() or 4) // 2))))
    load_kwargs = {
        "device_map": "cuda:0" if cu else "cpu",
        "dtype": torch.bfloat16 if cu else torch.float32,
    }
    if cu:
        load_kwargs["attn_implementation"] = "sdpa"
    try:
        model = Qwen3TTSModel.from_pretrained(model_path, **load_kwargs)
    except Exception as e:
        print(f"[qwen_tts] SDPA load fallback ({e}), retrying default attention", flush=True)
        load_kwargs.pop("attn_implementation", None)
        model = Qwen3TTSModel.from_pretrained(model_path, **load_kwargs)

    prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
    prompt_item = prompt[0] if isinstance(prompt, list) else prompt

    def speak_batch(texts, seed: int, max_sec: float):
        torch.manual_seed(seed)
        if cu:
            torch.cuda.manual_seed_all(seed)
        n = len(texts)
        if n == 1:
            wavs, sr = model.generate_voice_clone(
                text=texts[0],
                language="Chinese",
                voice_clone_prompt=prompt,
                max_new_tokens=int(12.5 * max_sec),
            )
        else:
            wavs, sr = model.generate_voice_clone(
                text=texts,
                language=["Chinese"] * n,
                voice_clone_prompt=[prompt_item] * n,
                max_new_tokens=int(12.5 * max_sec),
            )
        return [np.asarray(w, dtype=np.float32) for w in wavs], int(sr)

    return speak_batch, cu


def eval_take(wav: np.ndarray, sr: int, raw: str, say: str, hear):
    wav = np.asarray(wav, np.float32).reshape(-1)
    nz = np.where(np.abs(wav) > 0.01)[0]
    if not len(nz):
        return None
    pad_pre = int(sr * 0.05)
    pad_post = int(sr * 0.10)
    wav = wav[max(0, nz[0] - pad_pre):min(len(wav), nz[-1] + pad_post)]
    dur = len(wav) / sr
    nch = max(1.0, char_count(say))
    sp = nch / max(0.25, dur - 0.15)
    h = hear(wav, sr) if hear else ""
    q = max(sim_score(say, h), sim_score(raw, h)) if hear else 1.0
    sc = q - 0.05 * max(0.0, abs(sp - 5.8) - 0.7)
    return (sc, q, sp, dur, h, wav, sr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-audio", required=True)
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--sensevoice", default="")
    ap.add_argument("--redo-ids", default="")
    ap.add_argument("--seeds", default="11,12,13")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = json.load(open(args.jobs, encoding="utf8"))
    ref_text = open(args.ref_text, encoding="utf8").read().strip() if os.path.isfile(args.ref_text) else args.ref_text.strip()
    redo_set = {x.strip() for x in args.redo_ids.split(",") if x.strip()}
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    pending = [
        j for j in jobs
        if (j["id"] in redo_set) or (not os.path.exists(os.path.join(args.out_dir, f"{j['id']}.wav")))
    ]
    print(f"[qwen_tts] Total jobs={len(jobs)}, pending={len(pending)}, seeds={seeds}, bs={args.batch_size}", flush=True)
    if not pending:
        return

    t_load = time.time()
    speak_batch, is_cuda = load_tts(args.model, args.ref_audio, ref_text)
    hear = load_asr(args.sensevoice)
    bs = max(1, args.batch_size) if is_cuda else 1
    print(f"[qwen_tts] Ready in {time.time() - t_load:.1f}s (asr={'on' if hear else 'off'}, bs={bs})", flush=True)

    prog_path = os.path.join(args.out_dir, "progress.txt")
    rep_path = os.path.join(args.out_dir, "report.json")
    report = json.load(open(rep_path, encoding="utf8")) if os.path.exists(rep_path) else {}

    def log(msg: str):
        print(msg, flush=True)
        with open(prog_path, "a", encoding="utf8") as fp:
            fp.write(msg + "\n")

    t_all = time.time()
    best_map = {}  # id -> (sc, q, sp, dur, h, wav, sr, sd)
    todo = list(pending)

    for r_idx, sd in enumerate(seeds, 1):
        if not todo:
            break
        # Sort by spoken length so sentences in the same batch have similar duration (minimal padding overhead)
        todo_sorted = sorted(todo, key=lambda j: char_count(j["say"]))
        next_todo = []
        log(f"--- Round {r_idx}/{len(seeds)} (seed={sd}): {len(todo_sorted)} items, bs={bs} ---")
        i = 0
        while i < len(todo_sorted):
            chunk = todo_sorted[i:i + bs]
            max_nch = max(char_count(j["say"]) for j in chunk)
            max_sec = max(4.0, max_nch / 2.8 + 3.5)
            t0 = time.time()
            try:
                wavs, sr = speak_batch([j["say"] for j in chunk], sd, max_sec)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and len(chunk) > 1:
                    import torch
                    torch.cuda.empty_cache()
                    bs = max(1, len(chunk) // 2)
                    log(f"[OOM] reducing batch size to {bs} and retrying")
                    continue
                raise
            dt = time.time() - t0
            for j, wav in zip(chunk, wavs):
                jid = j["id"]
                res = eval_take(wav, sr, j["raw"], j["say"], hear)
                if res is not None:
                    sc, q, sp, dur, h, w_trim, sr_out = res
                    prev = best_map.get(jid)
                    if prev is None or sc > prev[0]:
                        best_map[jid] = (sc, q, sp, dur, h, w_trim, sr_out, sd)
                        sf.write(os.path.join(args.out_dir, f"{jid}.wav"), w_trim, sr_out, subtype="PCM_16")
                        is_bad = (q < 0.88) or (not (4.2 <= sp <= 7.8))
                        report[jid] = {
                            "id": jid,
                            "raw": j["raw"],
                            "say": j["say"],
                            "hear": h,
                            "sim": round(q, 3),
                            "sp": round(sp, 2),
                            "dur": round(dur, 3),
                            "seed": sd,
                            "flagged": is_bad,
                        }
                cur = best_map.get(jid)
                if cur is None or not (cur[1] >= 0.93 and 4.6 <= cur[2] <= 7.4):
                    next_todo.append(j)
            i += len(chunk)
            done_good = len(pending) - len(next_todo) - (len(todo_sorted) - i)
            sims = [f"{best_map[j['id']][1]:.2f}" if j["id"] in best_map else "ERR" for j in chunk]
            log(f"[R{r_idx} {i}/{len(todo_sorted)}] batch={len(chunk)} dt={dt:.1f}s ({dt/len(chunk):.1f}s/sent) sims={sims} retry_so_far={len(next_todo)}")
            if i % (bs * 3) == 0 or i >= len(todo_sorted):
                json.dump(report, open(rep_path, "w", encoding="utf8"), ensure_ascii=False, indent=2)
        todo = next_todo

    json.dump(report, open(rep_path, "w", encoding="utf8"), ensure_ascii=False, indent=2)
    flagged = [j["id"] for j in pending if j["id"] not in report or report[j["id"]]["flagged"]]
    log(f"DONE {len(pending)} items in {(time.time() - t_all)/60:.1f} min; flagged={len(flagged)}: {flagged}")


if __name__ == "__main__":
    main()
