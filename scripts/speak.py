# -*- coding: utf-8 -*-
"""心铃 TTS 一键推理: python speak.py "日文文本" [-o out.wav] [--gpt path] [--sovits path]"""
import os, sys, argparse, time
PROJECT = r"D:\Training\sakura-tts"
ROOT = os.path.join(PROJECT, "models", "GPT-SoVITS")
# absolutize relative paths before chdir
for i,v in enumerate(sys.argv):
    if v in ("-o","--out") and i+1<len(sys.argv) and not os.path.isabs(sys.argv[i+1]):
        sys.argv[i+1]=os.path.abspath(sys.argv[i+1])
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "GPT_SoVITS"))
os.environ.setdefault("version", "v2")
os.environ.setdefault("is_half", "True")
os.environ.setdefault("infer_device", "cuda")

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("-o", "--out", default=os.path.join(PROJECT, "output", "mis_out.wav"))
ap.add_argument("--gpt", default=None)
ap.add_argument("--sovits", default=None)
ap.add_argument("--ref", default=os.path.join(PROJECT, "assets", "ref_mis_00008.wav"))
ap.add_argument("--lang", default="auto")
ap.add_argument("--ref-text", default="はい、本間という者です。学園を見学させていただいております")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=-1)
a = ap.parse_args()

def newest(d, pat):
    import glob
    fs = glob.glob(os.path.join(ROOT, d, pat))
    if not fs:
        fs = glob.glob(os.path.join(PROJECT, "weights", pat))
    return max(fs, key=os.path.getmtime) if fs else None

import re as _re
lang = a.lang
if lang == "auto":
    lang = "ja" if _re.search(r"[\u3040-\u30ff]", a.text) else "zh"
print("lang:", lang)
gpt = a.gpt or newest("GPT_weights_v2", "mis*.ckpt")
sovits = a.sovits or newest("SoVITS_weights_v2", "mis*.pth")
assert gpt and sovits, "weights not found"
print("GPT:", gpt); print("SoVITS:", sovits)

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
cfg.device = "cuda"; cfg.is_half = True; cfg.version = "v2"
cfg.t2s_weights_path = gpt; cfg.vits_weights_path = sovits
tts = TTS(cfg)
t0 = time.time()
gen = tts.run({
    "text": a.text, "text_lang": lang,
    "ref_audio_path": a.ref, "prompt_text": a.ref_text, "prompt_lang": "ja",
    "top_k": 15, "top_p": 1, "temperature": 1,
    "text_split_method": "cut5", "batch_size": 1,
    "speed_factor": a.speed, "seed": a.seed,
    "parallel_infer": True, "repetition_penalty": 1.35,
})
import soundfile as sf, numpy as np
sr, audio = next(gen)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
sf.write(a.out, audio, sr)
print(f"OK {a.out}  {len(audio)/sr:.1f}s audio, {time.time()-t0:.1f}s elapsed")
