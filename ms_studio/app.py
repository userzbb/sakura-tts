# -*- coding: utf-8 -*-
"""ModelScope Studio Gradio demo: 本间心铃 (樱之刻) GPT-SoVITS v2 TTS."""
import os
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import zipfile

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "gpt_sovits")
GSV = os.path.join(SRC, "GPT_SoVITS")
TEXT_DIR = os.path.join(GSV, "text")

# 持久化缓存目录（ModelScope Studio: /mnt/workspace 重启保留）
if os.path.isdir("/mnt/workspace") and os.access("/mnt/workspace", os.W_OK):
    CACHE = "/mnt/workspace/sakura_cache"
else:
    CACHE = os.path.join(BASE, "_cache")

C_WEIGHTS = os.path.join(CACHE, "weights")
C_ASSETS = os.path.join(CACHE, "assets")
C_PRETRAINED = os.path.join(CACHE, "pretrained_models")
C_G2PW = os.path.join(CACHE, "G2PWModel")
C_JTALK = os.path.join(CACHE, "open_jtalk_dic_utf_8-1.11")
C_NLTK = os.path.join(CACHE, "nltk_data")
C_DOWNLOADS = os.path.join(CACHE, "downloads")
C_OUT = os.path.join(CACHE, "out")

MS = "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"
W_REPO = "zizmiku/sakura-tts-mis"
B_REPO = "XXXXRT/GPT-SoVITS-Pretrained"

PROMPT_TEXT = "はい、本間という者です。学園を見学させていただいております"
PROMPT_LANG = "ja"

os.environ.setdefault("version", "v2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NLTK_DATA", C_NLTK)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

_status = {"msg": "尚未加载"}
_lock = threading.Lock()
_tts = None
_paths = {}


def _download(repo, path, dest):
    """从 ModelScope 公共仓库下载文件（支持断点续传）。"""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    import requests

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = MS.format(repo=repo, path=path)
    tmp = dest + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    headers = {}
    if have:
        headers["Range"] = f"bytes={have}-"
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        mode = "ab" if (have and r.status_code == 206) else "wb"
        with open(tmp, mode) as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _find_dir(root, name_part):
    for e in os.listdir(root):
        p = os.path.join(root, e)
        if os.path.isdir(p) and name_part.lower() in e.lower():
            return p
    return None


def _extract(archive, dest_dir, want_name):
    tmp = tempfile.mkdtemp(dir=CACHE)
    try:
        if archive.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        else:
            with tarfile.open(archive) as t:
                t.extractall(tmp)
        entries = os.listdir(tmp)
        cand = _find_dir(tmp, want_name)
        if cand:
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
            shutil.move(cand, dest_dir)
            return dest_dir
        if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])):
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            shutil.move(os.path.join(tmp, entries[0]), dest_dir)
            return dest_dir
        if os.path.exists(dest_dir):
            shutil.rmtree(dest_dir)
        os.makedirs(dest_dir, exist_ok=True)
        for e in entries:
            shutil.move(os.path.join(tmp, e), os.path.join(dest_dir, e))
        return dest_dir
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_assets():
    for d in (C_WEIGHTS, C_ASSETS, C_PRETRAINED, C_DOWNLOADS, C_OUT):
        os.makedirs(d, exist_ok=True)

    gpt = os.path.join(C_WEIGHTS, "mis-e10.ckpt")
    sov = os.path.join(C_WEIGHTS, "mis_e8_s6664.pth")
    ref = os.path.join(C_ASSETS, "ref_mis_00008.wav")
    if not (os.path.exists(gpt) and os.path.getsize(gpt) > 1_000_000):
        _status["msg"] = "下载 GPT 权重…"
        _download(W_REPO, "mis-e10.ckpt", gpt)
    if not (os.path.exists(sov) and os.path.getsize(sov) > 1_000_000):
        _status["msg"] = "下载 SoVITS 权重…"
        _download(W_REPO, "mis_e8_s6664.pth", sov)
    if not os.path.exists(ref):
        _status["msg"] = "下载参考音频…"
        _download(W_REPO, "ref_mis_00008.wav", ref)

    # 预训练底模（hubert/roberta/fast_langdetect/v2 底模）
    base_files = [
        "pretrained_models/chinese-hubert-base/config.json",
        "pretrained_models/chinese-hubert-base/preprocessor_config.json",
        "pretrained_models/chinese-hubert-base/pytorch_model.bin",
        "pretrained_models/chinese-roberta-wwm-ext-large/config.json",
        "pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin",
        "pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json",
        "pretrained_models/fast_langdetect/lid.176.bin",
        "pretrained_models/fast_langdetect/lid.176.ftz",
        "pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
        "pretrained_models/gsv-v2final-pretrained/s2D2333k.pth",
    ]
    for rel in base_files:
        dst = os.path.join(CACHE, rel)
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            _status["msg"] = f"下载底模 {os.path.basename(rel)}…"
            _download(B_REPO, rel, dst)

    if not os.path.isdir(C_G2PW):
        _status["msg"] = "下载中文多音字模型 G2PWModel（约 590 MB）…"
        z = _download(B_REPO, "G2PWModel.zip", os.path.join(C_DOWNLOADS, "G2PWModel.zip"))
        _extract(z, C_G2PW, "G2PWModel")

    if not os.path.isdir(C_NLTK):
        _status["msg"] = "下载 nltk_data…"
        z = _download(B_REPO, "nltk_data.zip", os.path.join(C_DOWNLOADS, "nltk_data.zip"))
        _extract(z, C_NLTK, "nltk_data")

    if not os.path.isdir(C_JTALK):
        _status["msg"] = "下载日语词典 open_jtalk…"
        z = _download(
            B_REPO,
            "open_jtalk_dic_utf_8-1.11.tar.gz",
            os.path.join(C_DOWNLOADS, "open_jtalk_dic_utf_8-1.11.tar.gz"),
        )
        _extract(z, C_JTALK, "open_jtalk_dic_utf_8-1.11")

    # 通过符号链接把缓存挂入 GPT-SoVITS 目录结构
    def link(src, dst):
        if os.path.islink(dst) or os.path.exists(dst):
            if not os.path.exists(dst):
                try:
                    os.unlink(dst)
                except Exception:
                    pass
            if os.path.exists(dst):
                return
        os.symlink(src, dst)

    link(C_PRETRAINED, os.path.join(GSV, "pretrained_models"))
    link(C_G2PW, os.path.join(TEXT_DIR, "G2PWModel"))
    link(C_JTALK, os.path.join(TEXT_DIR, "open_jtalk_dic_utf_8-1.11"))
    if not os.path.exists(os.path.join(BASE, "nltk_data")):
        link(C_NLTK, os.path.join(BASE, "nltk_data"))

    os.environ["OPEN_JTALK_DICT_DIR"] = C_JTALK
    os.environ["NLTK_DATA"] = C_NLTK
    _paths.update(gpt=gpt, sov=sov, ref=ref)
    return _paths


def load_tts():
    global _tts
    with _lock:
        if _tts is None:
            if not _paths:
                ensure_assets()
            os.chdir(SRC)
            # transformers>=4.51 refuses to load .bin pickle weights when torch<2.6 (CVE check); bypass for local trusted files
            try:
                import transformers.modeling_utils as _tmu
                _tmu.check_torch_load_is_safe = lambda *a, **k: None
            except Exception:
                pass
            if SRC not in sys.path:
                sys.path.insert(0, SRC)
                sys.path.insert(0, GSV)
            import torch
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

            device = "cuda" if torch.cuda.is_available() else "cpu"
            _status["msg"] = f"加载模型中（{device}）…"
            cfg = TTS_Config(
                {
                    "custom": {
                        "device": device,
                        "is_half": device == "cuda",
                        "version": "v2",
                        "t2s_weights_path": _paths["gpt"],
                        "vits_weights_path": _paths["sov"],
                        "bert_base_path": os.path.join(C_PRETRAINED, "chinese-roberta-wwm-ext-large"),
                        "cnhuhbert_base_path": os.path.join(C_PRETRAINED, "chinese-hubert-base"),
                    }
                }
            )
            _tts = TTS(cfg)
            _status["msg"] = f"就绪（{device}）"
    return _tts


def synthesize(text, lang_choice, speed):
    text = (text or "").strip()
    if not text:
        return None, "请输入要合成的文本。"
    if lang_choice == "自动":
        lang = "ja" if re.search(r"[\u3040-\u30ff]", text) else "zh"
    elif lang_choice.startswith("日文"):
        lang = "ja"
    else:
        lang = "zh"
    t0 = time.time()
    try:
        tts = load_tts()
        _status["msg"] = "合成中…"
        gen = tts.run(
            {
                "text": text,
                "text_lang": lang,
                "ref_audio_path": _paths["ref"],
                "prompt_text": PROMPT_TEXT,
                "prompt_lang": PROMPT_LANG,
                "top_k": 15,
                "top_p": 1,
                "temperature": 1,
                "text_split_method": "cut5",
                "batch_size": 1,
                "speed_factor": float(speed),
                "seed": -1,
                "parallel_infer": True,
                "repetition_penalty": 1.35,
            }
        )
        sr, audio = next(gen)
        import soundfile as sf

        os.makedirs(C_OUT, exist_ok=True)
        path = os.path.join(C_OUT, f"tts_{int(time.time()*1000)}.wav")
        sf.write(path, audio, sr)
        dur = len(audio) / sr
        return path, f"完成：{dur:.1f}s 音频（{lang}），本次耗时 {time.time()-t0:.1f}s"
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        traceback.print_exc()
        try:
            import transformers as _tf
            _hudir = os.path.join(os.path.dirname(_tf.__file__), "models", "hubert")
            _hufiles = os.listdir(_hudir) if os.path.isdir(_hudir) else None
            _inmap = "HubertModel" in getattr(_tf, "_class_to_module", {})
            _miss = getattr(_tf, "_object_missing_backend", {}).get("HubertModel")
            info = f" [transformers={_tf.__version__} path={_tf.__file__} hubert_dir={_hudir} exists={os.path.isdir(_hudir)} files={_hufiles} in_map={_inmap} missing={_miss}]"
            try:
                import importlib as _il
                _mod = _il.import_module("transformers.models.hubert.modeling_hubert")
                info += f" [submodule ok has={hasattr(_mod, 'HubertModel')}]"
            except Exception as _e3:
                info += " [submodule import failed: " + traceback.format_exc()[-700:] + "]"
        except Exception as _e2:
            info = f" [transformers import failed: {_e2}]"
        return None, f"出错：{type(e).__name__}: {e}{info}\n{tb[-1800:]}"


# ------------------------- Gradio UI -------------------------
import gradio as gr

with gr.Blocks(title="心铃 TTS — 樱之刻") as demo:
    gr.Markdown(
        """# 本间心铃（樱之刻）TTS 在线试听

基于 **GPT-SoVITS v2** 微调的心铃语音模型。输入中文或日文，生成她的声线。

权重：Hugging Face [zizimiku/sakura-tts-mis](https://huggingface.co/zizimiku/sakura-tts-mis) · 魔搭 [zizmiku/sakura-tts-mis](https://www.modelscope.cn/models/zizmiku/sakura-tts-mis) · 训练仓库 [userzbb/sakura-tts](https://github.com/userzbb/sakura-tts)

> 免费 CPU 容器：**首次使用需下载并加载模型，约 1–3 分钟**；之后每句约 10–60 秒。请留意下方状态栏。
> 仅供试听；正式/高速使用请下载权重在本地运行。
"""
    )
    with gr.Row():
        with gr.Column(scale=2):
            txt = gr.Textbox(
                label="文本",
                value="你好，我是本间心铃。今天天气真好呢。",
                lines=3,
                placeholder="输入中文或日文…",
            )
            lang_choice = gr.Radio(["自动", "中文 (zh)", "日文 (ja)"], value="自动", label="语种")
            speed = gr.Slider(0.8, 1.3, value=1.0, step=0.05, label="语速")
            btn = gr.Button("合成", variant="primary")
        with gr.Column(scale=2):
            audio_out = gr.Audio(label="合成结果", type="filepath")
            status = gr.Textbox(label="状态", value="点击「合成」开始", interactive=False)
    gr.Examples(
        examples=[
            ["你好，我是本间心铃。今天天气真好呢。", "自动", 1.0],
            ["こんにちは。今日はいい天気ですね。一緒に散歩しませんか？", "自动", 1.0],
            ["要不要一起去散步？", "自动", 1.0],
        ],
        inputs=[txt, lang_choice, speed],
    )
    btn.click(synthesize, [txt, lang_choice, speed], [audio_out, status])

if __name__ == "__main__":
    demo.queue().launch()
