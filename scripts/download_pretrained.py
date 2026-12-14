"""Download GPT-SoVITS pretrained files individually from ModelScope (skip big zips)."""
import asyncio, aiohttp, os, sys

BASE="https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/"
DEST="models/GPT-SoVITS/GPT_SoVITS/"
FILES=[
 # v2 training + inference core
 "pretrained_models/chinese-hubert-base/config.json",
 "pretrained_models/chinese-hubert-base/preprocessor_config.json",
 "pretrained_models/chinese-hubert-base/pytorch_model.bin",
 "pretrained_models/chinese-roberta-wwm-ext-large/config.json",
 "pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin",
 "pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json",
 "pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
 "pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
 "pretrained_models/gsv-v2final-pretrained/s2D2333k.pth",
 "pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
 "pretrained_models/fast_langdetect/lid.176.bin",
 "pretrained_models/fast_langdetect/lid.176.ftz",
 "open_jtalk_dic_utf_8-1.11.tar.gz",
 "nltk_data.zip",
 "G2PWModel.zip",
]
SEM=asyncio.Semaphore(6)
async def fetch(sess,path):
    dest=os.path.join(DEST,path)
    if os.path.exists(dest) and os.path.getsize(dest)>0:
        print("skip",path); return
    os.makedirs(os.path.dirname(dest),exist_ok=True)
    url=BASE+path.replace(" ","%20")
    async with SEM:
        for attempt in range(5):
            try:
                async with sess.get(url) as r:
                    r.raise_for_status()
                    tmp=dest+".part"
                    with open(tmp,"wb") as f:
                        async for chunk in r.content.iter_chunked(1<<20):
                            f.write(chunk)
                    os.replace(tmp,dest)
                    print(f"done {path} {os.path.getsize(dest)/1e6:.1f}MB",flush=True)
                    return
            except Exception as e:
                print(f"retry{attempt} {path}: {e}",flush=True)
                await asyncio.sleep(3*(attempt+1))
        print("FAIL",path); sys.exit(1)
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await asyncio.gather(*(fetch(s,p) for p in FILES))
    print("ALL DONE")
asyncio.run(main())
