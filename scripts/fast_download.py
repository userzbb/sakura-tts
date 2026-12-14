"""Multi-connection downloader for HF large files with resume."""
import asyncio, aiohttp, os, sys, math
URL="https://huggingface.co/datasets/KitsuneX07/Datasets_for_Sakura_no_Toki/resolve/main/datasets_for_Sakura_no_Toki.zip?download=true"
OUT="downloaded/datasets_for_Sakura_no_Toki.zip"
TOTAL=874261876
N=16
CHUNK=TOTAL//N

async def fetch(session, i, sem):
    start=i*CHUNK; end=TOTAL-1 if i==N-1 else (i+1)*CHUNK-1
    part=f"{OUT}.part{i:02d}"
    have=os.path.getsize(part) if os.path.exists(part) else 0
    if have>end-start+1: have=0
    if have==end-start+1: return have
    async with sem:
        headers={'Range':f'bytes={start+have}-{end}'}
        for attempt in range(5):
            try:
                async with session.get(URL,headers=headers,timeout=aiohttp.ClientTimeout(total=0,sock_read=60)) as r:
                    if r.status not in (200,206): raise Exception(f"HTTP {r.status}")
                    mode='ab' if have else 'wb'
                    with open(part,mode) as f:
                        async for data in r.content.iter_chunked(256*1024):
                            f.write(data); have+=len(data)
                    return have
            except Exception as e:
                print(f"part {i} attempt {attempt}: {e}",flush=True)
                await asyncio.sleep(2)
    return have

async def main():
    os.makedirs("downloaded",exist_ok=True)
    sem=asyncio.Semaphore(8)
    async with aiohttp.ClientSession() as s:
        results=await asyncio.gather(*[fetch(s,i,sem) for i in range(N)])
    got=sum(results)
    print(f"downloaded {got}/{TOTAL}",flush=True)
    if got!=TOTAL: print("INCOMPLETE"); return
    with open(OUT,'wb') as out:
        for i in range(N):
            with open(f"{OUT}.part{i:02d}",'rb') as f: out.write(f.read())
    print("assembled",OUT,os.path.getsize(OUT))

asyncio.run(main())
