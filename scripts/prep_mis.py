"""Convert mis ogg->wav 32k mono, build GPT-SoVITS list file."""
import os, subprocess, concurrent.futures as cf
SRC="dataset/mis"; DST="training_data/mis/wavs"
os.makedirs(DST,exist_ok=True)
items=[]
for fn in sorted(os.listdir(SRC)):
    if not fn.endswith(".ogg"): continue
    base=fn[:-4]
    lab=os.path.join(SRC,base+".lab")
    if not os.path.exists(lab): continue
    text=open(lab,encoding="utf-8").read().strip().replace("\n"," ")
    if not text: continue
    wav=os.path.join(DST,base+".wav")
    items.append((os.path.join(SRC,fn),wav,base,text))
def conv(it):
    src,wav,_,_=it
    if os.path.exists(wav) and os.path.getsize(wav)>1000: return True
    r=subprocess.run(["ffmpeg","-y","-v","error","-i",src,"-ar","32000","-ac","1","-c:a","pcm_s16le",wav],capture_output=True)
    return r.returncode==0
with cf.ThreadPoolExecutor(8) as ex:
    ok=sum(ex.map(conv,items))
abs_wav=os.path.abspath(DST).replace("\\","/")
with open("training_data/mis/mis.list","w",encoding="utf-8") as f:
    for src,wav,base,text in items:
        if os.path.exists(wav) and os.path.getsize(wav)>1000:
            f.write(f"{abs_wav}/{base}.wav|mis|ja|{text}\n")
print(f"converted {ok}/{len(items)}; list lines:",sum(1 for _ in open("training_data/mis/mis.list",encoding="utf-8")))
