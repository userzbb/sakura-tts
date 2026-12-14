import os, sys, subprocess
ROOT = r"D:\Training\sakura-tts\models\GPT-SoVITS"
PY = r"D:\Training\sakura-tts\.venv\Scripts\python.exe"
env = dict(os.environ)
env["PYTHONPATH"] = ROOT + os.pathsep + os.path.join(ROOT, "GPT_SoVITS")
env.update(_CUDA_VISIBLE_DEVICES="0", is_half="True", version="v2", hz="25hz")
stage = sys.argv[1]
script = {"s2": "GPT_SoVITS/s2_train.py", "s1": "GPT_SoVITS/s1_train_single.py"}[stage]
args = ["--config", "TEMP/tmp_s2.json"] if stage=="s2" else ["--config_file", "TEMP/tmp_s1.yaml"]
r = subprocess.run([PY, "-s", script, *args], cwd=ROOT, env=env)
sys.exit(r.returncode)
