# sakura-tts

樱之刻角色（本间心铃）语音克隆 TTS。基于 [GPT-SoVITS v2](https://github.com/RVC-Boss/GPT-SoVITS) 微调，输入中文/日文文本 → 输出心铃声线音频。

## 效果

- 训练数据：3354 条心铃游戏配音（约 160 分钟），来自 [KitsuneX07/Datasets_for_Sakura_no_Toki](https://huggingface.co/datasets/KitsuneX07/Datasets_for_Sakura_no_Toki)（CC BY-NC-ND 4.0，仅限个人非商业使用）
- SoVITS 8 epochs + GPT 10 epochs，RTX 4060 Laptop 8GB，总耗时约 1.5 小时
- 支持中文/日文合成（自动检测：含假名→日语，否则中文）

## 目录结构（git 追踪部分）

```
scripts/            数据下载、预处理、推理脚本
patches/GPT-SoVITS/ 对上游源码的修改补丁 + 单卡训练入口 + 训练配置
docs/               提取方法笔记
心铃说话.bat         一键交互合成（Windows）
pyproject.toml      uv 项目依赖
uv.lock
```

**权重发布**（也可从本仓库 LFS 获取）：

- 🤗 Hugging Face：[zizimiku/sakura-tts-mis](https://huggingface.co/zizimiku/sakura-tts-mis)
- 🇨🇳 魔搭 ModelScope：[zizmiku/sakura-tts-mis](https://www.modelscope.cn/models/zizmiku/sakura-tts-mis)

```bash
hf download zizimiku/sakura-tts-mis --local-dir weights_hf          # 国外/HF
modelscope download --model zizmiku/sakura-tts-mis --local_dir weights_ms   # 国内/魔搭
```

**本仓库内已包含可直接推理的权重**（Git LFS）：

```
weights/mis-e10.ckpt       GPT 韵律模型（155 MB）
weights/mis_e8_s6664.pth   SoVITS 音色模型（85 MB）
assets/ref_mis_00008.wav   推理参考音频（6 s）
```

克隆后 `git lfs pull` 即可用 `scripts/speak.py` 或 `心铃说话.bat` 直接合成，无需重训。
数据集、GPT-SoVITS 上游源码、预训练底模、venv 不入库（见 `.gitignore`）。

## 复现步骤

```powershell
# 1. 环境（uv, Python 3.10, CUDA 12.8 torch）
uv sync

# 2. 上游源码
git clone https://github.com/RVC-Boss/GPT-SoVITS models/GPT-SoVITS
cd models/GPT-SoVITS
git apply ../../patches/GPT-SoVITS/upstream-modifications.patch
copy ..\..\patches\GPT-SoVITS\s1_train_single.py GPT_SoVITS\
copy ..\..\patches\GPT-SoVITS\train_mis.py .
copy ..\..\patches\GPT-SoVITS\run_prep_mis.sh .
cd ..\..

# 3. 数据集（874MB）
.venv\Scripts\python.exe scripts\fast_download.py

# 4. 预训练底模（ModelScope，约 2GB）
.venv\Scripts\python.exe scripts\download_pretrained.py

# 5. 预处理（OGG→WAV + 特征提取）
.venv\Scripts\python.exe scripts\prep_mis.py
cd models\GPT-SoVITS && bash run_prep_mis.sh && cd ..\..

# 6. 训练
.venv\Scripts\python.exe models\GPT-SoVITS\train_mis.py s2   # SoVITS ~55min
.venv\Scripts\python.exe models\GPT-SoVITS\train_mis.py s1   # GPT ~45min

# 7. 合成（如克隆时没拉 LFS：git lfs pull）
.venv\Scripts\python.exe scripts\speak.py "你好，我是本间心铃。" --lang zh
# 或双击 心铃说话.bat
```

## 对上游的修改（patches/）

| 文件 | 原因 |
|---|---|
| `upstream-modifications.patch` | ① Windows 单卡下 bucket_sampler 的 `dist.get_world_size()` 崩溃 → 加 `is_initialized()` 守卫；② torchaudio 2.11 移除旧加载后端 → TTS.py 改用 soundfile；③ tts_infer.yaml 指向训练出的权重 |
| `s1_train_single.py` | GPT 训练单卡版（原版 DDP 策略在 Windows 单卡下静默退出）|
| `train_mis.py` | 训练启动器（正确设置 PYTHONPATH，绕过 MSYS 路径转换问题）|
| `TEMP/tmp_s1.yaml` `tmp_s2.json` | 实际使用的训练超参（batch 4, fp16, SoVITS 8ep / GPT 10ep）|

## 已知限制

- 中文合成带轻微"日语母语者说中文"口音（训练语料全日语）
- 多音字偶发错读，可用 `--ref` 换参考音频改善
- 推理首次加载模型约 60s，之后每句数秒

## 许可与声明

- 代码：MIT（与 GPT-SoVITS 一致）
- 语音数据与训练出的模型权重（`weights/`）：源自游戏《樱之刻》（枕/MAKURA），**仅限个人学习研究，禁止商业使用**
- `assets/ref_mis_00008.wav` 为游戏台词参考音频，随权重一并以非商业许可提供