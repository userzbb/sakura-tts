# sakura-tts — 项目状态与交接（AGENT.md）

最后更新：2026-12-14 23:05（在线 Demo 第 4 次构建进行中，用户决定「先不管了 以后再说」）
项目根：`D:\Training\sakura-tts`

---

## 1. 项目目标

《樱之刻》角色**本间心铃**（CV: 夏和小）的 GPT-SoVITS v2 语音克隆 TTS：
输入中文/日文文本 → 输出心铃声线音频。本地已完全可用；在线 Demo 部署进行中。

## 2. 已完成并验证

### 2.1 训练（v2）
- 数据集：HuggingFace `KitsuneX07/Datasets_for_Sakura_no_Toki`（874MB，18338 条 OGG + .lab），已解压到 `dataset/`
- 角色：`mis` 心铃 3360 条（清洗后 3354 条，约 160 分钟）
- 环境：uv 项目（`pyproject.toml` + `uv.lock`），Python 3.10，torch 2.11.0+cu128；RTX 4060 Laptop 8GB CUDA 验证通过
- 预处理：`scripts/prep_mis.py`（OGG→WAV 32k）+ `models/GPT-SoVITS/run_prep_mis.sh`（1a/1b/1c 特征）
  - 训练日志：`downloaded/train_s2.log`（SoVITS 8 epochs ≈55min）、`downloaded/train_s1.log`（GPT 10 epochs ≈44min）
  - 补丁/脚本在 `patches/GPT-SoVITS/`（**注意**：soVITS 训练用的补丁在本地 `models/GPT-SoVITS/` 实际源码里，patches 是快照）
- 最终权重：
  - `weights/mis-e10.ckpt`（GPT 韵律模型，155MB）
  - `weights/mis_e8_s6664.pth`（SoVITS 音色模型，85MB）
  - `assets/ref_mis_00008.wav`（参考音频 6.3s，参考文本：`はい、本間という者です。学園を見学させていただいております`，语种 ja）
- 试听样例：`output/final_zh.mp3`、`output/final_ja.mp3`

### 2.2 本地推理（可用）
- 一键：双击 `心铃说话.bat`（输入中文或日文，自动按假名检测语种，回车合成并播放）
- 命令行：
  ```powershell
  .venv\Scripts\python.exe scripts\speak.py "你好，我是本间心铃。" --lang zh -o output/x.wav
  # 参数：--lang auto|zh|ja（默认 auto） --speed 1.0 --seed -1 --gpt <ckpt> --sovits <pth> --ref <wav> --ref-text ...
  .venv\Scripts\python.exe scripts\speak.py "こんにちは" -o output/y.wav
  ```
- 首次加载模型约 60s，之后每句几秒（4060）
- 已知限制：中文带轻微日语口音（训练语料全日语）；多音字偶有误读
- 本地修过的上游兼容 bug（在 `models/GPT-SoVITS/`）：
  - `GPT_SoVITS/TTS_infer_pack/TTS.py`：torchaudio.load → soundfile（torchaudio 2.11 移除旧后端）
  - `GPT_SoVITS/AR/data/bucket_sampler.py`：`dist.is_initialized()` 守卫（单卡训练）
  - `GPT_SoVITS/s1_train_single.py`：单卡 GPT 训练入口（原 DDP 在 Windows 静默退出）
  - `train_mis.py`：训练启动器（正确设置 PYTHONPATH）
  - `uv add resampy`（推理缺依赖）

### 2.3 发布渠道（已完成）
| 渠道 | 地址 | 说明 |
|---|---|---|
| GitHub | https://github.com/userzbb/sakura-tts | 代码 + README + Git LFS 权重（`weights/`、`assets/`）；提交：`5e11650` 初始、`183837e` 权重、`21e023e` HF 链接、`e6b172d` 魔搭链接 |
| Hugging Face（模型） | https://huggingface.co/zizimiku/sakura-tts-mis | 账号 `zizimiku`；token 存本机 `~/.cache/huggingface/token`；含模型卡（frontmatter: pipeline_tag=text-to-speech, license=other/non-commercial-personal-use） |
| 魔搭 ModelScope（模型） | https://www.modelscope.cn/models/zizmiku/sakura-tts-mis | 账号 `zizmiku`；token 在本机 modelscope 配置；frontmatter 已含 tasks/workflow/license/tags |

- 注意：git 全局代理已清除（原 `http://127.0.0.1:7897` 已失效）；`/d/Training/sakura-tts` 本地曾设过 http.proxy="" 也已删；SSH 直连 GitHub 正常
- HF 模型仓库与魔搭模型仓库的 README 已按各自平台格式修正（frontmatter + 平台下载命令 + 三种用法 A WebUI / B 脚本 / C api_v2 流式）
- 版权声明：非官方粉丝作品，个人学习研究，禁止商用；如版权方要求下架

---

## 3. 在线 Demo（进行中，以后继续）

### 3.1 Hugging Face Space —— 走不通
- 实测 `hf repo create --repo-type space` 返回 **402 Payment Required**：2026 年起 Gradio/Docker Space 需要 PRO 订阅才能创建（Static Space 免费但无法跑 Python 后端）。除非开 PRO，否则不要尝试 HF Space。

### 3.2 魔搭创空间 ModelScope Studio —— 进行中
- Studio 页面：**https://www.modelscope.cn/studios/zizmiku/sakura-tts-mis-demo**
  - 内嵌 iframe 地址：`https://zizmiku-sakura-tts-mis-demo.ms.show`（直接 curl 会 403，浏览器内嵌可用）
  - API 专用地址：`https://studio-zizmiku-sakura-tts-mis-demo.api-inference.modelscope.net`（需 `Authorization: Bearer <MS token>`）
- 配置：SDK gradio **4.31.3**；免费 CPU `platform/2v-cpu-8g-mem`（`modelscope studio hardware` 显示 cost=free，不扣费）；基础镜像 `ubuntu22.04-py310-torch2.3.1-modelscope1.21.0`
- 文件位置：
  - 本地待上传目录：`ms_studio/`（app.py、requirements.txt、packages.txt、README.md、gpt_sovits/精简源码）
  - 本地已 clone 的 studio git 仓库：`ms_studio_repo/`（remote 带 token，`git push` 需要 origin url 中的 oauth2 token；token 同 modelscope 访问令牌）
  - 部署命令：`modelscope deploy zizmiku/sakura-tts-mis-demo --repo-type studio`
  - 查看：`modelscope studio logs zizmiku/sakura-tts-mis-demo --type build|run`；状态可用 `modelscope_hub.api.HubApi().get_repo(..., repo_type="studio").runtime`
- 应用逻辑（`ms_studio/app.py`）：
  - 沿用社区轻量 Space 思路：精简 vendored GPT-SoVITS 源码（`ms_studio/gpt_sovits/` = `models/GPT-SoVITS` 去掉 pretrained_models/G2PWModel/open_jtalk_dic/ja_userdic/logs/weights 等大目录）
  - 权重/底模/G2PWModel/nltk_data/open_jtalk 词典：首次请求时用 requests 从魔搭公共仓库下载到 **`/mnt/workspace/sakura_cache`**（持久化，重启保留；1.8GB 左右，首次约 80s）：
    - `zizmiku/sakura-tts-mis`：mis-e10.ckpt / mis_e8_s6664.pth / ref_mis_00008.wav
    - `XXXXRT/GPT-SoVITS-Pretrained`：pretrained_models/{chinese-hubert-base, chinese-roberta-wwm-ext-large, gsv-v2final-pretrained, fast_langdetect} 单文件 + G2PWModel.zip + nltk_data.zip + open_jtalk_dic_utf_8-1.11.tar.gz
    - 解压后 symlink 进 `gpt_sovits/GPT_SoVITS/pretrained_models`、`text/G2PWModel`、`text/open_jtalk_dic_utf_8-1.11`、`nltk_data`
  - 进入 `load_tts()` 时：`os.chdir(SRC)`（sv.py 依赖 cwd 的 GPT_SoVITS/eres2net 路径）、`sys.path` 加 SRC 和 GSV、`device = cuda if available else cpu`（Studio 无 GPU → cpu、is_half False）、`version=v2`
  - UI：文本/语种（自动/中文/日文）/语速 slider/合成按钮/音频输出/状态框 + examples
  - 已对 staged 源码打补丁：
    - `TTS_infer_pack/TTS.py`：`import torchaudio` 改 try/except 可选
    - `tools/audio_sr.py`：`import torchaudio.functional as aF` 改 try/except 可选
    - `app.py`：在导入 GPT_SoVITS 之前 patch `transformers.modeling_utils.check_torch_load_is_safe = lambda *a,**k: None`
- 已踩过的坑（都已修在最新提交）：
  1. **fastapi 0.115.6 + gradio 4.31.3 不兼容**：`/queue/join` 500，日志 `AttributeError: __pydantic_core_schema__`（fastapi `_compat.get_model_fields`）
     → requirements 固定 `fastapi==0.110.3 starlette==0.37.2 uvicorn==0.30.1 pydantic==2.8.2`
  2. **pip 把 torch 从 2.3.1+cpu 升级到 2.14.1 + CUDA 13 库**（镜像暴增，推送极慢）
     → requirements 固定 `torch==2.3.1+cpu torchaudio==2.3.1+cpu`
  3. **transformers 4.57 对 .bin 权重的 CVE-2025-32434 检查**：torch<2.6 时 `from_pretrained` 直接抛 `ValueError ... require users to upgrade torch to at least v2.6`
     → app.py 中 no-op patch `check_torch_load_is_safe`
  4. **误删依赖**：删 x_transformers/opencc 后报 `ModuleNotFoundError: x_transformers`（`GPT_SoVITS/module/models.py` → `f5_tts.model.DiT` → `f5_tts/model/modules.py` 导入 x_transformers；另 `text/g2pw/onnx_api.py` 导入 opencc）
     → 恢复并固定 `x_transformers==2.31.0`（latest 2.34.7 要求 torch>=2.5 会导致 pip 回溯 8 分钟）+ `opencc`
- **当前状态（23:05）**：第 4 次部署（含恢复的 x_transformers/opencc）正在构建，22:52 触发，22:59 处于 apt 阶段，预计 23:08-23:10 完成；运行时权重缓存 `/mnt/workspace/sakura_cache` 已在第 2 次运行中下载好，重启无需再下。
- **下次继续的第一件事**：
  1. 看部署结果：
     ```powershell
     cd D:\Training\sakura-tts
     .venv\Scripts\modelscope.exe studio logs zizmiku/sakura-tts-mis-demo --type build | Select-Object -Last 20
     .venv\Scripts\python.exe -c "from modelscope_hub.api import HubApi; r=HubApi().get_repo('zizmiku/sakura-tts-mis-demo', repo_type='studio'); print(r.runtime)"
     .venv\Scripts\modelscope.exe studio logs zizmiku/sakura-tts-mis-demo --type run | Select-Object -Last 20
     ```
  2. 若构建失败：看 build log 最后一个 error；若是缺包，加回 requirements 后 `git push`（在 `ms_studio_repo/`）再 `modelscope deploy ... --repo-type studio`
  3. 若成功：用下面脚本实测合成（MS token 通过 `modelscope` 配置或从站点取；不要把 token 写进仓库/文档）：

     ```python
     import requests, uuid, time, json
     base = "https://studio-zizmiku-sakura-tts-mis-demo.api-inference.modelscope.net"
     H = {"Authorization": "Bearer <MODELSCOPE_TOKEN>"}
     sess = uuid.uuid4().hex[:10]
     r = requests.post(base + "/queue/join", headers=H, json={
         "data": ["你好，我是本间心铃。今天天气真好呢。", "自动", 1.0],
         "fn_index": 1, "session_hash": sess}, timeout=30)
     print("join:", r.status_code, r.text[:120])
     with requests.get(base + f"/queue/data?session_hash={sess}", headers=H, stream=True,
                       timeout=(15, 1200)) as rs:
         for line in rs.iter_lines(decode_unicode=True):
             if not line or not line.startswith("data:"): continue
             d = json.loads(line[5:].strip())
             ev = d.get("msg")
             if ev == "heartbeat": continue
             print(round(time.time()-0, 1), ev, str(d)[:300])
             if ev in ("process_completed", "close_stream"):
                 break
     ```
     - 成功输出：`process_completed` 的 `output.data` = `[音频临时路径, "完成：x.xs 音频（zh）…"]`；随后 GET `base + "/file=" + 路径`（带 token）下载 wav。
     - 若仍有 ModuleNotFoundError：补对应包进 `ms_studio/requirements.txt`，同步到 `ms_studio_repo` push + 重新 deploy（注意每次部署 10-15 分钟：拉 2.26GB 基础镜像 + apt；无持久层缓存）。
  4. 成功后把链接加入 GitHub README / HF & 魔搭模型卡。
- 备注：用户问答「免费吗」：魔搭 Studio 免费 CPU 不收费（已验证 cost=free），只是慢。

---

## 4. 项目内目录备忘

```
D:\Training\sakura-tts\
├─ weights/                    发布用副本（mis-e10.ckpt, mis_e8_s6664.pth）
├─ assets/ref_mis_00008.wav    参考音频
├─ scripts/
│   ├─ speak.py                本地推理 CLI（自动 lang、权重自动找最新）
│   ├─ prep_mis.py             数据转换 OGG→WAV + 生成 mis.list
│   ├─ fast_download.py / download_pretrained.py (历史下载脚本)
│   └─ gsv_req.txt             训练依赖原始清单
├─ training_data/mis/          转换后 WAV 3354 条 + wavs/ + mis.list + bad_wavs.txt
├─ dataset/                    解压后的原始 OGG+lab（各角色）
├─ models/GPT-SoVITS/          上游源码 clone（含训练/推理修复、权重、pretrained_models、TEMP 训练配置）
│   ├─ GPT_weights_v2/mis-e10.ckpt, mis-e5.ckpt
│   ├─ SoVITS_weights_v2/mis_e8_s6664.pth, mis_e4_s3332.pth
│   └─ train_mis.py / run_prep_mis.sh / GPT_SoVITS/s1_train_single.py
├─ patches/GPT-SoVITS/         上游修改补丁 + 训练配置快照
├─ hf_space/                   (未使用) HF Space 尝试目录（Dockerfile/app.py 等，404 未部署）
├─ ms_studio/                  ★ 魔搭创空间待上传文件（app.py + 精简源码）
├─ ms_studio_repo/             ★ 已 clone 的魔搭 studio git 仓库（push 用）
├─ output/                     试听样例 wav/mp3
├─ downloaded/                 数据集 zip、下载日志、训练日志
├─ docs/提取方法.md             社区数据集提取方法整理
├─ 场景回想解锁攻略.md           另一任务产物（游戏 CG 解锁，与 TTS 无关）
├─ 心铃说话.bat                本地一键脚本
├─ AGENT.md                   本文件（交接/状态）
├─ README.md                  GitHub 仓库 README
└─ pyproject.toml / uv.lock   uv 环境
```

## 5. 其他注意

- 不要把任何 token 写进文档/仓库；本机的 HF token 在 `~/.cache/huggingface/token`，ModelScope 登录态在 modelscope 配置目录。
- `.venv` 可 `uv sync` 重建（依赖含 cu128 torch，约 4GB）。
- `ms_studio_repo` 的 git remote 含 oauth2 token（本地敏感，勿 push 到公开仓库）；`ms_studio/` 的改动需 rsync 到 `ms_studio_repo/` 再 commit/push/deploy。
- 如果以后做 v2ProPlus 升级：需重新预处理 + 重训（约 1 小时），权重名/目录/发布三处都要同步更新。
