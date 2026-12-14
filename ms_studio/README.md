# 心铃 TTS — 本间心铃（樱之刻）GPT-SoVITS v2 在线试听

输入中文或日文文本，输出《樱之刻》角色 **本间心铃**（CV: 夏和小）声线的语音。
基于 [GPT-SoVITS v2](https://github.com/RVC-Boss/GPT-SoVITS) 微调。

- 模型权重：Hugging Face [zizimiku/sakura-tts-mis](https://huggingface.co/zizimiku/sakura-tts-mis) · 魔搭 [zizmiku/sakura-tts-mis](https://www.modelscope.cn/models/zizmiku/sakura-tts-mis)
- 训练仓库：[userzbb/sakura-tts](https://github.com/userzbb/sakura-tts)

## 使用说明

- 免费 CPU 容器：首次使用需下载并加载权重与底模（约 1.8 GB，存在 `/mnt/workspace` 持久化缓存），约 1–3 分钟；之后每句约 10–60 秒。
- 支持中文 / 日文（自动检测：含假名→日语，否则中文）。
- 仅限个人学习研究，**禁止商业使用**；语音克隆模型源自动漫游戏《樱之刻》（枕/MAKURA）本间心铃台词，非官方粉丝作品，与版权方无关，如版权方要求将立即下架。
- 如需高速/离线使用，请下载权重按模型卡在本地运行。
