#!/bin/bash
set -e
PY="../../.venv/Scripts/python.exe"
export version=v2
export PYTHONPATH="D:/Training/sakura-tts/models/GPT-SoVITS/GPT_SoVITS;D:/Training/sakura-tts/models/GPT-SoVITS"
export inp_text="D:/Training/sakura-tts/training_data/mis/mis.list"
export inp_wav_dir="D:/Training/sakura-tts/training_data/mis/wavs"
export exp_name=mis
export opt_dir="logs/mis"
export i_part=0 all_parts=1 _CUDA_VISIBLE_DEVICES=0 is_half=True
export bert_pretrained_dir="GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
export cnhubert_base_dir="GPT_SoVITS/pretrained_models/chinese-hubert-base"
export sv_path="GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
export pretrained_s2G="GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
export s2config_path="GPT_SoVITS/configs/s2.json"
mkdir -p logs/mis
echo "=== 1a text+bert ==="
"$PY" -s GPT_SoVITS/prepare_datasets/1-get-text.py
echo "=== 1b hubert+wav32k ==="
"$PY" -s GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py
echo "=== 1c semantic ==="
"$PY" -s GPT_SoVITS/prepare_datasets/3-get-semantic.py
echo "=== merge ==="
cat logs/mis/2-name2text-0.txt > logs/mis/2-name2text.txt
cat logs/mis/6-name2semantic-0.tsv > logs/mis/6-name2semantic.tsv
echo PREP_DONE
