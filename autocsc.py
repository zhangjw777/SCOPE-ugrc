import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
from transformers import BertPreTrainedModel, BertModel, BertForMaskedLM


# ==================== DISC配置 ====================
# DISC相似度干预系数
DISC_ALPHA = 1.1

# DISC相似度矩阵路径 (设为None则不启用DISC干预)
SIMILARITY_PATH = "../DISC/char-similarity-calculation/similarity.npy"

# copy punishment 只给 ReLM-DISC 使用，不给纯 ReLM 默认使用
RELMDISC_COPY_PUNISHMENT = 0.1


# ==================== UGRC主线配置 ====================
UGRC_METHOD_NAME = "Uncertainty-Guided Risk-Controlled Decoding Intervention for CSC"

# 主线固定：全词表熵门控（仅改1处）+ kenLM_delta + 单一打分函数
UGRC_TOP_K = 5
UGRC_BETA = 1.2            # 最高介入强度：lambda_i = beta * g(H_norm)
UGRC_H0 = 0.05              # hinge触发阈值：g(H)=clip(max(0,H-h0)/(1-h0),0,1)
UGRC_H_MAX = 1.0           # 高熵上限阈值：若 H_norm > h_max，则直接保留 baseline（跳过UGRC）
UGRC_GAMMA = 0.0           # BiasTerm 强度系数
UGRC_BIAS_MODE = "edit_cost"  # edit_cost: -gamma*I(c!=b_i) / copy_punishment: -gamma*I(c==b_i)
UGRC_ENFORCE_SINGLE_TOKEN = True  # True=只保留单字符候选（CSC默认）

# 关键消融开关
UGRC_ENABLE_NGRAM = True
