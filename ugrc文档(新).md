# Uncertainty-Guided Risk-Controlled Decoding Intervention for CSC (UGRC)
## 0) 模块定位

UGRC 为推理期单点重打分插件：只在选定位置 i，对 Top-K 候选重打分并返回排序，不在模块内部强制替换（由外部安全策略决定）。

## 1) 核心打分公式（Final Score）

对位置 i 的候选字符 c∈C（Top-K + baseline 字符），定义：

$$Score_i(c) = \underbrace{\Delta_{MLM}(c)}_{\text{Contextual Evidence}} + \underbrace{\lambda_i \cdot \Delta_{LM}(c)}_{\text{Fluency Intervention}} + \underbrace{BiasTerm_i(c)}_{\text{Risk / Bias Control}}$$

### 1.1 MLM Delta

$$\Delta_{MLM}(c) = \log P_{MLM}(c \mid X,i) - \log P_{MLM}(b_i \mid X,i)$$

其中 $b_i$ 为 baseline（top1）字符。

### 1.2 Fluency Gain（使用ΔLM）

$$\Delta_{LM}(c) = \log P_{KenLM}(S_c) - \log P_{KenLM}(S_{base})$$

（实现优化建议可选做：KenLM 是 n-gram，可只算受位置 i 影响的局部 n-gram 差分，速度更快且噪声更小。）

### 1.3 BiasTerm（保守优先：edit_cost）

通过 `autocsc.py` 中的 `UGRC_BIAS_MODE` 控制：

1. `edit_cost`（默认，更保守，倾向降低 FPR）

$$\text{BiasTerm}(c) = -\gamma\,\mathbf{1}(c\neq b_i)$$

2. `copy_punishment`（鼓励编辑，通常提高 Recall，同时可能提高 FPR）

$$\text{BiasTerm}(c) = -\gamma\,\mathbf{1}(c=b_i)$$

## 2) 不确定性门控（用全词表熵 + hinge）

### 2.1 全词表熵（门控主信号）

$$p = softmax(\text{logits}),\ H_i^{full} = -\sum_{v \in V} p_v \log p_v,\ H_i^{norm} = \frac{H_i^{full}}{\log |V|}$$

### 2.2 Hinge 门控（你想要的 ReLU 风格）

$$g(H) = clip\left( \frac{\max(0, H - h_0)}{1 - h_0}, \ 0, \ 1 \right)$$

$$\lambda_i = \beta \cdot g(H_i^{norm})$$

$h_0$：熵触发阈值。

$beta$：最大介入强度。

## 3) 外部安全策略（让它至少不输 baseline）

因为用了 delta，baseline 候选 $b_i$ 有：

$$Score_i(b_i) = 0 + \lambda_i \cdot 0 + BiasTerm(b_i)$$

通常 BiasTerm(b_i)=0（edit_cost 下），所以安全策略非常自然：

令 $$c^* = argmax_{c \in C} Score_i(c)$$

仅当：

$$Score_i(c^*) > \tau$$

才替换，否则保持 baseline。

推荐默认 $\tau = 0$。这相当于“只接受相对 baseline 有正收益的修改”。