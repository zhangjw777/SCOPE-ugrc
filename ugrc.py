"""
UGRC: 不确定性引导的风险可控重打分模块。

设计原则：
1. 仅保留当前主流程，不保留历史兼容接口。
2. UGRC 只负责重打分与排序，不在模块内强制替换字符。
3. 打分公式遵循最新文档：
   Score(c) = Delta_MLM(c) + lambda_i * Delta_LM(c) + BiasTerm(c)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


SequenceType = Union[str, List[str], Tuple[str, ...]]


def _safe_rate(num: float, den: float) -> float:
    return float(num) / float(den + 1e-12)


def _sequence_len(sequence: SequenceType) -> int:
    if isinstance(sequence, str):
        return len(sequence)
    return len(list(sequence))


def _sequence_get_unit(sequence: SequenceType, position: int) -> str:
    if isinstance(sequence, str):
        return sequence[position]
    return str(sequence[position])


def _sequence_replace_unit(sequence: SequenceType, position: int, new_token: str) -> SequenceType:
    if isinstance(sequence, str):
        return sequence[:position] + str(new_token) + sequence[position + 1 :]
    units = list(sequence)
    units[position] = str(new_token)
    if isinstance(sequence, tuple):
        return tuple(units)
    return units


def _sequence_to_text_for_kenlm(sequence: SequenceType) -> str:
    if isinstance(sequence, str):
        return " ".join(list(sequence))
    return " ".join([str(x) for x in sequence])


def _sequence_to_units(sequence: SequenceType) -> List[str]:
    if isinstance(sequence, str):
        return list(sequence)
    return [str(x) for x in list(sequence)]


def _restore_sequence_type(template: SequenceType, units: List[str]) -> SequenceType:
    if isinstance(template, str):
        return "".join(units)
    if isinstance(template, tuple):
        return tuple(units)
    return units


@dataclass
class UGRCConfig:
    # Top-K 候选规模（候选集实际为 Top-K + baseline）
    top_k: int = 5

    # 熵门控与目标函数参数
    beta: float = 1.0
    h0: float = 0.0
    h_max_threshold: float = 1.0
    gamma: float = 0.0
    bias_mode: str = "edit_cost"  # edit_cost / copy_punishment

    # 通用配置
    enforce_single_token: bool = True
    vocab_size: Optional[int] = None

    # 开关
    enable_ngram: bool = True

    @classmethod
    def from_autocsc(cls, **overrides: Any) -> "UGRCConfig":
        cfg = cls()
        try:
            import autocsc as ac

            cfg.top_k = int(getattr(ac, "UGRC_TOP_K", cfg.top_k))
            cfg.beta = float(getattr(ac, "UGRC_BETA", cfg.beta))
            cfg.h0 = float(getattr(ac, "UGRC_H0", cfg.h0))
            cfg.h_max_threshold = float(getattr(ac, "UGRC_H_MAX", cfg.h_max_threshold))
            cfg.gamma = float(getattr(ac, "UGRC_GAMMA", cfg.gamma))
            cfg.bias_mode = str(getattr(ac, "UGRC_BIAS_MODE", cfg.bias_mode))

            cfg.enforce_single_token = bool(getattr(ac, "UGRC_ENFORCE_SINGLE_TOKEN", cfg.enforce_single_token))
            cfg.enable_ngram = bool(getattr(ac, "UGRC_ENABLE_NGRAM", cfg.enable_ngram))
        except Exception:
            pass

        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(cfg, key):
                setattr(cfg, key, value)

        cfg.top_k = max(1, int(cfg.top_k))
        cfg.beta = max(0.0, float(cfg.beta))
        cfg.h0 = float(np.clip(float(cfg.h0), 0.0, 1.0 - 1e-6))
        cfg.h_max_threshold = float(np.clip(float(cfg.h_max_threshold), 0.0, 1.0))
        cfg.gamma = max(0.0, float(cfg.gamma))
        cfg.bias_mode = str(cfg.bias_mode).strip().lower().replace("-", "_")
        if cfg.bias_mode in {"edit", "edit_penalty"}:
            cfg.bias_mode = "edit_cost"
        if cfg.bias_mode in {"copy", "copy_punish", "copy_penalty"}:
            cfg.bias_mode = "copy_punishment"
        if cfg.bias_mode not in {"edit_cost", "copy_punishment"}:
            cfg.bias_mode = "edit_cost"
        return cfg


class UGRCDiagnosticsTracker:
    """
    评测脚本依赖的诊断计数器。
    """

    def __init__(self, top_k: int):
        self.top_k = int(top_k)
        self.total_samples = 0
        self.triggered_samples = 0
        self.samples_with_error = 0
        self.high_entropy_hits = 0
        self.in_topk_hits = 0
        self.rescue_hits = 0
        self.changed_samples = 0
        self.improved_samples = 0
        self.worsened_samples = 0

    def update(self, sample_diag: Dict[str, Any]):
        self.total_samples += 1
        if sample_diag.get("triggered", False):
            self.triggered_samples += 1
        if sample_diag.get("ugrc_changed", False):
            self.changed_samples += 1
        if sample_diag.get("improved", False):
            self.improved_samples += 1
        if sample_diag.get("worsened", False):
            self.worsened_samples += 1

        if not sample_diag.get("has_error", False):
            return

        self.samples_with_error += 1
        if sample_diag.get("high_entropy_hit", False):
            self.high_entropy_hits += 1
            if sample_diag.get("in_topk", False):
                self.in_topk_hits += 1
                if sample_diag.get("rescued", False):
                    self.rescue_hits += 1

    def summary(self) -> Dict[str, float]:
        return {
            "ugrc_trigger_rate": _safe_rate(self.triggered_samples, self.total_samples),
            "ugrc_change_rate": _safe_rate(self.changed_samples, self.triggered_samples),
            "ugrc_improve_rate": _safe_rate(self.improved_samples, self.triggered_samples),
            "ugrc_worsen_rate": _safe_rate(self.worsened_samples, self.triggered_samples),
            "high_entropy_hit_rate": _safe_rate(self.high_entropy_hits, self.samples_with_error),
            f"in_topk@{self.top_k}": _safe_rate(self.in_topk_hits, self.high_entropy_hits),
            f"rescue@{self.top_k}": _safe_rate(self.rescue_hits, self.in_topk_hits),
        }

    def summary_with_counts(self) -> Dict[str, Any]:
        result = self.summary()
        result.update(
            {
                "diag_total_samples": self.total_samples,
                "diag_triggered_samples": self.triggered_samples,
                "diag_samples_with_error": self.samples_with_error,
                "diag_high_entropy_hits": self.high_entropy_hits,
                "diag_in_topk_hits": self.in_topk_hits,
                "diag_rescue_hits": self.rescue_hits,
            }
        )
        return result


class UGRCIntervention:
    """
    UGRC 精简核心：
    - 输入：每个位置 entropy/topk + baseline token（top1）
    - 过程：选最高熵位置，按目标函数对该位置 Top-K+baseline 重打分
    - 输出：候选分数/熵门控日志
    """

    def __init__(
        self,
        tokenizer=None,
        config: Optional[UGRCConfig] = None,
        kenlm_model=None,
        token_normalizer: Optional[Callable[[str], Optional[str]]] = None,
        ngram_scorer: Optional[Callable[[SequenceType], float]] = None,
    ):
        self.tokenizer = tokenizer
        self.config = config or UGRCConfig.from_autocsc()
        self.kenlm_model = kenlm_model
        self.token_normalizer = token_normalizer
        self.external_ngram_scorer = ngram_scorer

        self._eps = 1e-12
        self._kenlm_cache: Dict[str, float] = {}
        self._token_norm_cache: Dict[int, str] = {}
        self._token_id_cache: Dict[str, int] = {}
        self._kenlm_scale_note = "ln"

    def _default_token_normalizer(self, token: str) -> Optional[str]:
        if token is None:
            return None
        text = str(token).replace("##", "")
        if text == "":
            return None
        if text.startswith("[") and text.endswith("]"):
            return None
        if self.config.enforce_single_token and len(text) != 1:
            return None
        return text

    def _normalize_token(self, token: str) -> Optional[str]:
        if self.token_normalizer is not None:
            return self.token_normalizer(token)
        return self._default_token_normalizer(token)

    @staticmethod
    def _to_python_list(values: Any) -> List[Any]:
        if values is None:
            return []
        if torch.is_tensor(values):
            return values.detach().cpu().tolist()
        if isinstance(values, np.ndarray):
            return values.tolist()
        return list(values)

    def _token_from_id(self, token_id: int) -> str:
        token_id = int(token_id)
        cached = self._token_norm_cache.get(token_id)
        if cached is not None:
            return str(cached)

        if self.tokenizer is None:
            return ""
        token = self.tokenizer.convert_ids_to_tokens([token_id])[0]
        norm = self._normalize_token(token)
        value = "" if norm is None else str(norm)

        if len(self._token_norm_cache) > 200000:
            self._token_norm_cache.clear()
        self._token_norm_cache[token_id] = value
        return value

    def _score_ngram_ln(self, sequence: SequenceType) -> float:
        if self.external_ngram_scorer is not None:
            self._kenlm_scale_note = "ln(外部scorer)"
            return float(self.external_ngram_scorer(sequence))

        if (not self.config.enable_ngram) or (self.kenlm_model is None):
            return 0.0

        text_with_spaces = _sequence_to_text_for_kenlm(sequence)
        if text_with_spaces in self._kenlm_cache:
            return float(self._kenlm_cache[text_with_spaces])

        # kenlm.Model.score 默认返回 log10 概率，这里统一转换为自然对数。
        raw_score_log10 = float(self.kenlm_model.score(text_with_spaces))
        ln_score = raw_score_log10 * float(np.log(10.0))
        self._kenlm_scale_note = "ln(由log10转换)"

        if len(self._kenlm_cache) > 200000:
            self._kenlm_cache.clear()
        self._kenlm_cache[text_with_spaces] = float(ln_score)
        return float(ln_score)

    def _bias_term_with_config(
        self,
        candidate_char: str,
        baseline_char: str,
        config: Optional[UGRCConfig] = None,
    ) -> float:
        """
        BiasTerm(c) 两种模式：
        1) edit_cost: -gamma * I(c != b_i)
        2) copy_punishment: -gamma * I(c == b_i)
        """
        cfg = config or self.config
        gamma = float(cfg.gamma)
        if gamma <= 0.0:
            return 0.0

        if cfg.bias_mode == "copy_punishment":
            indicator = 1.0 if candidate_char == baseline_char else 0.0
        else:
            indicator = 1.0 if candidate_char != baseline_char else 0.0

        return -gamma * indicator

    def _bias_term(self, candidate_char: str, baseline_char: str) -> float:
        return self._bias_term_with_config(
            candidate_char=candidate_char,
            baseline_char=baseline_char,
            config=self.config,
        )

    def _resolve_token_id(self, token_or_id: Any) -> Optional[int]:
        if token_or_id is None:
            return None
        if isinstance(token_or_id, (int, np.integer)):
            return int(token_or_id)
        if self.tokenizer is None:
            return None

        token = str(token_or_id)
        cached = self._token_id_cache.get(token)
        if cached is not None:
            return None if int(cached) < 0 else int(cached)

        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            if len(self._token_id_cache) > 200000:
                self._token_id_cache.clear()
            self._token_id_cache[token] = -1
            return None

        token_id = int(token_id)
        if token_id < 0:
            if len(self._token_id_cache) > 200000:
                self._token_id_cache.clear()
            self._token_id_cache[token] = -1
            return None

        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if unk_id is not None and token_id == int(unk_id):
            if len(self._token_id_cache) > 200000:
                self._token_id_cache.clear()
            self._token_id_cache[token] = -1
            return None
        if len(self._token_id_cache) > 200000:
            self._token_id_cache.clear()
        self._token_id_cache[token] = int(token_id)
        return token_id

    @staticmethod
    def _to_2d_int_rows(values: Optional[Sequence[Any]]) -> Optional[List[List[int]]]:
        if values is None:
            return None

        if torch.is_tensor(values):
            tensor = values.detach().cpu()
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return [[int(x) for x in row.tolist()] for row in tensor]

        if isinstance(values, np.ndarray):
            arr = values
            if arr.ndim == 1:
                arr = np.expand_dims(arr, axis=0)
            return [[int(x) for x in row.tolist()] for row in arr]

        rows: List[List[int]] = []
        for row in list(values):
            if torch.is_tensor(row):
                row_list = row.detach().cpu().tolist()
            elif isinstance(row, np.ndarray):
                row_list = row.tolist()
            else:
                row_list = list(row)
            rows.append([int(x) for x in row_list])
        return rows

    @staticmethod
    def _to_2d_float_rows(values: Optional[Sequence[Any]]) -> Optional[List[List[float]]]:
        if values is None:
            return None

        if torch.is_tensor(values):
            tensor = values.detach().cpu()
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return [[float(x) for x in row.tolist()] for row in tensor]

        if isinstance(values, np.ndarray):
            arr = values
            if arr.ndim == 1:
                arr = np.expand_dims(arr, axis=0)
            return [[float(x) for x in row.tolist()] for row in arr]

        rows: List[List[float]] = []
        for row in list(values):
            if torch.is_tensor(row):
                row_list = row.detach().cpu().tolist()
            elif isinstance(row, np.ndarray):
                row_list = row.tolist()
            else:
                row_list = list(row)
            rows.append([float(x) for x in row_list])
        return rows

    def _resolve_vocab_size(self, candidate_id_rows: Sequence[Sequence[int]]) -> int:
        vocab_size = int(getattr(self.config, "vocab_size", 0) or 0)
        if vocab_size <= 1 and self.tokenizer is not None:
            vocab_size = int(getattr(self.tokenizer, "vocab_size", 0) or 0)

        if vocab_size <= 1:
            max_id = -1
            for row in candidate_id_rows:
                if len(row) == 0:
                    continue
                row_max = int(max(row))
                if row_max > max_id:
                    max_id = row_max
            if max_id >= 0:
                vocab_size = int(max_id + 1)

        return max(2, int(vocab_size))

    def _build_gate_and_lambda(
        self,
        h_norm_value: float,
        config: Optional[UGRCConfig] = None,
    ) -> Tuple[float, float]:
        cfg = config or self.config
        h_norm = float(np.clip(float(h_norm_value), 0.0, 1.0))
        if h_norm > float(cfg.h_max_threshold):
            return 0.0, 0.0

        denom = max(1.0 - float(cfg.h0), float(self._eps))
        gate = float(np.clip((h_norm - float(cfg.h0)) / denom, 0.0, 1.0))
        lambda_i = float(np.clip(float(cfg.beta) * gate, 0.0, float(cfg.beta)))
        return gate, lambda_i

    def _build_entropy_detail(
        self,
        entropy_detail_raw: Sequence[Dict[str, Any]],
        config: Optional[UGRCConfig] = None,
    ) -> List[Dict[str, Any]]:
        cfg = config or self.config
        entropy_detail: List[Dict[str, Any]] = []
        for item in entropy_detail_raw:
            h_norm = float(item["h_norm"])
            gate, lambda_i = self._build_gate_and_lambda(h_norm_value=h_norm, config=cfg)
            entropy_detail.append(
                {
                    "position": int(item["position"]),
                    "entropy": float(item["entropy"]),
                    "h_max": float(item["h_max"]),
                    "h_norm": float(h_norm),
                    "h0": float(cfg.h0),
                    "gate": float(gate),
                    "lambda_i": float(lambda_i),
                    "h_max_threshold": float(cfg.h_max_threshold),
                    "entropy_vocab_size": int(item["entropy_vocab_size"]),
                }
            )
        entropy_detail.sort(key=lambda x: int(x["position"]))
        return entropy_detail

    def prepare_on_topk(
        self,
        sequence: SequenceType,
        *,
        positions: Optional[Sequence[int]] = None,
        baseline_tokens: Optional[Sequence[Optional[Any]]] = None,
        gold_tokens: Optional[Sequence[Optional[Any]]] = None,
        original_tokens: Optional[Sequence[Optional[Any]]] = None,
        entropy_norm_per_position: Optional[Sequence[Any]] = None,
        topk_token_ids_per_position: Optional[Sequence[Any]] = None,
        topk_log_probs_per_position: Optional[Sequence[Any]] = None,
        topk_probs_per_position: Optional[Sequence[Any]] = None,
        logits_per_position: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """
        预计算路径：把与 beta/h0/gamma 无关的候选信息先算好，便于评测/网格搜索复用。
        """
        # 兼容旧接口：若只提供了 probs 或 logits，则在这里一次性转换到标准输入。
        if topk_log_probs_per_position is None and topk_probs_per_position is not None:
            prob_rows = self._to_2d_float_rows(topk_probs_per_position)
            if prob_rows is not None:
                topk_log_probs_per_position = [
                    [float(np.log(max(float(prob), 1e-12))) for prob in row] for row in prob_rows
                ]

        if (
            (topk_token_ids_per_position is None or topk_log_probs_per_position is None or entropy_norm_per_position is None)
            and logits_per_position is not None
        ):
            logits_rows = self._to_2d_float_rows(logits_per_position)
            if logits_rows is not None and len(logits_rows) > 0:
                logits_tensor = torch.tensor(logits_rows, dtype=torch.float32)
                log_probs = torch.log_softmax(logits_tensor, dim=-1)
                probs = torch.exp(log_probs)

                vocab_size = int(log_probs.shape[-1])
                if vocab_size <= 1:
                    entropy_norm = torch.zeros(log_probs.shape[0], dtype=log_probs.dtype)
                else:
                    entropy = -(probs * log_probs).sum(dim=-1)
                    entropy_norm = torch.clamp(
                        entropy / max(float(np.log(float(vocab_size))), float(self._eps)),
                        min=0.0,
                        max=1.0,
                    )

                topk = min(int(self.config.top_k), int(log_probs.shape[-1]))
                topk_log_probs, topk_ids = torch.topk(log_probs, k=topk, dim=-1)
                topk_token_ids_per_position = topk_ids.tolist()
                topk_log_probs_per_position = topk_log_probs.tolist()
                entropy_norm_per_position = entropy_norm.tolist()

        topk_id_rows = self._to_2d_int_rows(topk_token_ids_per_position)
        topk_log_prob_rows = self._to_2d_float_rows(topk_log_probs_per_position)
        entropy_norm_rows = [float(x) for x in self._to_python_list(entropy_norm_per_position)]

        if topk_id_rows is None or topk_log_prob_rows is None or len(entropy_norm_rows) == 0:
            return {
                "triggered": False,
                "skip_reason": "未提供预计算的 entropy/topk",
            }

        row_count = len(topk_id_rows)
        if row_count == 0:
            return {
                "triggered": False,
                "skip_reason": "预计算候选为空",
            }

        if len(topk_log_prob_rows) != row_count:
            raise ValueError("topk_log_probs_per_position 与 topk_token_ids_per_position 长度不一致")
        if len(entropy_norm_rows) != row_count:
            raise ValueError("entropy_norm_per_position 与 topk_token_ids_per_position 长度不一致")

        if positions is None:
            position_list = list(range(row_count))
        else:
            position_list = [int(x) for x in self._to_python_list(positions)]
            if len(position_list) != row_count:
                raise ValueError("positions 与 topk_token_ids_per_position 长度不一致")

        def _load_optional_rows(values: Optional[Sequence[Any]], name: str):
            if values is None:
                return None
            rows = self._to_python_list(values)
            if len(rows) != row_count:
                raise ValueError(f"{name} 与 topk_token_ids_per_position 长度不一致")
            return rows

        baseline_rows = _load_optional_rows(baseline_tokens, "baseline_tokens")
        gold_rows = _load_optional_rows(gold_tokens, "gold_tokens")
        original_rows = _load_optional_rows(original_tokens, "original_tokens")

        seq_len = _sequence_len(sequence)
        skipped_positions: List[Dict[str, Any]] = []
        all_rows: List[Dict[str, Any]] = []
        baseline_units = _sequence_to_units(sequence)

        vocab_size = int(self._resolve_vocab_size(topk_id_rows))
        h_max_value = float(np.log(float(vocab_size)))

        for row_idx, pos in enumerate(position_list):
            if pos < 0 or pos >= seq_len:
                skipped_positions.append({"position": int(pos), "skip_reason": "位置越界"})
                continue

            row_topk_ids = [int(x) for x in topk_id_rows[row_idx]]
            row_topk_log_probs = [float(x) for x in topk_log_prob_rows[row_idx]]
            valid_count = min(len(row_topk_ids), len(row_topk_log_probs))
            row_topk_ids = row_topk_ids[:valid_count]
            row_topk_log_probs = row_topk_log_probs[:valid_count]

            if len(row_topk_ids) == 0:
                skipped_positions.append({"position": int(pos), "skip_reason": "topk 为空"})
                continue

            h_norm_i = float(np.clip(float(entropy_norm_rows[row_idx]), 0.0, 1.0))
            entropy_i = float(h_norm_i * h_max_value)

            original_raw = _sequence_get_unit(sequence, pos)
            if original_rows is not None and original_rows[row_idx] is not None:
                original_raw = original_rows[row_idx]
            original_char = self._normalize_token(str(original_raw))
            if original_char is None:
                original_char = str(original_raw)

            baseline_raw = baseline_rows[row_idx] if baseline_rows is not None else None
            baseline_token_id = self._resolve_token_id(baseline_raw)
            if baseline_token_id is None or baseline_token_id < 0 or baseline_token_id >= vocab_size:
                baseline_token_id = int(row_topk_ids[0])

            baseline_mlm_log_prob = None
            for tid, lp in zip(row_topk_ids, row_topk_log_probs):
                if int(tid) == int(baseline_token_id):
                    baseline_mlm_log_prob = float(lp)
                    break
            if baseline_mlm_log_prob is None:
                baseline_token_id = int(row_topk_ids[0])
                baseline_mlm_log_prob = float(row_topk_log_probs[0])

            baseline_token = self._token_from_id(int(baseline_token_id))
            if baseline_token == "" and baseline_raw is not None:
                baseline_token = str(baseline_raw)

            baseline_char = self._normalize_token(str(baseline_token)) if baseline_token is not None else None
            if baseline_char is None:
                baseline_char = original_char

            # baseline 直接给 id 时不再重复做 token->id 映射，减少 tokenizer 调用开销。
            if not isinstance(baseline_raw, (int, np.integer)):
                aligned_baseline_id = self._resolve_token_id(baseline_char)
                if (
                    aligned_baseline_id is not None
                    and aligned_baseline_id >= 0
                    and aligned_baseline_id < vocab_size
                ):
                    baseline_token_id = int(aligned_baseline_id)

            gold_char = None
            if gold_rows is not None and gold_rows[row_idx] is not None:
                gold_char = self._normalize_token(str(gold_rows[row_idx]))
                if gold_char is None:
                    gold_char = str(gold_rows[row_idx])

            baseline_units[int(pos)] = str(baseline_char)

            all_rows.append(
                {
                    "row_idx": int(row_idx),
                    "position": int(pos),
                    "entropy": float(entropy_i),
                    "h_max": float(h_max_value),
                    "h_norm": float(h_norm_i),
                    "entropy_vocab_size": int(vocab_size),
                    "original_char": str(original_char),
                    "baseline_char": str(baseline_char),
                    "baseline_token_id": int(baseline_token_id),
                    "baseline_mlm_log_prob": float(baseline_mlm_log_prob),
                    "gold_char": gold_char,
                    "topk_ids": row_topk_ids,
                    "topk_log_probs": row_topk_log_probs,
                }
            )

        if len(all_rows) == 0:
            return {
                "triggered": False,
                "skip_reason": "无可用位置",
                "skipped_positions": skipped_positions,
            }

        # y(base): 由 baseline 预测句子构建
        baseline_sequence = _restore_sequence_type(sequence, baseline_units)

        # 只改一个位置：选熵最大位置
        selected_row = max(all_rows, key=lambda x: (float(x["entropy"]), -int(x["position"])))
        selected_pos = int(selected_row["position"])
        selected_entropy = float(selected_row["entropy"])
        selected_h_max = float(selected_row["h_max"])
        selected_h_norm = float(selected_row["h_norm"])
        selected_entropy_vocab = int(selected_row["entropy_vocab_size"])
        selected_original_char = str(selected_row["original_char"])
        selected_baseline_char = str(selected_row["baseline_char"])
        selected_baseline_token_id = int(selected_row["baseline_token_id"])
        selected_baseline_mlm = float(selected_row["baseline_mlm_log_prob"])
        selected_topk_ids = [int(x) for x in selected_row["topk_ids"]]
        selected_topk_log_probs = [float(x) for x in selected_row["topk_log_probs"]]

        topk_limit = min(int(self.config.top_k), len(selected_topk_ids))
        top_ids = selected_topk_ids[:topk_limit]
        top_log_probs = selected_topk_log_probs[:topk_limit]

        candidates: List[Dict[str, Any]] = []
        strict_topk_tokens: List[str] = []
        seen_chars = set()

        def _add_candidate(char: str, token_id: int, mlm_log_prob: float, source: str):
            if char == "" or char in seen_chars:
                return
            seen_chars.add(char)
            candidates.append(
                {
                    "char": str(char),
                    "token": str(char),
                    "token_id": int(token_id),
                    "mlm_log_prob": float(mlm_log_prob),
                    "source": str(source),
                }
            )

        _add_candidate(
            selected_baseline_char,
            selected_baseline_token_id,
            selected_baseline_mlm,
            source="baseline",
        )
        for token_id, log_prob in zip(top_ids, top_log_probs):
            char = self._token_from_id(int(token_id))
            if char == "":
                continue
            if char not in strict_topk_tokens:
                strict_topk_tokens.append(char)
            _add_candidate(
                char,
                int(token_id),
                float(log_prob),
                source="topk",
            )

        if len(candidates) == 0:
            return {
                "triggered": False,
                "skip_reason": f"Top-{int(self.config.top_k)}+baseline 候选为空",
                "selected_position": int(selected_pos),
                "selected_entropy": float(selected_entropy),
                "selected_h_norm": float(selected_h_norm),
            }

        # 先缓存 y(base) 分数，避免重复计算。
        base_lm_score_ln = float(self._score_ngram_ln(baseline_sequence))

        prepared_candidates: List[Dict[str, Any]] = []
        for cand in candidates:
            cand_char = str(cand["char"])
            y_c = _sequence_replace_unit(baseline_sequence, selected_pos, cand_char)
            cand_lm_ln = float(self._score_ngram_ln(y_c))
            lm_delta = float(cand_lm_ln - base_lm_score_ln)
            mlm_delta = float(cand["mlm_log_prob"] - selected_baseline_mlm)

            prepared_candidates.append(
                {
                    "char": cand_char,
                    "token": cand_char,
                    "token_id": int(cand["token_id"]),
                    "source": str(cand["source"]),
                    "mlm_log_prob": float(cand["mlm_log_prob"]),
                    "baseline_mlm_log_prob": float(selected_baseline_mlm),
                    "mlm_delta": float(mlm_delta),
                    "lm_delta": float(lm_delta),
                    "kenlm_score_ln": float(cand_lm_ln),
                    "candidate_sentence": y_c,
                }
            )

        has_error = any(
            row.get("gold_char") is not None and str(row.get("gold_char")) != str(row.get("original_char"))
            for row in all_rows
        )

        return {
            "triggered": True,
            "has_error": bool(has_error),
            "candidate_positions": [int(selected_pos)],
            "selected_position": int(selected_pos),
            "selected_entropy": float(selected_entropy),
            "selected_h_norm": float(selected_h_norm),
            "selected_h_max": float(selected_h_max),
            "selected_entropy_vocab_size": int(selected_entropy_vocab),
            "baseline_sentence": baseline_sequence,
            "entropy_detail_raw": [
                {
                    "position": int(x["position"]),
                    "entropy": float(x["entropy"]),
                    "h_max": float(x["h_max"]),
                    "h_norm": float(x["h_norm"]),
                    "entropy_vocab_size": int(x["entropy_vocab_size"]),
                }
                for x in all_rows
            ],
            "prepared_candidates": {
                "position": int(selected_pos),
                "baseline_char": selected_baseline_char,
                "original_char": selected_original_char,
                "strict_topk_tokens": strict_topk_tokens,
                "strict_topk_chars": strict_topk_tokens,
                "baseline_token_id": int(selected_baseline_token_id),
                "baseline_mlm_log_prob": float(selected_baseline_mlm),
                "kenlm_base_score_ln": float(base_lm_score_ln),
                "candidate_rows": prepared_candidates,
            },
            "skipped_positions": skipped_positions,
            "kenlm_scale": str(self._kenlm_scale_note),
        }

    def score_prepared(
        self,
        prepared_result: Dict[str, Any],
        config: Optional[UGRCConfig] = None,
    ) -> Dict[str, Any]:
        if not prepared_result.get("triggered", False):
            return dict(prepared_result)

        cfg = config or self.config
        selected_pos = int(prepared_result["selected_position"])
        selected_entropy = float(prepared_result["selected_entropy"])
        selected_h_norm = float(prepared_result["selected_h_norm"])
        baseline_sequence = prepared_result["baseline_sentence"]
        entropy_detail = self._build_entropy_detail(
            entropy_detail_raw=prepared_result.get("entropy_detail_raw", []),
            config=cfg,
        )

        if selected_h_norm > float(cfg.h_max_threshold):
            return {
                "triggered": False,
                "skip_reason": (
                    f"H_norm={selected_h_norm:.6f} 超过 h_max={float(cfg.h_max_threshold):.6f}，保留 baseline"
                ),
                "candidate_positions": [int(selected_pos)],
                "selected_position": int(selected_pos),
                "selected_entropy": float(selected_entropy),
                "selected_h_norm": float(selected_h_norm),
                "selected_gate": 0.0,
                "selected_lambda": 0.0,
                "selected_h_max_threshold": float(cfg.h_max_threshold),
                "baseline_sentence": baseline_sequence,
                "entropy_detail": entropy_detail,
                "rescored_positions": [],
                "skipped_positions": prepared_result.get("skipped_positions", []),
                "kenlm_scale": prepared_result.get("kenlm_scale", str(self._kenlm_scale_note)),
            }

        selected_gate, selected_lambda = self._build_gate_and_lambda(
            h_norm_value=selected_h_norm,
            config=cfg,
        )
        prepared_candidates = prepared_result["prepared_candidates"]
        selected_baseline_char = str(prepared_candidates["baseline_char"])
        selected_original_char = str(prepared_candidates["original_char"])
        selected_baseline_token_id = int(prepared_candidates["baseline_token_id"])
        selected_baseline_mlm = float(prepared_candidates["baseline_mlm_log_prob"])
        strict_topk_tokens = list(prepared_candidates["strict_topk_tokens"])
        base_lm_score_ln = float(prepared_candidates["kenlm_base_score_ln"])

        scored_candidates: List[Dict[str, Any]] = []
        for cand in prepared_candidates["candidate_rows"]:
            cand_char = str(cand["char"])
            bias_term = float(
                self._bias_term_with_config(
                    candidate_char=cand_char,
                    baseline_char=selected_baseline_char,
                    config=cfg,
                )
            )
            total_score = float(cand["mlm_delta"]) + selected_lambda * float(cand["lm_delta"]) + bias_term
            scored_candidates.append(
                {
                    "char": cand_char,
                    "token": str(cand["token"]),
                    "token_id": int(cand["token_id"]),
                    "source": str(cand["source"]),
                    "mlm_log_prob": float(cand["mlm_log_prob"]),
                    "baseline_mlm_log_prob": float(selected_baseline_mlm),
                    "mlm_delta": float(cand["mlm_delta"]),
                    "mlm_term": float(cand["mlm_delta"]),
                    "lm_delta": float(cand["lm_delta"]),
                    "bias_term": float(bias_term),
                    "h_c": float(selected_entropy),
                    "h_c_norm": float(selected_h_norm),
                    "h_c_gate": float(selected_gate),
                    "lambda_c": float(selected_lambda),
                    "kenlm_score_ln": float(cand["kenlm_score_ln"]),
                    "candidate_sentence": cand["candidate_sentence"],
                    "total_score": float(total_score),
                }
            )

        scored_candidates.sort(key=lambda x: float(x["total_score"]), reverse=True)

        baseline_score = float("nan")
        baseline_in_candidates = False
        for item in scored_candidates:
            if str(item["char"]) == selected_baseline_char:
                baseline_score = float(item["total_score"])
                baseline_in_candidates = True
                break

        best_char = str(scored_candidates[0]["char"])
        best_score = float(scored_candidates[0]["total_score"])

        row_result = {
            "triggered": True,
            "position": int(selected_pos),
            "entropy": float(selected_entropy),
            "h_max": float(prepared_result["selected_h_max"]),
            "h_norm": float(selected_h_norm),
            "h0": float(cfg.h0),
            "gate": float(selected_gate),
            "lambda_i": float(selected_lambda),
            "h_max_threshold": float(cfg.h_max_threshold),
            "entropy_vocab_size": int(prepared_result["selected_entropy_vocab_size"]),
            "baseline_char": selected_baseline_char,
            "original_char": selected_original_char,
            "strict_topk_tokens": strict_topk_tokens,
            "strict_topk_chars": strict_topk_tokens,
            "baseline_token_id": int(selected_baseline_token_id),
            "baseline_mlm_log_prob": float(selected_baseline_mlm),
            "baseline_in_candidates": bool(baseline_in_candidates),
            "baseline_score": float(baseline_score),
            "best_char": best_char,
            "best_score": float(best_score),
            "scored_candidates": scored_candidates,
            "all_candidates": scored_candidates,
            "kenlm_base_score_ln": float(base_lm_score_ln),
            "kenlm_scale": prepared_result.get("kenlm_scale", str(self._kenlm_scale_note)),
            "beta": float(cfg.beta),
            "h0_config": float(cfg.h0),
            "gamma": float(cfg.gamma),
            "bias_mode": str(cfg.bias_mode),
            "objective": "mlm_delta + lambda_i*lm_delta + bias_term",
        }

        if cfg.bias_mode == "copy_punishment":
            row_result["bias_definition"] = "-gamma * I(c==b_i)"
        else:
            row_result["bias_definition"] = "-gamma * I(c!=b_i)"

        return {
            "triggered": True,
            "has_error": bool(prepared_result.get("has_error", False)),
            "candidate_positions": [int(selected_pos)],
            "selected_position": int(selected_pos),
            "selected_entropy": float(selected_entropy),
            "selected_h_norm": float(selected_h_norm),
            "selected_gate": float(selected_gate),
            "selected_lambda": float(selected_lambda),
            "selected_h_max_threshold": float(cfg.h_max_threshold),
            "baseline_sentence": baseline_sequence,
            "entropy_detail": entropy_detail,
            "rescored_positions": [row_result],
            "skipped_positions": prepared_result.get("skipped_positions", []),
            "kenlm_scale": prepared_result.get("kenlm_scale", str(self._kenlm_scale_note)),
        }

    def apply_on_topk(
        self,
        sequence: SequenceType,
        *,
        positions: Optional[Sequence[int]] = None,
        baseline_tokens: Optional[Sequence[Optional[Any]]] = None,
        gold_tokens: Optional[Sequence[Optional[Any]]] = None,
        original_tokens: Optional[Sequence[Optional[Any]]] = None,
        entropy_norm_per_position: Optional[Sequence[Any]] = None,
        topk_token_ids_per_position: Optional[Sequence[Any]] = None,
        topk_log_probs_per_position: Optional[Sequence[Any]] = None,
        topk_probs_per_position: Optional[Sequence[Any]] = None,
        logits_per_position: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        prepared_result = self.prepare_on_topk(
            sequence=sequence,
            positions=positions,
            baseline_tokens=baseline_tokens,
            gold_tokens=gold_tokens,
            original_tokens=original_tokens,
            entropy_norm_per_position=entropy_norm_per_position,
            topk_token_ids_per_position=topk_token_ids_per_position,
            topk_log_probs_per_position=topk_log_probs_per_position,
            topk_probs_per_position=topk_probs_per_position,
            logits_per_position=logits_per_position,
        )
        return self.score_prepared(prepared_result=prepared_result, config=self.config)

def load_kenlm_model(kenlm_path: Optional[str]):
    if kenlm_path is None:
        return None
    import kenlm  # pylint: disable=import-outside-toplevel

    return kenlm.Model(kenlm_path)
