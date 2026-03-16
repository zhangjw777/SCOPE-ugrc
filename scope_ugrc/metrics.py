from __future__ import annotations

from typing import Dict, List, Sequence


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 0.0 else 0.0


def build_sentence_edit_item(sample_id: str, source: str, target: str) -> List:
    if len(source) != len(target):
        raise ValueError(f"样本 {sample_id} 的文本长度不一致: {len(source)} != {len(target)}")

    item: List = [sample_id]
    for index, (src_char, tgt_char) in enumerate(zip(source, target), start=1):
        if src_char != tgt_char:
            item.append((index, tgt_char))
    return item


def _sent_metric_detect(preds: Sequence[List], targs: Sequence[List]) -> Dict[str, float]:
    tp = 0
    targ_p = 0
    pred_p = 0
    hit = 0
    for pred_item, targ_item in zip(preds, targs):
        pred = sorted(pred_item[1:])
        targ = sorted(targ_item[1:])
        if targ:
            targ_p += 1
        if pred:
            pred_p += 1
        same_positions = len(pred) == len(targ) and all(pred_pos == targ_pos for (pred_pos, _), (targ_pos, _) in zip(pred, targ))
        if same_positions:
            hit += 1
        if pred and same_positions:
            tp += 1

    precision = _safe_div(tp, pred_p)
    recall = _safe_div(tp, targ_p)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    acc = _safe_div(hit, len(targs))
    return {
        "sent-detect-acc": acc * 100.0,
        "sent-detect-p": precision * 100.0,
        "sent-detect-r": recall * 100.0,
        "sent-detect-f1": f1 * 100.0,
    }


def _sent_metric_correct(preds: Sequence[List], targs: Sequence[List]) -> Dict[str, float]:
    tp = 0
    targ_p = 0
    pred_p = 0
    hit = 0
    for pred_item, targ_item in zip(preds, targs):
        pred = sorted(pred_item[1:])
        targ = sorted(targ_item[1:])
        if targ:
            targ_p += 1
        if pred:
            pred_p += 1
        if pred == targ:
            hit += 1
        if pred and pred == targ:
            tp += 1

    precision = _safe_div(tp, pred_p)
    recall = _safe_div(tp, targ_p)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    acc = _safe_div(hit, len(targs))
    return {
        "sent-correct-acc": acc * 100.0,
        "sent-correct-p": precision * 100.0,
        "sent-correct-r": recall * 100.0,
        "sent-correct-f1": f1 * 100.0,
    }


def evaluate_sentence_level(
    records: Sequence[Dict[str, str]],
    predictions: Sequence[str],
) -> Dict[str, float]:
    if len(records) != len(predictions):
        raise ValueError("评估样本数与预测数不一致")

    pred_items: List[List] = []
    targ_items: List[List] = []
    error_count = 0
    pred_change_count = 0
    for record, pred in zip(records, predictions):
        sample_id = str(record["id"])
        src = str(record["src"])
        tgt = str(record["tgt"])
        pred_text = str(pred)
        if len(src) != len(pred_text):
            raise ValueError(f"样本 {sample_id} 的预测长度与源句长度不一致")

        pred_item = build_sentence_edit_item(sample_id=sample_id, source=src, target=pred_text)
        targ_item = build_sentence_edit_item(sample_id=sample_id, source=src, target=tgt)
        pred_items.append(pred_item)
        targ_items.append(targ_item)
        if len(targ_item) > 1:
            error_count += 1
        if len(pred_item) > 1:
            pred_change_count += 1

    results: Dict[str, float] = {
        "sample-count": float(len(records)),
        "error-sample-count": float(error_count),
        "pred-change-sample-count": float(pred_change_count),
    }
    results.update(_sent_metric_detect(preds=pred_items, targs=targ_items))
    results.update(_sent_metric_correct(preds=pred_items, targs=targ_items))
    return results


def compute_metric_delta(base_metrics: Dict[str, float], target_metrics: Dict[str, float]) -> Dict[str, float]:
    keys = (
        "sent-detect-p",
        "sent-detect-r",
        "sent-detect-f1",
        "sent-correct-p",
        "sent-correct-r",
        "sent-correct-f1",
    )
    return {f"{key}-delta": float(target_metrics.get(key, 0.0)) - float(base_metrics.get(key, 0.0)) for key in keys}
