from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from scope_ugrc.data import ScopeTextProcessor, ensure_scope_records
from scope_ugrc.inference import ScopeUGRCEvaluator
from ugrc import UGRCConfig


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class EvalUGRCRuntime:
    evaluator: ScopeUGRCEvaluator
    feature_cache: Dict[str, List[Dict[str, Any]]]
    converted_files: Dict[str, str]
    data_stats: Dict[str, Dict[str, int]]


def parse_input_files(value: str) -> List[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _make_display_name(path: str, existing_names: Dict[str, Any]) -> str:
    base_name = os.path.basename(path)
    if base_name not in existing_names:
        return base_name

    stem, ext = os.path.splitext(base_name)
    index = 1
    while True:
        candidate = f"{stem}_{index}{ext}"
        if candidate not in existing_names:
            return candidate
        index += 1


def build_ugrc_config_from_args(
    args: argparse.Namespace,
    overrides: Optional[Dict[str, Any]] = None,
) -> UGRCConfig:
    config_kwargs: Dict[str, Any] = {
        "enable_ngram": not bool(getattr(args, "ugrc_disable_ngram", False)),
    }

    mapping = {
        "ugrc_top_k": "top_k",
        "ugrc_beta": "beta",
        "ugrc_h0": "h0",
        "ugrc_h_max": "h_max_threshold",
        "ugrc_gamma": "gamma",
        "ugrc_bias_mode": "bias_mode",
    }
    for arg_name, config_name in mapping.items():
        value = getattr(args, arg_name, None)
        if value is None:
            continue
        config_kwargs[config_name] = value

    if overrides:
        config_kwargs.update(overrides)

    return UGRCConfig.from_autocsc(**config_kwargs)


def build_parser(description: str = "评估 SCOPE 与 SCOPE-UGRC") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--bert_path", required=True, type=str, help="SCOPE 预训练模型目录")
    parser.add_argument("--ckpt_path", required=True, type=str, help="SCOPE 微调权重路径")
    parser.add_argument("--test_files", required=True, type=str, help="待评估文件，多个文件用逗号分隔")
    parser.add_argument(
        "--converted_dir",
        default=os.path.join("outputs", "converted_scope_eval"),
        type=str,
        help="原始文本转换后的缓存目录",
    )
    parser.add_argument("--overwrite_converted", action="store_true", help="强制重建评估缓存")
    parser.add_argument("--max_length", default=512, type=int, help="最大序列长度")
    parser.add_argument("--eval_batch_size", default=32, type=int, help="推理 batch size")
    parser.add_argument("--num_workers", default=0, type=int, help="DataLoader worker 数量")
    parser.add_argument("--scope_refine_steps", default=1, type=int, choices=[0, 1], help="SCOPE 额外迭代次数")
    parser.add_argument(
        "--decode_mode",
        default="both",
        choices=["scope", "scope-ugrc", "both"],
        help="评估模式",
    )
    parser.add_argument("--kenlm_path", default=None, type=str, help="KenLM 模型路径")
    parser.add_argument("--ugrc_top_k", default=5, type=int, help="UGRC Top-K 候选规模")
    parser.add_argument("--ugrc_beta", default=None, type=float, help="UGRC beta")
    parser.add_argument("--ugrc_h0", default=None, type=float, help="UGRC h0")
    parser.add_argument("--ugrc_h_max", default=None, type=float, help="UGRC 高熵截断阈值")
    parser.add_argument("--ugrc_gamma", default=None, type=float, help="UGRC gamma")
    parser.add_argument("--ugrc_bias_mode", default=None, type=str, help="UGRC 偏置模式")
    parser.add_argument("--ugrc_disable_ngram", action="store_true", help="关闭 ngram 重打分")
    parser.add_argument("--ugrc_tau", default=0.0, type=float, help="UGRC 接受阈值")
    parser.add_argument("--device", default=None, type=str, help="指定设备，例如 cuda:0 / cpu")
    parser.add_argument("--no_cuda", action="store_true", help="强制使用 CPU")
    parser.add_argument("--output_dir", default=None, type=str, help="评估结果输出目录")
    parser.add_argument("--save_predictions", action="store_true", help="保存逐样本预测文本")
    parser.add_argument("--disable_write_eval_results", action="store_true", help="不写出结果文件")
    parser.add_argument("--disable_progress", action="store_true", help="关闭进度条")
    return parser


def create_runtime(args: argparse.Namespace) -> EvalUGRCRuntime:
    device = "cpu" if getattr(args, "no_cuda", False) else getattr(args, "device", None)
    processor = ScopeTextProcessor(chinese_bert_path=args.bert_path, max_length=args.max_length)

    records_by_file: Dict[str, List[Dict[str, Any]]] = {}
    converted_files: Dict[str, str] = {}
    data_stats: Dict[str, Dict[str, int]] = {}
    for input_path in parse_input_files(args.test_files):
        cache_path, records, stats = ensure_scope_records(
            input_path=input_path,
            processor=processor,
            converted_dir=args.converted_dir,
            overwrite=bool(getattr(args, "overwrite_converted", False)),
        )
        display_name = _make_display_name(input_path, records_by_file)
        records_by_file[display_name] = records
        converted_files[display_name] = cache_path
        data_stats[display_name] = stats.to_dict()

    base_ugrc_config = build_ugrc_config_from_args(args)
    evaluator = ScopeUGRCEvaluator(
        bert_path=args.bert_path,
        ckpt_path=args.ckpt_path,
        processor=processor,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        device=device,
        scope_refine_steps=args.scope_refine_steps,
        ugrc_base_config=base_ugrc_config,
        kenlm_path=args.kenlm_path,
        disable_progress=bool(getattr(args, "disable_progress", False)),
    )
    need_ugrc_cache = args.decode_mode in ("scope-ugrc", "both") or bool(getattr(args, "force_prepare_ugrc_cache", False))
    feature_cache = evaluator.build_feature_cache(
        records_by_file=records_by_file,
        need_ugrc_cache=need_ugrc_cache,
    )

    return EvalUGRCRuntime(
        evaluator=evaluator,
        feature_cache=feature_cache,
        converted_files=converted_files,
        data_stats=data_stats,
    )


def _config_to_dict(config: UGRCConfig) -> Dict[str, Any]:
    return {
        "top_k": int(config.top_k),
        "beta": float(config.beta),
        "h0": float(config.h0),
        "h_max_threshold": float(config.h_max_threshold),
        "gamma": float(config.gamma),
        "bias_mode": str(config.bias_mode),
        "enable_ngram": bool(config.enable_ngram),
    }


def _write_prediction_files(
    prediction_cache: Dict[str, Dict[str, List[Dict[str, str]]]],
    output_dir: str,
) -> None:
    for mode_name, per_file_predictions in prediction_cache.items():
        for file_name, predictions in per_file_predictions.items():
            safe_name = os.path.splitext(os.path.basename(file_name))[0]
            path = os.path.join(output_dir, f"{safe_name}.{mode_name}.txt")
            with open(path, "w", encoding="utf-8") as file_obj:
                for item in predictions:
                    file_obj.write(f"{item['id']}\t{item['prediction']}\n")
            logger.info("预测结果已写入: %s", path)


def _write_result_json(result: Dict[str, Any], output_dir: str) -> str:
    path = os.path.join(output_dir, "eval_ugrc_results.json")
    with open(path, "w", encoding="utf-8") as file_obj:
        json.dump(result, file_obj, ensure_ascii=False, indent=2)
    logger.info("评估结果已写入: %s", path)
    return path


def evaluate(
    args: argparse.Namespace,
    runtime: Optional[EvalUGRCRuntime] = None,
    override_ugrc_config: Optional[UGRCConfig] = None,
    write_outputs: Optional[bool] = None,
) -> Dict[str, Any]:
    runtime = runtime or create_runtime(args)
    active_ugrc_config = override_ugrc_config or build_ugrc_config_from_args(args)
    should_write = (not bool(args.disable_write_eval_results)) if write_outputs is None else bool(write_outputs)
    need_predictions = bool(args.save_predictions) and should_write and bool(args.output_dir)

    eval_results, prediction_cache = runtime.evaluator.evaluate_from_feature_cache(
        feature_cache=runtime.feature_cache,
        decode_mode=args.decode_mode,
        ugrc_config=active_ugrc_config if args.decode_mode in ("scope-ugrc", "both") else None,
        acceptance_threshold=float(args.ugrc_tau),
        return_predictions=need_predictions,
    )

    result = {
        "results": eval_results,
        "data_stats": runtime.data_stats,
        "converted_files": runtime.converted_files,
        "ugrc_config": _config_to_dict(active_ugrc_config),
    }

    if should_write and args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        _write_result_json(result=result, output_dir=args.output_dir)
        if need_predictions and prediction_cache is not None:
            _write_prediction_files(prediction_cache=prediction_cache, output_dir=args.output_dir)

    return result


def log_result_summary(result: Dict[str, Any]) -> None:
    eval_results = result["results"]
    if "scope" in eval_results:
        scope_metrics = eval_results["scope"]["overall"]
        logger.info(
            "SCOPE: 句检 F1=%.2f, 句改 F1=%.2f",
            scope_metrics["sent-detect-f1"],
            scope_metrics["sent-correct-f1"],
        )
    if "scope_ugrc" in eval_results:
        scope_ugrc_metrics = eval_results["scope_ugrc"]["overall"]
        logger.info(
            "SCOPE-UGRC: 句检 F1=%.2f, 句改 F1=%.2f",
            scope_ugrc_metrics["sent-detect-f1"],
            scope_ugrc_metrics["sent-correct-f1"],
        )
    if eval_results.get("delta"):
        logger.info("UGRC 增益: %s", json.dumps(eval_results["delta"], ensure_ascii=False))


def main():
    parser = build_parser()
    args = parser.parse_args()
    result = evaluate(args)
    log_result_summary(result)


if __name__ == "__main__":
    main()
