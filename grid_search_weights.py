from __future__ import annotations

import argparse
import itertools
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence

from tqdm.auto import tqdm

import eval_ugrc


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class SearchParameter:
    key: str
    display_name: str
    enable_search: bool
    fixed_value: float
    search_values: Sequence[float]

    def active_values(self) -> List[float]:
        if self.enable_search:
            values = _deduplicate_keep_order(self.search_values)
            if not values:
                raise ValueError(f"参数 {self.display_name} 开启搜索后不能为空")
            return values
        return [float(self.fixed_value)]


@dataclass
class SearchResult:
    combo: Dict[str, float]
    overall_result: Dict[str, float]
    per_file_result: Dict[str, Dict[str, float]]
    delta_vs_scope: Dict[str, float]


def _deduplicate_keep_order(values: Sequence[float]) -> List[float]:
    seen = set()
    uniq: List[float] = []
    for value in values:
        cur = float(value)
        if cur in seen:
            continue
        seen.add(cur)
        uniq.append(cur)
    return uniq


def build_search_parameters() -> List[SearchParameter]:
    return [
        SearchParameter(
            key="beta",
            display_name="UGRC_BETA",
            enable_search=True,
            fixed_value=1.2,
            search_values=[
                0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
                1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9,
                3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0,
            ],
        ),
        SearchParameter(
            key="gamma",
            display_name="UGRC_GAMMA",
            enable_search=True,
            fixed_value=0.0,
            search_values=[
                0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2,
                1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5,
                2.6, 2.7, 2.8, 2.9, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0,
            ],
        ),
        SearchParameter(
            key="h0",
            display_name="UGRC_H0",
            enable_search=False,
            fixed_value=0.0,
            search_values=[0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.13, 0.15],
        ),
    ]


def _build_grid(specs: Sequence[SearchParameter]) -> List[Dict[str, float]]:
    key_and_values = [(spec.key, spec.active_values()) for spec in specs]
    key_order = [item[0] for item in key_and_values]
    value_lists = [item[1] for item in key_and_values]
    combos: List[Dict[str, float]] = []
    for values in itertools.product(*value_lists):
        combos.append({key_order[index]: float(values[index]) for index in range(len(key_order))})
    return combos


def _clone_args(args: argparse.Namespace, **updates) -> argparse.Namespace:
    payload = dict(vars(args))
    payload.update(updates)
    return argparse.Namespace(**payload)


def _format_metric_line(metrics: Dict[str, float]) -> str:
    return (
        f"句检 F1={metrics['sent-detect-f1']:.2f}, "
        f"句改 F1={metrics['sent-correct-f1']:.2f}, "
        f"句改 P={metrics['sent-correct-p']:.2f}, "
        f"句改 R={metrics['sent-correct-r']:.2f}"
    )


def _format_combo(combo: Dict[str, float], specs: Sequence[SearchParameter]) -> str:
    parts: List[str] = []
    for spec in specs:
        if spec.key not in combo:
            continue
        parts.append(f"{spec.display_name}={combo[spec.key]}")
    return ", ".join(parts)


def _rank_results(results: Sequence[SearchResult]) -> List[SearchResult]:
    return sorted(
        list(results),
        key=lambda item: (
            item.overall_result["sent-correct-f1"],
            item.overall_result["sent-detect-f1"],
            item.overall_result["sent-correct-p"],
        ),
        reverse=True,
    )


def _write_summary(
    output_dir: str,
    specs: Sequence[SearchParameter],
    ranked_results: Sequence[SearchResult],
    scope_baseline: Dict[str, float],
    top_k: int,
) -> None:
    path = os.path.join(output_dir, "grid_search_results.txt")
    with open(path, "w", encoding="utf-8") as file_obj:
        file_obj.write("=" * 80 + "\n")
        file_obj.write("SCOPE-UGRC 网格搜索结果\n")
        file_obj.write("=" * 80 + "\n\n")
        file_obj.write(f"SCOPE 基线: {_format_metric_line(scope_baseline)}\n\n")

        file_obj.write("参数配置:\n")
        for spec in specs:
            if spec.enable_search:
                file_obj.write(f"  - {spec.display_name}: 搜索 {list(spec.active_values())}\n")
            else:
                file_obj.write(f"  - {spec.display_name}: 固定 {spec.fixed_value}\n")
        file_obj.write("\n")

        file_obj.write(f"总组合数: {len(ranked_results)}\n\n")
        show_top = min(int(top_k), len(ranked_results))
        file_obj.write(f"Top-{show_top} 结果:\n")
        for index, result in enumerate(ranked_results[:show_top], start=1):
            file_obj.write(
                f"  {index}. {_format_combo(result.combo, specs)} -> {_format_metric_line(result.overall_result)}\n"
            )
            if result.delta_vs_scope:
                file_obj.write(f"     相对 SCOPE 增益: {result.delta_vs_scope}\n")
        file_obj.write("\n")

        file_obj.write("全部结果:\n")
        for index, result in enumerate(ranked_results, start=1):
            file_obj.write(
                f"  {index}. {_format_combo(result.combo, specs)} -> {_format_metric_line(result.overall_result)}\n"
            )
            if result.delta_vs_scope:
                file_obj.write(f"     相对 SCOPE 增益: {result.delta_vs_scope}\n")
            for file_name, metrics in result.per_file_result.items():
                file_obj.write(f"     {file_name}: {_format_metric_line(metrics)}\n")
        file_obj.write("\n")

    logger.info("网格搜索结果已写入: %s", path)


def _parse_args() -> argparse.Namespace:
    parser = eval_ugrc.build_parser(description="基于 SCOPE 推理缓存的 UGRC 网格搜索")
    parser.add_argument("--top_k", default=10, type=int, help="结果文件展示的 Top-K 数量")
    parser.add_argument("--save_best_predictions", action="store_true", help="保存最优参数下的预测结果")
    args = parser.parse_args()
    if not args.output_dir:
        parser.error("网格搜索必须显式提供 --output_dir")
    return args


def main():
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    args.decode_mode = "both"
    args.disable_write_eval_results = True
    args.save_predictions = False
    args.force_prepare_ugrc_cache = True

    specs = build_search_parameters()
    combos = _build_grid(specs)

    logger.info("开始构建评估缓存，只会执行一次模型前向与 UGRC 预计算")
    runtime = eval_ugrc.create_runtime(args)
    baseline_result = eval_ugrc.evaluate(args=args, runtime=runtime, write_outputs=False)
    scope_baseline = baseline_result["results"]["scope"]["overall"]
    logger.info("SCOPE 基线: %s", _format_metric_line(scope_baseline))
    logger.info("总组合数: %d", len(combos))

    all_results: List[SearchResult] = []
    progress = tqdm(combos, total=len(combos), desc="搜索参数", leave=False)
    for combo in progress:
        override_config = eval_ugrc.build_ugrc_config_from_args(args, overrides=combo)
        combo_result = eval_ugrc.evaluate(
            args=args,
            runtime=runtime,
            override_ugrc_config=override_config,
            write_outputs=False,
        )
        overall_result = combo_result["results"]["scope_ugrc"]["overall"]
        per_file_result = combo_result["results"]["scope_ugrc"]["per_file"]
        delta_vs_scope = combo_result["results"].get("delta", {})
        all_results.append(
            SearchResult(
                combo=combo,
                overall_result=overall_result,
                per_file_result=per_file_result,
                delta_vs_scope=delta_vs_scope,
            )
        )
        progress.set_postfix({"句改F1": f"{overall_result['sent-correct-f1']:.2f}"})

    ranked_results = _rank_results(all_results)
    best_result = ranked_results[0]
    logger.info("最优参数: %s", _format_combo(best_result.combo, specs))
    logger.info("最优结果: %s", _format_metric_line(best_result.overall_result))

    _write_summary(
        output_dir=args.output_dir,
        specs=specs,
        ranked_results=ranked_results,
        scope_baseline=scope_baseline,
        top_k=args.top_k,
    )

    if args.save_best_predictions:
        best_dir = os.path.join(args.output_dir, "best_predictions")
        best_args = _clone_args(
            args,
            output_dir=best_dir,
            disable_write_eval_results=False,
            save_predictions=True,
        )
        best_config = eval_ugrc.build_ugrc_config_from_args(args, overrides=best_result.combo)
        eval_ugrc.evaluate(
            args=best_args,
            runtime=runtime,
            override_ugrc_config=best_config,
            write_outputs=True,
        )
        logger.info("最优参数预测结果目录: %s", best_dir)


if __name__ == "__main__":
    main()
