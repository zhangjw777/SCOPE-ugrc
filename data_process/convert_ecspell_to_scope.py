from __future__ import annotations

import argparse
import os
import sys


REPO_PATH = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from scope_ugrc.data import ScopeTextProcessor, ensure_scope_records


def parse_input_files(value: str):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="把 ECSpell 风格数据转换成 SCOPE 评估缓存")
    parser.add_argument("--input_files", required=True, type=str, help="输入文件，多个文件用逗号分隔")
    parser.add_argument("--output_dir", required=True, type=str, help="转换后缓存目录")
    parser.add_argument("--bert_path", required=True, type=str, help="SCOPE 预训练模型目录")
    parser.add_argument("--max_length", default=512, type=int, help="最大序列长度")
    parser.add_argument("--overwrite", action="store_true", help="强制重建缓存")
    args = parser.parse_args()

    processor = ScopeTextProcessor(chinese_bert_path=args.bert_path, max_length=args.max_length)
    os.makedirs(args.output_dir, exist_ok=True)

    total_valid = 0
    total_filtered = 0
    for input_path in parse_input_files(args.input_files):
        cache_path, records, stats = ensure_scope_records(
            input_path=input_path,
            processor=processor,
            converted_dir=args.output_dir,
            overwrite=args.overwrite,
        )
        total_valid += int(stats.valid_samples)
        total_filtered += int(stats.skipped_length_mismatch)
        print(f"已处理: {input_path}")
        print(f"缓存输出: {cache_path}")
        print(
            "统计: "
            f"总行数={stats.total_lines}, "
            f"有效样本={stats.valid_samples}, "
            f"长度不一致过滤={stats.skipped_length_mismatch}, "
            f"空行过滤={stats.skipped_empty}, "
            f"格式错误过滤={stats.skipped_format}, "
            f"超长过滤={stats.skipped_max_length}"
        )
        print(f"缓存内样本数: {len(records)}")
        print("-" * 80)

    print(f"全部完成: 有效样本总数={total_valid}, 长度不一致过滤总数={total_filtered}")


if __name__ == "__main__":
    main()
