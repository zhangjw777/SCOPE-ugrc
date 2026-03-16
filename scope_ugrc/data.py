from __future__ import annotations

import hashlib
import json
import os
import pickle
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

from datasets.chinese_bert_dataset import ChineseBertDataset


@dataclass
class ConversionStats:
    total_lines: int = 0
    valid_samples: int = 0
    skipped_format: int = 0
    skipped_length_mismatch: int = 0
    skipped_empty: int = 0
    skipped_max_length: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def normalize_spaced_sentence(text: str) -> str:
    return "".join(str(text).strip().split())


def _safe_file_stem(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    return name.replace(" ", "_")


def build_scope_cache_path(raw_path: str, output_dir: str, max_length: int) -> str:
    abs_path = os.path.abspath(raw_path)
    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:10]
    file_name = f"{_safe_file_stem(raw_path)}.scope.max{int(max_length)}.{digest}.pkl"
    return os.path.join(output_dir, file_name)


class ScopeTextProcessor(ChineseBertDataset):
    def __init__(self, chinese_bert_path: str, max_length: int = 512):
        super().__init__(data_path="", chinese_bert_path=chinese_bert_path, max_length=max_length)
        self.hf_tokenizer = BertTokenizer.from_pretrained(chinese_bert_path)
        self.cls_token_id = int(self.hf_tokenizer.cls_token_id)
        self.sep_token_id = int(self.hf_tokenizer.sep_token_id)
        self.pad_token_id = int(self.hf_tokenizer.pad_token_id)

    @staticmethod
    def build_tokens_size_from_encoding(encoded) -> List[int]:
        tokens = encoded.tokens[1:-1]
        tokens_size: List[int] = []
        for token in tokens:
            if token == "[UNK]":
                tokens_size.append(1)
            elif token.startswith("##"):
                tokens_size.append(len(token) - 2)
            else:
                tokens_size.append(len(token))
        return tokens_size

    def build_eval_record(
        self,
        sample_id: str,
        src: str,
        tgt: str,
        source_file: Optional[str] = None,
        line_no: Optional[int] = None,
    ) -> Dict[str, Any]:
        if len(src) != len(tgt):
            raise ValueError("源句和目标句长度不一致")

        encoded = self.tokenizer.encode(src)
        if len(encoded.ids) > self.max_length:
            raise ValueError("样本长度超过最大长度")

        return {
            "id": sample_id,
            "src": src,
            "tgt": tgt,
            "tokens_size": self.build_tokens_size_from_encoding(encoded),
            "input_ids": list(encoded.ids),
            "pinyin_ids": self.convert_sentence_to_pinyin_ids(src, encoded),
            "source_file": source_file,
            "line_no": int(line_no) if line_no is not None else None,
        }

    def decode_token_ids(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        return "".join(self.tokenizer.decode([int(x) for x in token_ids]).split(" "))

    def convert_ids_to_units(
        self,
        token_ids: Sequence[int],
        fallback_text: Optional[str] = None,
    ) -> List[str]:
        tokens = self.hf_tokenizer.convert_ids_to_tokens([int(x) for x in token_ids])
        fallback_chars = list(fallback_text) if fallback_text is not None else None
        units: List[str] = []
        for index, token in enumerate(tokens):
            if token.startswith("##"):
                units.append(token[2:])
                continue
            if token == self.hf_tokenizer.unk_token and fallback_chars is not None and index < len(fallback_chars):
                units.append(fallback_chars[index])
                continue
            units.append(token)
        return units

    def convert_pred_ids_to_text(
        self,
        pred_ids: Sequence[int],
        token_sizes: Sequence[int],
    ) -> str:
        tokens = self.hf_tokenizer.convert_ids_to_tokens([int(x) for x in pred_ids])
        tokens = [token[2:] if token.startswith("##") else token for token in tokens]
        tokens = [token if token != self.hf_tokenizer.unk_token else "U" for token in tokens]

        rebuilt_tokens: List[str] = []
        for token_size, token in zip(token_sizes, tokens):
            piece = str(token)[: int(token_size)]
            if len(piece) < int(token_size):
                piece += "x" * (int(token_size) - len(piece))
            rebuilt_tokens.append(piece)
        return "".join(rebuilt_tokens)

    def rebuild_pinyin_from_token_ids(
        self,
        token_ids: Sequence[int],
        expected_length: int,
    ) -> Optional[List[List[int]]]:
        sentence = self.decode_token_ids(token_ids)
        encoded = self.tokenizer.encode(sentence)
        if len(encoded.ids) != int(expected_length):
            return None
        return self.convert_sentence_to_pinyin_ids(sentence, encoded)


def build_scope_records_from_parallel_file(
    input_path: str,
    processor: ScopeTextProcessor,
) -> Tuple[List[Dict[str, Any]], ConversionStats]:
    stats = ConversionStats()
    records: List[Dict[str, Any]] = []
    file_tag = _safe_file_stem(input_path)

    with open(input_path, "r", encoding="utf-8") as file_obj:
        for line_no, raw_line in enumerate(file_obj, start=1):
            stats.total_lines += 1
            line = raw_line.rstrip("\n")
            if not line.strip():
                stats.skipped_empty += 1
                continue

            parts = line.split("\t")
            if len(parts) != 2:
                stats.skipped_format += 1
                continue

            src = normalize_spaced_sentence(parts[0])
            tgt = normalize_spaced_sentence(parts[1])
            if (not src) or (not tgt):
                stats.skipped_empty += 1
                continue
            if len(src) != len(tgt):
                stats.skipped_length_mismatch += 1
                continue

            sample_id = f"{file_tag}-{line_no:06d}"
            try:
                record = processor.build_eval_record(
                    sample_id=sample_id,
                    src=src,
                    tgt=tgt,
                    source_file=os.path.basename(input_path),
                    line_no=line_no,
                )
            except ValueError as exc:
                if "最大长度" in str(exc):
                    stats.skipped_max_length += 1
                    continue
                raise

            records.append(record)
            stats.valid_samples += 1

    return records, stats


def save_scope_records(
    output_path: str,
    records: Sequence[Dict[str, Any]],
    stats: Optional[ConversionStats] = None,
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as file_obj:
        pickle.dump(list(records), file_obj)

    if stats is not None:
        meta_path = f"{output_path}.meta.json"
        with open(meta_path, "w", encoding="utf-8") as file_obj:
            json.dump(stats.to_dict(), file_obj, ensure_ascii=False, indent=2)


def load_scope_records(input_path: str) -> List[Dict[str, Any]]:
    with open(input_path, "rb") as file_obj:
        return list(pickle.load(file_obj))


def load_conversion_stats(cache_path: str) -> Optional[ConversionStats]:
    meta_path = f"{cache_path}.meta.json"
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    return ConversionStats(**payload)


def enrich_scope_records(
    records: Sequence[Dict[str, Any]],
    processor: ScopeTextProcessor,
) -> List[Dict[str, Any]]:
    enriched_records: List[Dict[str, Any]] = []
    for record in records:
        if all(key in record for key in ("tokens_size", "input_ids", "pinyin_ids")):
            enriched_records.append(dict(record))
            continue

        rebuilt = processor.build_eval_record(
            sample_id=str(record["id"]),
            src=str(record["src"]),
            tgt=str(record["tgt"]),
            source_file=record.get("source_file"),
            line_no=record.get("line_no"),
        )
        merged = dict(record)
        merged.update(rebuilt)
        enriched_records.append(merged)
    return enriched_records


def ensure_scope_records(
    input_path: str,
    processor: ScopeTextProcessor,
    converted_dir: Optional[str] = None,
    overwrite: bool = False,
) -> Tuple[str, List[Dict[str, Any]], ConversionStats]:
    if input_path.lower().endswith(".pkl"):
        records = enrich_scope_records(load_scope_records(input_path), processor)
        stats = load_conversion_stats(input_path)
        if stats is None:
            stats = ConversionStats(total_lines=len(records), valid_samples=len(records))
        return input_path, records, stats

    if converted_dir is None:
        raise ValueError("原始文本评估时必须提供 converted_dir")

    cache_path = build_scope_cache_path(
        raw_path=input_path,
        output_dir=converted_dir,
        max_length=processor.max_length,
    )
    if (not overwrite) and os.path.exists(cache_path):
        records = enrich_scope_records(load_scope_records(cache_path), processor)
        stats = load_conversion_stats(cache_path)
        if stats is None:
            stats = ConversionStats(total_lines=len(records), valid_samples=len(records))
        return cache_path, records, stats

    records, stats = build_scope_records_from_parallel_file(input_path=input_path, processor=processor)
    save_scope_records(output_path=cache_path, records=records, stats=stats)
    return cache_path, records, stats


class ScopeEvalDataset(Dataset):
    def __init__(self, records: Sequence[Dict[str, Any]]):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.records[index]


def collate_eval_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    batch_size = len(batch)
    max_length = max(len(sample["input_ids"]) for sample in batch)

    input_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    pinyin_ids = torch.zeros((batch_size, max_length, 8), dtype=torch.long)
    seq_lengths: List[int] = []
    ids: List[str] = []
    srcs: List[str] = []
    tgts: List[str] = []
    tokens_sizes: List[List[int]] = []

    for sample_index, sample in enumerate(batch):
        sample_input_ids = torch.tensor(sample["input_ids"], dtype=torch.long)
        sample_pinyin_ids = torch.tensor(sample["pinyin_ids"], dtype=torch.long)
        cur_length = int(sample_input_ids.size(0))

        input_ids[sample_index, :cur_length] = sample_input_ids
        pinyin_ids[sample_index, :cur_length, :] = sample_pinyin_ids

        seq_lengths.append(cur_length)
        ids.append(str(sample["id"]))
        srcs.append(str(sample["src"]))
        tgts.append(str(sample["tgt"]))
        tokens_sizes.append([int(x) for x in sample["tokens_size"]])

    return {
        "input_ids": input_ids,
        "pinyin_ids": pinyin_ids,
        "seq_lengths": seq_lengths,
        "ids": ids,
        "srcs": srcs,
        "tgts": tgts,
        "tokens_sizes": tokens_sizes,
    }
