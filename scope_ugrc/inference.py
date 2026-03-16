from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import BertConfig

from models.modeling_multitask import Dynamic_GlyceBertForMultiTask
from scope_ugrc.data import ScopeEvalDataset, ScopeTextProcessor, collate_eval_batch
from scope_ugrc.metrics import compute_metric_delta, evaluate_sentence_level
from ugrc import UGRCConfig, UGRCIntervention, load_kenlm_model


class ScopeUGRCEvaluator(object):
    def __init__(
        self,
        bert_path: str,
        ckpt_path: str,
        processor: ScopeTextProcessor,
        batch_size: int = 32,
        num_workers: int = 0,
        device: Optional[str] = None,
        scope_refine_steps: int = 1,
        ugrc_base_config: Optional[UGRCConfig] = None,
        kenlm_path: Optional[str] = None,
        disable_progress: bool = False,
    ):
        if scope_refine_steps not in (0, 1):
            raise ValueError("当前只支持 0 或 1 次 SCOPE 迭代推理")

        self.processor = processor
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.scope_refine_steps = int(scope_refine_steps)
        self.disable_progress = bool(disable_progress)
        self.device = self._resolve_device(device=device)
        self.model = self._load_model(bert_path=bert_path, ckpt_path=ckpt_path, device=self.device)
        self.vocab_size = int(self.model.config.vocab_size)
        self.log_vocab_size = max(float(math.log(float(self.vocab_size))), 1e-12)
        self.kenlm_model = load_kenlm_model(kenlm_path)

        self.ugrc_base_config = ugrc_base_config or UGRCConfig.from_autocsc(
            top_k=5,
            vocab_size=self.vocab_size,
            enable_ngram=self.kenlm_model is not None,
        )
        self.intervention = UGRCIntervention(
            tokenizer=self.processor.hf_tokenizer,
            config=self.ugrc_base_config,
            kenlm_model=self.kenlm_model,
        )

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def _load_model(bert_path: str, ckpt_path: str, device: torch.device):
        BertConfig.from_pretrained(bert_path, output_hidden_states=False)
        model = Dynamic_GlyceBertForMultiTask.from_pretrained(bert_path)

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        new_state_dict = OrderedDict()
        for key, value in state_dict.items():
            if key.startswith("model."):
                new_state_dict[key[6:]] = value
            else:
                new_state_dict[key] = value

        model.load_state_dict(new_state_dict, strict=False)
        model.to(device)
        model.eval()
        return model

    @staticmethod
    def _build_neighbor_mask(changed_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        neighbor_mask = changed_mask.clone()
        neighbor_mask[:, 1:] |= changed_mask[:, :-1]
        neighbor_mask[:, :-1] |= changed_mask[:, 1:]
        return neighbor_mask & valid_mask

    def _make_dataloader(self, records: Sequence[Dict[str, Any]]) -> DataLoader:
        dataset = ScopeEvalDataset(records)
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_eval_batch,
            pin_memory=self.device.type == "cuda",
            persistent_workers=self.num_workers > 0,
        )

    def _forward_batch(
        self,
        input_ids: torch.Tensor,
        pinyin_ids: torch.Tensor,
        need_topk: bool,
    ) -> Dict[str, Optional[torch.Tensor]]:
        attention_mask = (input_ids != self.processor.pad_token_id).long()
        valid_mask = (
            (input_ids != self.processor.pad_token_id)
            & (input_ids != self.processor.cls_token_id)
            & (input_ids != self.processor.sep_token_id)
        )

        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                pinyin_ids=pinyin_ids,
                attention_mask=attention_mask,
            ).logits

        pred_ids = torch.argmax(logits, dim=-1)
        pred_ids = torch.where(valid_mask, pred_ids, input_ids)

        result: Dict[str, Optional[torch.Tensor]] = {
            "pred_ids": pred_ids,
            "entropy_norm": None,
            "topk_ids": None,
            "topk_log_probs": None,
            "valid_mask": valid_mask,
        }
        if not need_topk:
            return result

        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        entropy = -(probs * log_probs).sum(dim=-1)
        entropy_norm = torch.clamp(entropy / self.log_vocab_size, min=0.0, max=1.0)
        topk = min(int(self.ugrc_base_config.top_k), int(log_probs.shape[-1]))
        topk_log_probs, topk_ids = torch.topk(log_probs, k=topk, dim=-1)
        result["entropy_norm"] = entropy_norm
        result["topk_ids"] = topk_ids
        result["topk_log_probs"] = topk_log_probs
        return result

    def _run_single_batch(
        self,
        batch: Dict[str, Any],
        need_ugrc_cache: bool,
    ) -> List[Dict[str, Any]]:
        input_ids = batch["input_ids"].to(self.device)
        pinyin_ids = batch["pinyin_ids"].to(self.device)

        first_pass = self._forward_batch(
            input_ids=input_ids,
            pinyin_ids=pinyin_ids,
            need_topk=need_ugrc_cache,
        )
        final_pred_ids = first_pass["pred_ids"].clone()
        final_entropy = first_pass["entropy_norm"].clone() if need_ugrc_cache else None
        final_topk_ids = first_pass["topk_ids"].clone() if need_ugrc_cache else None
        final_topk_log_probs = first_pass["topk_log_probs"].clone() if need_ugrc_cache else None

        if self.scope_refine_steps == 1:
            changed_mask = (first_pass["pred_ids"] != input_ids) & first_pass["valid_mask"]
            changed_any = torch.any(changed_mask, dim=1)
            if torch.any(changed_any):
                subset_indices = changed_any.nonzero(as_tuple=False).view(-1).tolist()
                refine_input_ids = first_pass["pred_ids"][changed_any].clone()
                refine_pinyin_ids = pinyin_ids[changed_any].clone()

                for local_index, sample_index in enumerate(subset_indices):
                    seq_length = int(batch["seq_lengths"][sample_index])
                    pred_token_ids = refine_input_ids[local_index, 1 : seq_length - 1].detach().cpu().tolist()
                    rebuilt_pinyin = self.processor.rebuild_pinyin_from_token_ids(
                        token_ids=pred_token_ids,
                        expected_length=seq_length,
                    )
                    if rebuilt_pinyin is None:
                        continue
                    refine_pinyin_ids[local_index, :seq_length, :] = torch.tensor(
                        rebuilt_pinyin,
                        dtype=torch.long,
                        device=self.device,
                    )

                second_pass = self._forward_batch(
                    input_ids=refine_input_ids,
                    pinyin_ids=refine_pinyin_ids,
                    need_topk=need_ugrc_cache,
                )
                allow_mask = self._build_neighbor_mask(
                    changed_mask=changed_mask,
                    valid_mask=first_pass["valid_mask"],
                )

                for local_index, sample_index in enumerate(subset_indices):
                    sample_allow = allow_mask[sample_index]
                    final_pred_ids[sample_index, sample_allow] = second_pass["pred_ids"][local_index, sample_allow]
                    if need_ugrc_cache:
                        final_entropy[sample_index, sample_allow] = second_pass["entropy_norm"][local_index, sample_allow]
                        final_topk_ids[sample_index, sample_allow] = second_pass["topk_ids"][local_index, sample_allow]
                        final_topk_log_probs[sample_index, sample_allow] = second_pass["topk_log_probs"][local_index, sample_allow]

        features: List[Dict[str, Any]] = []
        for sample_index, sample_id in enumerate(batch["ids"]):
            seq_length = int(batch["seq_lengths"][sample_index])
            tokens_size = list(batch["tokens_sizes"][sample_index])
            scope_pred_token_ids = final_pred_ids[sample_index, 1 : seq_length - 1].detach().cpu().tolist()
            scope_prediction = self.processor.convert_pred_ids_to_text(
                pred_ids=scope_pred_token_ids,
                token_sizes=tokens_size,
            )

            feature = {
                "id": str(sample_id),
                "src": str(batch["srcs"][sample_index]),
                "tgt": str(batch["tgts"][sample_index]),
                "tokens_size": tokens_size,
                "scope_pred_token_ids": [int(x) for x in scope_pred_token_ids],
                "scope_prediction": scope_prediction,
                "ugrc_prepared": None,
            }

            if need_ugrc_cache:
                baseline_units = self.processor.convert_ids_to_units(
                    token_ids=scope_pred_token_ids,
                    fallback_text=scope_prediction,
                )
                original_token_ids = input_ids[sample_index, 1 : seq_length - 1].detach().cpu().tolist()
                original_units = self.processor.convert_ids_to_units(
                    token_ids=original_token_ids,
                    fallback_text=batch["srcs"][sample_index],
                )
                feature["ugrc_prepared"] = self.intervention.prepare_on_topk(
                    sequence=baseline_units,
                    baseline_tokens=scope_pred_token_ids,
                    original_tokens=original_units,
                    entropy_norm_per_position=final_entropy[sample_index, 1 : seq_length - 1].detach().cpu().tolist(),
                    topk_token_ids_per_position=final_topk_ids[sample_index, 1 : seq_length - 1].detach().cpu().tolist(),
                    topk_log_probs_per_position=final_topk_log_probs[sample_index, 1 : seq_length - 1].detach().cpu().tolist(),
                )

            features.append(feature)

        return features

    def build_feature_cache(
        self,
        records_by_file: Dict[str, Sequence[Dict[str, Any]]],
        need_ugrc_cache: bool,
    ) -> Dict[str, List[Dict[str, Any]]]:
        feature_cache: Dict[str, List[Dict[str, Any]]] = {}
        for file_name, records in records_by_file.items():
            dataloader = self._make_dataloader(records=records)
            iterator = dataloader
            if not self.disable_progress:
                iterator = tqdm(dataloader, desc=f"推理 {file_name}", leave=False)

            file_features: List[Dict[str, Any]] = []
            for batch in iterator:
                file_features.extend(self._run_single_batch(batch=batch, need_ugrc_cache=need_ugrc_cache))
            feature_cache[file_name] = file_features
        return feature_cache

    def evaluate_from_feature_cache(
        self,
        feature_cache: Dict[str, Sequence[Dict[str, Any]]],
        decode_mode: str,
        ugrc_config: Optional[UGRCConfig] = None,
        acceptance_threshold: float = 0.0,
        return_predictions: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Dict[str, List[Dict[str, str]]]]]]:
        mode = str(decode_mode).strip().lower().replace("_", "-")
        mode_names: List[str] = []
        if mode in ("scope", "both"):
            mode_names.append("scope")
        if mode in ("scope-ugrc", "both"):
            mode_names.append("scope_ugrc")
        if not mode_names:
            raise ValueError("decode_mode 仅支持 scope / scope-ugrc / both")

        if "scope_ugrc" in mode_names and ugrc_config is None:
            raise ValueError("评估 scope_ugrc 时必须提供 ugrc_config")

        result: Dict[str, Any] = {}
        prediction_cache: Optional[Dict[str, Dict[str, List[Dict[str, str]]]]] = {name: {} for name in mode_names} if return_predictions else None

        overall_records: Dict[str, List[Dict[str, str]]] = {name: [] for name in mode_names}
        overall_predictions: Dict[str, List[str]] = {name: [] for name in mode_names}

        for mode_name in mode_names:
            result[mode_name] = {
                "per_file": {},
                "overall": {},
            }

        for file_name, features in feature_cache.items():
            records = [{"id": item["id"], "src": item["src"], "tgt": item["tgt"]} for item in features]
            scope_predictions = [str(item["scope_prediction"]) for item in features]

            if "scope" in mode_names:
                scope_metrics = evaluate_sentence_level(records=records, predictions=scope_predictions)
                result["scope"]["per_file"][file_name] = scope_metrics
                overall_records["scope"].extend(records)
                overall_predictions["scope"].extend(scope_predictions)
                if prediction_cache is not None:
                    prediction_cache["scope"][file_name] = [
                        {"id": item["id"], "prediction": pred}
                        for item, pred in zip(features, scope_predictions)
                    ]

            if "scope_ugrc" in mode_names:
                scope_ugrc_predictions: List[str] = []
                for item in features:
                    pred_token_ids = [int(x) for x in item["scope_pred_token_ids"]]
                    prepared = item.get("ugrc_prepared")
                    if prepared is not None and prepared.get("triggered", False):
                        scored = self.intervention.score_prepared(prepared_result=prepared, config=ugrc_config)
                        if scored.get("triggered", False):
                            row = scored["rescored_positions"][0]
                            best_candidate = row["scored_candidates"][0]
                            if (
                                float(best_candidate["total_score"]) > float(acceptance_threshold)
                                and int(best_candidate["token_id"]) != int(row["baseline_token_id"])
                            ):
                                pred_token_ids[int(row["position"])] = int(best_candidate["token_id"])

                    scope_ugrc_predictions.append(
                        self.processor.convert_pred_ids_to_text(
                            pred_ids=pred_token_ids,
                            token_sizes=item["tokens_size"],
                        )
                    )

                ugrc_metrics = evaluate_sentence_level(records=records, predictions=scope_ugrc_predictions)
                result["scope_ugrc"]["per_file"][file_name] = ugrc_metrics
                overall_records["scope_ugrc"].extend(records)
                overall_predictions["scope_ugrc"].extend(scope_ugrc_predictions)
                if prediction_cache is not None:
                    prediction_cache["scope_ugrc"][file_name] = [
                        {"id": item["id"], "prediction": pred}
                        for item, pred in zip(features, scope_ugrc_predictions)
                    ]

        for mode_name in mode_names:
            result[mode_name]["overall"] = evaluate_sentence_level(
                records=overall_records[mode_name],
                predictions=overall_predictions[mode_name],
            )

        if "scope" in result and "scope_ugrc" in result:
            result["delta"] = compute_metric_delta(
                base_metrics=result["scope"]["overall"],
                target_metrics=result["scope_ugrc"]["overall"],
            )
        else:
            result["delta"] = {}

        return result, prediction_cache
