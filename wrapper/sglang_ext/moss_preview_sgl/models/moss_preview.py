"""MOSS-Transcribe-preview-2B for SGLang: Qwen3-Omni audio tower, gated-MLP adapter, Qwen3-1.7B."""

import logging
from array import array
from typing import Any, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeAudioEncoderConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from sglang.srt.utils import add_prefix

from moss_preview_sgl.common import attention_window_frames

logger = logging.getLogger(__name__)


class MossGatedMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, output_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MossForCausalLM(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        audio_config = config.audio_config
        if isinstance(audio_config, dict):
            audio_config = Qwen3OmniMoeAudioEncoderConfig(**audio_config)
        self.audio_tower = Qwen3OmniMoeAudioEncoder(audio_config)
        self.audio_adapter = MossGatedMLP(
            audio_config.output_dim, config.adapter_hidden_size, config.hidden_size
        )
        self.language_model = Qwen3ForCausalLM(
            config, quant_config, prefix=add_prefix("language_model", prefix)
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_audio_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        device = next(self.audio_tower.parameters()).device
        dtype = self.audio_tower.conv2d1.weight.dtype
        feats = [item.feature.reshape(item.feature.shape[-2], item.feature.shape[-1]) for item in items]
        lens = torch.tensor([f.shape[-1] for f in feats], dtype=torch.long, device=device)
        mel = torch.cat(feats, dim=-1).to(device=device, dtype=dtype)
        self.audio_tower.n_window_infer = attention_window_frames(
            max(f.shape[-1] for f in feats), chunk_frames=self.audio_tower.n_window * 2
        )
        hidden = self.audio_tower(mel, feature_lens=lens).last_hidden_state
        return self.audio_adapter(hidden)

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    @property
    def lm_head(self):
        return self.language_model.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ) -> torch.Tensor:
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={Modality.AUDIO: self.get_audio_feature},
            positions=positions,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        llm_stacked = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        audio_stacked = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
        ]
        params = dict(self.named_parameters(remove_duplicate=False))
        loaded: set[str] = set()
        skipped: list[str] = []
        for name, weight in weights:
            if "rotary_emb" in name or name == "lm_head.weight":
                continue
            if name.startswith("model.audio_model."):
                name = "audio_tower." + name[len("model.audio_model."):]
                name = name.replace("out_proj", "proj")
                stacked = audio_stacked
            elif name.startswith("model.audio_adapter."):
                name = "audio_adapter." + name[len("model.audio_adapter."):]
                stacked = []
            elif name.startswith("model.language_model."):
                name = "language_model.model." + name[len("model.language_model."):]
                stacked = llm_stacked
            else:
                skipped.append(name)
                continue
            for param_name, weight_name, shard_id in stacked:
                if weight_name not in name:
                    continue
                target = name.replace(weight_name, param_name)
                if target not in params:
                    continue
                params[target].weight_loader(params[target], weight, shard_id)
                loaded.add(target)
                break
            else:
                if name not in params:
                    skipped.append(name)
                    continue
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        missing = [n for n in params if n not in loaded and n != "language_model.lm_head.weight"]
        if skipped or missing:
            raise RuntimeError(f"MOSS preview weights: skipped {skipped[:8]} missing {missing[:8]}")
        logger.info("MOSS preview: loaded %d parameters", len(loaded))


EntryClass = MossForCausalLM
