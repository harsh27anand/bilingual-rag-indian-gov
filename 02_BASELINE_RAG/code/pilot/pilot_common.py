"""Shared helpers for the pilot pipeline (extract -> chunk -> embed -> retrieve)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import yaml

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = THIS_DIR.parent.parent / "config" / "pilot_config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load pilot_config.yaml and resolve every path in it against project_root."""
    config_path = config_path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Pilot config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    project_root = (config_path.parent / config["project_root"]).resolve()
    if not project_root.exists():
        raise FileNotFoundError(
            f"project_root in config does not exist: {project_root}"
        )
    config["_project_root"] = project_root
    config["_config_path"] = config_path
    return config


def resolve(config: dict[str, Any], relative_path: str) -> Path:
    """Resolve a config-relative path string against project_root."""
    return config["_project_root"] / relative_path


def get_model_config(config: dict[str, Any], model_key: str) -> dict[str, Any]:
    models = config["models"]
    if model_key not in models:
        raise KeyError(
            f"Unknown model key '{model_key}'. Known keys: {list(models.keys())}"
        )
    model_cfg = models[model_key]
    if model_cfg.get("hf_id") is None:
        status = model_cfg.get("status", "no hf_id configured")
        raise NotImplementedError(
            f"Model '{model_key}' is not implemented yet: {status}\n"
            f"Fill in its fields in {config['_config_path']} once the HF id is known."
        )
    return model_cfg


def implemented_model_keys(config: dict[str, Any]) -> list[str]:
    return [
        key for key, cfg in config["models"].items() if cfg.get("hf_id") is not None
    ]


def _coerce_torch_dtype(dtype) -> torch.dtype:
    """Convert a config torch_dtype (string like 'bfloat16', or a torch.dtype)"""
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return mapping[str(dtype).strip().lower()]
    except KeyError:
        raise ValueError(f"Unsupported torch_dtype in config: {dtype!r}")


def load_embedding_model(model_key: str, model_cfg: dict[str, Any]):
    """Load a SentenceTransformer for this model, strictly from local cache."""
    from sentence_transformers import SentenceTransformer

    model_kwargs = dict(model_cfg.get("model_kwargs", {}))
    if "torch_dtype" in model_kwargs:
        model_kwargs["torch_dtype"] = _coerce_torch_dtype(model_kwargs["torch_dtype"])
    st_kwargs = {"model_kwargs": model_kwargs} if model_kwargs else {}

    try:
        model = SentenceTransformer(
            model_cfg["hf_id"],
            device=model_cfg["device"],
            trust_remote_code=model_cfg.get("trust_remote_code", False),
            local_files_only=True,
            **st_kwargs,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load '{model_cfg['hf_id']}' for model_key='{model_key}' "
            f"from local cache (local_files_only=True). This pipeline never "
            f"downloads models — if this model isn't cached under HF_HOME yet, "
            f"download it manually first, then re-run.\nOriginal error: {exc}"
        ) from exc
    return model


def format_document_text(model_cfg: dict[str, Any], text: str) -> tuple[str, dict]:
    """Return (text_to_encode, encode_kwargs) for a DOCUMENT/passage, per the"""
    conv = model_cfg["document_convention"]
    if "prefix" in conv:
        return conv["prefix"] + text, {}
    if "encode_kwarg" in conv:
        return text, dict(conv["encode_kwarg"])
    raise ValueError(f"Unrecognised document_convention: {conv}")


def format_query_text(model_cfg: dict[str, Any], query: str) -> tuple[str, dict]:
    """Return (text_to_encode, encode_kwargs) for a QUERY, per the model's"""
    conv = model_cfg["query_convention"]
    if "prefix" in conv:
        return conv["prefix"] + query, {}
    if "encode_kwarg" in conv:
        return query, dict(conv["encode_kwarg"])
    if "instruct_template" in conv:
        formatted = conv["instruct_template"].format(
            task_description=conv["task_description"], query=query
        )
        return formatted, {}
    raise ValueError(f"Unrecognised query_convention: {conv}")


def vector_store_dir(config: dict[str, Any], model_key: str) -> Path:
    root = resolve(config, config["paths"]["vector_store_root"])
    return root / model_key / config["paths"]["vector_store_subdir"]


def pilot_chunks_path(config: dict[str, Any]) -> Path:
    return (
        resolve(config, config["paths"]["chunks_dir"])
        / config["paths"]["pilot_chunks_filename"]
    )


def load_pilot_chunks(config: dict[str, Any]) -> list[dict]:
    path = pilot_chunks_path(config)
    if not path.exists():
        raise FileNotFoundError(
            f"Pilot chunks file not found: {path}\n"
            f"Run chunk_pilot_corpus.py first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
