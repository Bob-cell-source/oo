"""
Offline OPQ/PQ tokenizer training for item semantic tokens.

This script keeps downstream artifacts compatible with the existing
recommendation pipeline by exporting:
- item_code_indices.pt
- item_tokens.pt
- codebook_centroids.pt
- tokenizer_meta.json
"""
import argparse
import json
import os
from typing import Any, Dict

import torch
import yaml

from .utils.opq_utils import (
    check_divisible,
    collect_code_usage_stats,
    fit_opq_tokenizer,
    lookup_centroids,
)
from .utils.seed import set_seed


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_tokenizer_config(config: dict) -> Dict[str, Any]:
    data_config = config.get("data", {})
    tokenizer_config = config.get("tokenizer")
    if tokenizer_config is not None:
        return tokenizer_config

    vq_config = config.get("vq", {})
    return {
        "type": "opq",
        "num_codebooks": vq_config.get("num_facets", 8),
        "codebook_size": vq_config.get("codebook_size", 256),
        "sub_dim": "auto",
        "normalize_input": True,
        "use_opq_rotation": True,
        "max_iter": vq_config.get("epochs", 50),
        "output_dir": vq_config.get(
            "checkpoint_dir",
            data_config.get("output_dir", "outputs/opq"),
        ),
    }


def load_item_embeddings(data_dir: str) -> torch.Tensor:
    item_emb_path = os.path.join(data_dir, "item_emb.pt")
    if not os.path.exists(item_emb_path):
        raise FileNotFoundError(f"item_emb.pt not found: {item_emb_path}")
    item_embeddings = torch.load(item_emb_path, weights_only=False)
    if item_embeddings.ndim != 2:
        raise ValueError(
            f"Expected item embeddings with shape [num_items+1, dim], got {tuple(item_embeddings.shape)}"
        )
    return item_embeddings


def validate_tokenizer_config(item_embeddings: torch.Tensor, tokenizer_config: Dict[str, Any]) -> Dict[str, Any]:
    input_dim = int(item_embeddings.shape[1])
    num_codebooks = int(tokenizer_config.get("num_codebooks", 8))
    sub_dim = check_divisible(input_dim, num_codebooks)

    configured_sub_dim = tokenizer_config.get("sub_dim", "auto")
    if configured_sub_dim not in ("auto", None):
        configured_sub_dim = int(configured_sub_dim)
        if configured_sub_dim != sub_dim:
            raise ValueError(
                f"Configured sub_dim={configured_sub_dim} does not match auto-derived sub_dim={sub_dim}"
            )

    validated = dict(tokenizer_config)
    validated["input_dim"] = input_dim
    validated["sub_dim"] = sub_dim
    validated["num_codebooks"] = num_codebooks
    validated["codebook_size"] = int(tokenizer_config.get("codebook_size", 256))
    validated["normalize_input"] = bool(tokenizer_config.get("normalize_input", True))
    validated["use_opq_rotation"] = bool(tokenizer_config.get("use_opq_rotation", True))
    validated["max_iter"] = int(tokenizer_config.get("max_iter", 50))
    validated["backend"] = str(tokenizer_config.get("backend", "auto")).lower()
    return validated


def build_output_tensors(
    item_embeddings: torch.Tensor,
    tokenizer_state: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    item_emb_np = item_embeddings[1:].cpu().numpy()
    assignments = tokenizer_state["assignments"]
    centroids = tokenizer_state["centroids"]
    tokens = lookup_centroids(assignments, centroids)

    num_items_plus_pad = item_embeddings.shape[0]
    num_codebooks = tokenizer_state["num_codebooks"]
    sub_dim = tokenizer_state["sub_dim"]

    padded_indices = torch.zeros((num_items_plus_pad, num_codebooks), dtype=torch.long)
    padded_indices[1:] = torch.from_numpy(assignments).long()

    padded_tokens = torch.zeros((num_items_plus_pad, num_codebooks, sub_dim), dtype=torch.float32)
    padded_tokens[1:] = torch.from_numpy(tokens).float()

    centroid_tensor = torch.from_numpy(centroids).float()
    return {
        "item_code_indices": padded_indices,
        "item_tokens": padded_tokens,
        "codebook_centroids": centroid_tensor,
    }


def build_tokenizer_meta(
    config: dict,
    tokenizer_config: Dict[str, Any],
    tokenizer_state: Dict[str, Any],
    usage_stats: Dict[str, Any],
    num_items: int,
    item_emb_path: str,
) -> Dict[str, Any]:
    return {
        "tokenizer_type": tokenizer_config.get("type", "opq"),
        "input_dim": tokenizer_config["input_dim"],
        "num_codebooks": tokenizer_config["num_codebooks"],
        "codebook_size": tokenizer_config["codebook_size"],
        "sub_dim": tokenizer_config["sub_dim"],
        "normalize_input": tokenizer_config["normalize_input"],
        "use_opq_rotation": tokenizer_config["use_opq_rotation"],
        "backend": tokenizer_config["backend"],
        "rotation_method": tokenizer_state["rotation_method"],
        "kmeans_backend": tokenizer_state["kmeans_backend"],
        "padding_idx": 0,
        "code_id_scheme": "local_with_padding_zero",
        "num_items": num_items,
        "seed": int(config.get("seed", 42)),
        "source_item_emb_path": item_emb_path,
        "usage_stats": usage_stats,
    }


def save_tokenizer_outputs(
    output_dir: str,
    tensors: Dict[str, torch.Tensor],
    tokenizer_state: Dict[str, Any],
    tokenizer_meta: Dict[str, Any],
):
    os.makedirs(output_dir, exist_ok=True)

    torch.save(tensors["item_code_indices"], os.path.join(output_dir, "item_code_indices.pt"))
    torch.save(tensors["item_tokens"], os.path.join(output_dir, "item_tokens.pt"))
    torch.save(tensors["codebook_centroids"], os.path.join(output_dir, "codebook_centroids.pt"))

    torch.save(
        {
            "rotation": torch.from_numpy(tokenizer_state["rotation"]).float(),
            "centroids": torch.from_numpy(tokenizer_state["centroids"]).float(),
            "num_codebooks": tokenizer_state["num_codebooks"],
            "codebook_size": tokenizer_state["codebook_size"],
            "sub_dim": tokenizer_state["sub_dim"],
            "input_dim": tokenizer_state["input_dim"],
            "normalize_input": tokenizer_state["normalize_input"],
            "use_opq_rotation": tokenizer_state["use_opq_rotation"],
            "backend": tokenizer_state["backend"],
            "rotation_method": tokenizer_state["rotation_method"],
            "kmeans_backend": tokenizer_state["kmeans_backend"],
        },
        os.path.join(output_dir, "tokenizer_state.pt"),
    )

    with open(os.path.join(output_dir, "tokenizer_meta.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer_meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train OPQ/PQ tokenizer")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_config = config.get("data", {})
    tokenizer_config = resolve_tokenizer_config(config)
    data_dir = data_config.get("processed_dir", "data/processed/beauty")
    output_dir = tokenizer_config.get("output_dir", "outputs/opq")

    item_emb_path = os.path.join(data_dir, "item_emb.pt")
    print(f"Loading item embeddings from {item_emb_path}")
    item_embeddings = load_item_embeddings(data_dir)
    tokenizer_config = validate_tokenizer_config(item_embeddings, tokenizer_config)

    num_items = int(item_embeddings.shape[0] - 1)
    print(f"Loaded {num_items} items with dimension {item_embeddings.shape[1]}")
    print(
        "Tokenizer config: "
        f"M={tokenizer_config['num_codebooks']}, "
        f"K={tokenizer_config['codebook_size']}, "
        f"sub_dim={tokenizer_config['sub_dim']}, "
        f"normalize={tokenizer_config['normalize_input']}, "
        f"use_opq={tokenizer_config['use_opq_rotation']}, "
        f"backend={tokenizer_config['backend']}"
    )

    tokenizer_state = fit_opq_tokenizer(
        x=item_embeddings[1:].cpu().numpy(),
        num_codebooks=tokenizer_config["num_codebooks"],
        codebook_size=tokenizer_config["codebook_size"],
        use_opq_rotation=tokenizer_config["use_opq_rotation"],
        max_iter=tokenizer_config["max_iter"],
        seed=seed,
        normalize_input=tokenizer_config["normalize_input"],
        verbose=True,
        backend=tokenizer_config["backend"],
    )
    usage_stats = collect_code_usage_stats(
        tokenizer_state["assignments"],
        tokenizer_config["codebook_size"],
    )
    tensors = build_output_tensors(item_embeddings, tokenizer_state)
    tokenizer_meta = build_tokenizer_meta(
        config=config,
        tokenizer_config=tokenizer_config,
        tokenizer_state=tokenizer_state,
        usage_stats=usage_stats,
        num_items=num_items,
        item_emb_path=item_emb_path,
    )
    save_tokenizer_outputs(output_dir, tensors, tokenizer_state, tokenizer_meta)

    print("Tokenizer training completed.")
    print(f"Outputs saved to {output_dir}")
    print(f"Average usage: {usage_stats['avg_usage']:.4f}")
    print(f"Average entropy: {usage_stats['avg_entropy']:.4f}")
    print(f"Average max ratio: {usage_stats['avg_max_ratio']:.4f}")


if __name__ == "__main__":
    main()
