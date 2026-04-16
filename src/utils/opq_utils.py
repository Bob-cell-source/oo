from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    faiss = None


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings row-wise."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return x / norms


def check_divisible(input_dim: int, num_codebooks: int) -> int:
    """Validate PQ dimensionality and return sub-dimension."""
    if input_dim % num_codebooks != 0:
        raise ValueError(
            f"input_dim={input_dim} is not divisible by num_codebooks={num_codebooks}"
        )
    return input_dim // num_codebooks


def _fit_pca_rotation(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fallback orthogonal rotation when FAISS OPQ is unavailable."""
    x_t = torch.from_numpy(x.astype(np.float32))
    x_centered = x_t - x_t.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_centered, full_matrices=False)
    rotation = vh.transpose(0, 1).contiguous().cpu().numpy().astype(np.float32)
    x_rot = (x @ rotation).astype(np.float32)
    return x_rot, rotation


def _fit_faiss_opq(
    x: np.ndarray,
    num_codebooks: int,
    max_iter: int,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit an OPQ rotation with FAISS."""
    assert faiss is not None
    input_dim = x.shape[1]
    opq = faiss.OPQMatrix(input_dim, num_codebooks)
    opq.niter = max_iter
    opq.verbose = verbose
    opq.train(np.ascontiguousarray(x))
    rotated = opq.apply_py(np.ascontiguousarray(x)).astype(np.float32)
    rotation = faiss.vector_to_array(opq.A).reshape(input_dim, input_dim).astype(np.float32)
    return rotated, rotation, "faiss_opq"


def _torch_kmeans(
    x: torch.Tensor,
    num_clusters: int,
    max_iter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple CPU k-means used as a FAISS fallback."""
    num_points = x.shape[0]
    if num_points < num_clusters:
        raise ValueError(
            f"num_points={num_points} must be >= num_clusters={num_clusters}"
        )

    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)

    init_idx = torch.randperm(num_points, generator=generator, device=x.device)[:num_clusters]
    centroids = x[init_idx].clone()

    for _ in range(max_iter):
        distances = torch.cdist(x, centroids)
        assignments = distances.argmin(dim=1)

        new_centroids = centroids.clone()
        for cluster_id in range(num_clusters):
            mask = assignments == cluster_id
            if mask.any():
                new_centroids[cluster_id] = x[mask].mean(dim=0)
            else:
                rand_idx = torch.randint(
                    low=0,
                    high=num_points,
                    size=(1,),
                    generator=generator,
                    device=x.device,
                )
                new_centroids[cluster_id] = x[rand_idx[0]]

        if torch.allclose(new_centroids, centroids, atol=1e-4, rtol=0.0):
            centroids = new_centroids
            break
        centroids = new_centroids

    distances = torch.cdist(x, centroids)
    assignments = distances.argmin(dim=1)
    return assignments, centroids


def _fit_subspace_kmeans(
    x_sub: np.ndarray,
    codebook_size: int,
    max_iter: int,
    seed: int,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit one sub-codebook using FAISS if possible, else torch."""
    if faiss is not None:
        kmeans = faiss.Kmeans(
            d=x_sub.shape[1],
            k=codebook_size,
            niter=max_iter,
            verbose=verbose,
            seed=seed,
            gpu=False,
        )
        x_sub = np.ascontiguousarray(x_sub.astype(np.float32))
        kmeans.train(x_sub)
        _, indices = kmeans.index.search(x_sub, 1)
        centroids = kmeans.centroids.reshape(codebook_size, x_sub.shape[1]).astype(np.float32)
        return indices.reshape(-1).astype(np.int64), centroids, "faiss_kmeans"

    x_t = torch.from_numpy(x_sub.astype(np.float32))
    assignments, centroids = _torch_kmeans(
        x=x_t,
        num_clusters=codebook_size,
        max_iter=max_iter,
        seed=seed,
    )
    return (
        assignments.cpu().numpy().astype(np.int64),
        centroids.cpu().numpy().astype(np.float32),
        "torch_kmeans",
    )


def fit_opq_tokenizer(
    x: np.ndarray,
    num_codebooks: int,
    codebook_size: int,
    use_opq_rotation: bool = True,
    max_iter: int = 50,
    seed: int = 42,
    normalize_input: bool = True,
    verbose: bool = False,
    backend: str = "auto",
) -> Dict[str, Any]:
    """
    Fit an OPQ/PQ-style tokenizer and return assignments plus codebooks.

    Returns a state dict containing:
    - assignments: [N, M] local code ids with padding offset applied (1..K)
    - centroids: [M, K+1, sub_dim], row 0 reserved for padding
    - rotation: [D, D] orthogonal rotation or identity
    """
    x = np.asarray(x, dtype=np.float32)
    input_dim = x.shape[1]
    sub_dim = check_divisible(input_dim, num_codebooks)

    x_proc = normalize_embeddings(x) if normalize_input else x.copy()

    use_faiss = backend in ("auto", "faiss") and faiss is not None
    if backend == "faiss" and faiss is None:
        raise ImportError("backend='faiss' requested but faiss is not installed")

    if use_opq_rotation:
        if use_faiss:
            x_rot, rotation, rotation_method = _fit_faiss_opq(
                x=x_proc,
                num_codebooks=num_codebooks,
                max_iter=max_iter,
                verbose=verbose,
            )
        else:
            x_rot, rotation = _fit_pca_rotation(x_proc)
            rotation_method = "pca_rotation_fallback"
    else:
        x_rot = x_proc
        rotation = np.eye(input_dim, dtype=np.float32)
        rotation_method = "identity"

    assignments = np.zeros((x_rot.shape[0], num_codebooks), dtype=np.int64)
    centroids = np.zeros((num_codebooks, codebook_size + 1, sub_dim), dtype=np.float32)
    kmeans_backend = []

    for codebook_id in range(num_codebooks):
        start = codebook_id * sub_dim
        end = start + sub_dim
        x_sub = x_rot[:, start:end]

        if use_faiss:
            local_ids, local_centroids, backend_name = _fit_subspace_kmeans(
                x_sub=x_sub,
                codebook_size=codebook_size,
                max_iter=max_iter,
                seed=seed + codebook_id,
                verbose=verbose,
            )
        else:
            local_ids, local_centroids, backend_name = _fit_subspace_kmeans(
                x_sub=x_sub,
                codebook_size=codebook_size,
                max_iter=max_iter,
                seed=seed + codebook_id,
                verbose=False,
            )
        assignments[:, codebook_id] = local_ids + 1
        centroids[codebook_id, 1:] = local_centroids
        kmeans_backend.append(backend_name)

    return {
        "assignments": assignments,
        "centroids": centroids,
        "rotation": rotation.astype(np.float32),
        "sub_dim": sub_dim,
        "input_dim": input_dim,
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "normalize_input": normalize_input,
        "use_opq_rotation": use_opq_rotation,
        "backend": backend,
        "rotation_method": rotation_method,
        "kmeans_backend": kmeans_backend,
    }


def encode_with_tokenizer(x: np.ndarray, tokenizer_state: Dict[str, Any]) -> np.ndarray:
    """Encode embeddings into local code ids using a fitted tokenizer."""
    x = np.asarray(x, dtype=np.float32)
    if tokenizer_state.get("normalize_input", True):
        x = normalize_embeddings(x)

    rotation = np.asarray(tokenizer_state["rotation"], dtype=np.float32)
    x_rot = (x @ rotation).astype(np.float32)

    centroids = np.asarray(tokenizer_state["centroids"], dtype=np.float32)
    num_codebooks = int(tokenizer_state["num_codebooks"])
    sub_dim = int(tokenizer_state["sub_dim"])
    assignments = np.zeros((x.shape[0], num_codebooks), dtype=np.int64)

    for codebook_id in range(num_codebooks):
        start = codebook_id * sub_dim
        end = start + sub_dim
        x_sub = torch.from_numpy(x_rot[:, start:end])
        codebook = torch.from_numpy(centroids[codebook_id, 1:])
        distances = torch.cdist(x_sub, codebook)
        assignments[:, codebook_id] = distances.argmin(dim=1).cpu().numpy().astype(np.int64) + 1

    return assignments


def lookup_centroids(assignments: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Build item token tensor from local code ids and codebook centroids."""
    assignments = np.asarray(assignments, dtype=np.int64)
    centroids = np.asarray(centroids, dtype=np.float32)

    num_items, num_codebooks = assignments.shape
    sub_dim = centroids.shape[-1]
    tokens = np.zeros((num_items, num_codebooks, sub_dim), dtype=np.float32)

    for codebook_id in range(num_codebooks):
        tokens[:, codebook_id, :] = centroids[codebook_id, assignments[:, codebook_id], :]

    return tokens


def collect_code_usage_stats(assignments: np.ndarray, codebook_size: int) -> Dict[str, Any]:
    """Collect code usage statistics for diagnostics."""
    assignments = np.asarray(assignments, dtype=np.int64)
    if assignments.ndim != 2:
        raise ValueError("assignments must have shape [num_items, num_codebooks]")

    stats: Dict[str, Any] = {"per_codebook": []}
    usage_values = []
    entropy_values = []
    max_ratio_values = []

    for codebook_id in range(assignments.shape[1]):
        local_ids = assignments[:, codebook_id]
        valid_ids = local_ids[local_ids > 0] - 1
        counts = np.bincount(valid_ids, minlength=codebook_size)
        usage = float((counts > 0).sum() / codebook_size)

        total = counts.sum()
        if total == 0:
            entropy = 0.0
            max_ratio = 0.0
        else:
            probs = counts[counts > 0] / total
            entropy = float(-(probs * np.log2(probs + 1e-10)).sum())
            max_ratio = float(counts.max() / total)

        stats["per_codebook"].append(
            {
                "codebook_id": codebook_id,
                "usage": usage,
                "entropy": entropy,
                "max_ratio": max_ratio,
            }
        )
        usage_values.append(usage)
        entropy_values.append(entropy)
        max_ratio_values.append(max_ratio)

    stats["avg_usage"] = float(np.mean(usage_values))
    stats["avg_entropy"] = float(np.mean(entropy_values))
    stats["avg_max_ratio"] = float(np.mean(max_ratio_values))
    return stats
