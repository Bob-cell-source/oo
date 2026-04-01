"""
Vector Quantization SemanticID Module
Implements parallel multi-codebook VQ for learning semantic IDs from text embeddings
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, Tuple, Optional


class VectorQuantizer(nn.Module):
    """
    Single codebook vector quantizer with EMA updates
    """
    
    def __init__(
        self,
        codebook_size: int,
        code_dim: int,
        commitment_weight: float = 0.25,
        use_ema: bool = False,
        ema_decay: float = 0.99,
        assignment_temp: float = 0.2
    ):
        """
        Args:
            codebook_size: Number of codes in codebook (M)
            code_dim: Dimension of each code (d_code)
            commitment_weight: Weight for commitment loss
            use_ema: Whether to use EMA updates for codebook
            ema_decay: EMA decay rate
        """
        super().__init__()
        
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.commitment_weight = commitment_weight
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.assignment_temp = assignment_temp
        
        # Codebook embeddings
        self.codebook = nn.Embedding(codebook_size, code_dim)
        # Better initialization: ±1/sqrt(d_code) instead of ±1/M
        scale = 1.0 / math.sqrt(code_dim)
        nn.init.uniform_(self.codebook.weight, -scale, scale)
        
        if use_ema:
            self.register_buffer('ema_cluster_size', torch.zeros(codebook_size))
            self.register_buffer('ema_w', self.codebook.weight.data.clone())
        
        # For tracking dead codes
        self.register_buffer('code_usage', torch.zeros(codebook_size))
    
    def forward(
        self,
        z: torch.Tensor,
        return_loss: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Quantize input vectors using cosine similarity
        
        Args:
            z: Input vectors [batch_size, code_dim]
            return_loss: Whether to compute and return losses
        
        Returns:
            Dictionary with quantized vectors, indices, and losses
        """
        # Use cosine similarity instead of L2 distance
        # Normalize input and codebook
        z_norm = F.normalize(z, dim=-1)  # [B, D]
        codebook_norm = F.normalize(self.codebook.weight, dim=-1)  # [M, D]
        
        # Compute cosine similarity
        similarities = z_norm @ codebook_norm.t()  # [B, M]
        soft_assign = F.softmax(similarities / self.assignment_temp, dim=-1)
        
        # Get nearest code indices (max similarity)
        indices = similarities.argmax(dim=-1)  # [B]
        
        # Get quantized vectors (use normalized codebook)
        quantized = codebook_norm[indices]  # [B, D]
        
        result = {
            'quantized': quantized,
            'indices': indices
        }
        
        if return_loss:
            if self.use_ema and self.training:
                # EMA update
                with torch.no_grad():
                    encodings = F.one_hot(indices, self.codebook_size).float()
                    self.ema_cluster_size = (
                        self.ema_decay * self.ema_cluster_size +
                        (1 - self.ema_decay) * encodings.sum(0)
                    )
                    
                    dw = encodings.t() @ z
                    self.ema_w = (
                        self.ema_decay * self.ema_w +
                        (1 - self.ema_decay) * dw
                    )
                    
                    n = self.ema_cluster_size.sum()
                    cluster_size = (
                        (self.ema_cluster_size + 1e-5) /
                        (n + self.codebook_size * 1e-5) * n
                    )
                    self.codebook.weight.data = self.ema_w / cluster_size.unsqueeze(1)
                
                # Only commitment loss for EMA
                loss_vq = torch.tensor(0.0, device=z.device)
                loss_commit = F.mse_loss(z, quantized.detach())
            else:
                # Standard VQ loss
                loss_vq = F.mse_loss(quantized, z.detach())
                loss_commit = F.mse_loss(z, quantized.detach())
            
            result['loss_vq'] = loss_vq
            result['loss_commit'] = loss_commit * self.commitment_weight

            avg_probs = soft_assign.mean(dim=0)
            uniform = torch.full_like(avg_probs, 1.0 / self.codebook_size)
            loss_usage = F.kl_div(
                avg_probs.clamp_min(1e-8).log(),
                uniform,
                reduction='batchmean'
            )
            result['loss_usage'] = loss_usage
            
            # Straight-through estimator
            result['quantized'] = z + (quantized - z).detach()
            
            # Track code usage for dead code detection
            if self.training:
                with torch.no_grad():
                    self.code_usage.scatter_add_(0, indices, torch.ones_like(indices, dtype=torch.float))
        
        return result
    
    def reset_dead_codes(self, z_sample: torch.Tensor, threshold: int = 10):
        """
        Reset dead codes (codes with very low usage) to random samples
        
        Args:
            z_sample: Sample of input vectors [N, code_dim]
            threshold: Minimum usage count threshold
        """
        with torch.no_grad():
            dead_mask = self.code_usage < threshold
            n_dead = dead_mask.sum().item()
            
            if n_dead > 0:
                n_samples = min(len(z_sample), n_dead)
                dead_indices = dead_mask.nonzero(as_tuple=True)[0][:n_samples]

                # Reinitialize dead codes with diverse random directions instead of
                # only sampling from the current encoder outputs, which may already
                # be collapsed.
                random_codes = torch.randn(
                    n_samples,
                    self.code_dim,
                    device=self.codebook.weight.device,
                    dtype=self.codebook.weight.dtype
                )
                random_codes = F.normalize(random_codes, dim=-1)
                self.codebook.weight.data[dead_indices] = random_codes
                
                # Reset usage counter for these codes
                self.code_usage[dead_indices] = threshold
                
                return n_dead
            return 0
    
    def get_usage_stats(self):
        """Get codebook usage statistics"""
        with torch.no_grad():
            used_codes = (self.code_usage > 0).sum().item()
            return {
                'used_codes': used_codes,
                'total_codes': self.codebook_size,
                'usage_ratio': used_codes / self.codebook_size,
                'min_usage': self.code_usage.min().item(),
                'max_usage': self.code_usage.max().item(),
                'mean_usage': self.code_usage.mean().item()
            }
    
    def reset_usage_stats(self):
        """Reset usage statistics"""
        self.code_usage.zero_()


class MultiCodebookVQ(nn.Module):
    """
    Parallel multi-codebook vector quantization
    Maps text embeddings to F parallel semantic IDs
    """
    
    def __init__(
        self,
        text_dim: int,
        num_codebooks: int,
        codebook_size: int,
        code_dim: int,
        commitment_weight: float = 0.25,
        use_ema: bool = False,
        ema_decay: float = 0.99,
        recon_loss_type: str = "cosine_mse",
        usage_loss_weight: float = 0.1,
        assignment_temp: float = 0.2
    ):
        """
        Args:
            text_dim: Dimension of input text embeddings (d_e)
            num_codebooks: Number of parallel codebooks (F)
            codebook_size: Size of each codebook (M)
            code_dim: Dimension of each code (d_code)
            commitment_weight: Commitment loss weight
            use_ema: Whether to use EMA updates
        """
        super().__init__()
        
        self.text_dim = text_dim
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.recon_loss_type = recon_loss_type
        self.usage_loss_weight = usage_loss_weight
        
        # Encoder: stronger MLP with LayerNorm + GELU
        hidden_dim = (text_dim + num_codebooks * code_dim) // 2
        self.encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_codebooks * code_dim),
            nn.LayerNorm(num_codebooks * code_dim),
            nn.GELU(),
            nn.Linear(num_codebooks * code_dim, num_codebooks * code_dim)
        )
        
        # F parallel codebooks
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                codebook_size=codebook_size,
                code_dim=code_dim,
                commitment_weight=commitment_weight,
                use_ema=use_ema,
                ema_decay=ema_decay,
                assignment_temp=assignment_temp
            )
            for _ in range(num_codebooks)
        ])
        
        # Decoder: stronger MLP with LayerNorm + GELU
        self.decoder = nn.Sequential(
            nn.Linear(num_codebooks * code_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, text_dim)
        )
    
    def encode(self, text_emb: torch.Tensor) -> torch.Tensor:
        """
        Encode text embeddings to latent vectors
        
        Args:
            text_emb: [batch_size, text_dim]
        
        Returns:
            Latent vectors [batch_size, num_codebooks, code_dim]
        """
        # Normalize input text embeddings
        text_emb = F.normalize(text_emb, dim=-1)
        
        # [B, F * d_code]
        z = self.encoder(text_emb)
        # [B, F, d_code]
        z = z.view(-1, self.num_codebooks, self.code_dim)
        return z
    
    def quantize(
        self,
        z: torch.Tensor,
        return_loss: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Quantize latent vectors using parallel codebooks
        
        Args:
            z: Latent vectors [batch_size, num_codebooks, code_dim]
            return_loss: Whether to return losses
        
        Returns:
            Dictionary with semantic IDs, embeddings, and losses
        """
        batch_size = z.size(0)
        
        all_indices = []
        all_quantized = []
        total_vq_loss = 0.0
        total_commit_loss = 0.0
        total_usage_loss = 0.0
        
        for f in range(self.num_codebooks):
            z_f = z[:, f, :]  # [B, d_code]
            result_f = self.quantizers[f](z_f, return_loss=return_loss)
            
            all_indices.append(result_f['indices'])
            all_quantized.append(result_f['quantized'])
            
            if return_loss:
                total_vq_loss = total_vq_loss + result_f['loss_vq']
                total_commit_loss = total_commit_loss + result_f['loss_commit']
                total_usage_loss = total_usage_loss + result_f['loss_usage']
        
        # [B, F]
        semantic_ids = torch.stack(all_indices, dim=1)
        # [B, F, d_code]
        quantized = torch.stack(all_quantized, dim=1)
        # [B, F * d_code]
        semantic_emb = quantized.view(batch_size, -1)
        
        result = {
            'semantic_ids': semantic_ids,
            'semantic_emb': semantic_emb,
            'quantized': quantized
        }
        
        if return_loss:
            result['loss_vq'] = total_vq_loss / self.num_codebooks
            result['loss_commit'] = total_commit_loss / self.num_codebooks
            result['loss_usage'] = total_usage_loss / self.num_codebooks
        
        return result
    
    def decode(self, semantic_emb: torch.Tensor) -> torch.Tensor:
        """
        Decode semantic embedding to reconstructed text embedding
        
        Args:
            semantic_emb: [batch_size, F * d_code]
        
        Returns:
            Reconstructed embedding [batch_size, text_dim]
        """
        return self.decoder(semantic_emb)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        return_loss: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass: encode -> quantize -> decode
        
        Args:
            text_emb: Input text embeddings [batch_size, text_dim]
            return_loss: Whether to compute losses
        
        Returns:
            Dictionary with semantic IDs, embeddings, reconstruction, and losses
        """
        # Encode
        z = self.encode(text_emb)
        
        # Quantize
        quant_result = self.quantize(z, return_loss=return_loss)
        
        # Decode
        recon = self.decode(quant_result['semantic_emb'])
        
        result = {
            'semantic_ids': quant_result['semantic_ids'],
            'semantic_emb': quant_result['semantic_emb'],
            'quantized': quant_result['quantized'],  # Add this for compatibility
            'reconstruction': recon,
            'latent': z
        }
        
        if return_loss:
            target = F.normalize(text_emb, dim=-1)
            if self.recon_loss_type == "mse":
                loss_recon = F.mse_loss(recon, target)
            elif self.recon_loss_type == "cosine":
                recon_norm = F.normalize(recon, dim=-1)
                loss_recon = 1.0 - (recon_norm * target).sum(dim=-1).mean()
            else:
                recon_norm = F.normalize(recon, dim=-1)
                mse_loss = F.mse_loss(recon, target)
                cosine_loss = 1.0 - (recon_norm * target).sum(dim=-1).mean()
                loss_recon = 0.5 * (mse_loss + cosine_loss)
            
            result['loss_recon'] = loss_recon
            result['loss_vq'] = quant_result['loss_vq']
            result['loss_commit'] = quant_result['loss_commit']
            result['loss_usage'] = quant_result['loss_usage']
            result['loss_total'] = (
                loss_recon +
                quant_result['loss_vq'] +
                quant_result['loss_commit'] +
                self.usage_loss_weight * quant_result['loss_usage']
            )
        
        return result
    
    def get_semantic_ids(self, text_emb: torch.Tensor) -> torch.Tensor:
        """
        Get semantic IDs without computing losses
        
        Args:
            text_emb: [batch_size, text_dim]
        
        Returns:
            Semantic IDs [batch_size, num_codebooks]
        """
        with torch.no_grad():
            z = self.encode(text_emb)
            result = self.quantize(z, return_loss=False)
        return result['semantic_ids']
    
    def get_semantic_emb_from_ids(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        """
        Look up semantic embeddings from IDs
        
        Args:
            semantic_ids: [batch_size, num_codebooks] or [batch_size, seq_len, num_codebooks]
        
        Returns:
            Semantic embeddings
        """
        original_shape = semantic_ids.shape
        
        if len(original_shape) == 3:
            batch_size, seq_len, F = original_shape
            semantic_ids = semantic_ids.view(-1, F)
        else:
            batch_size = semantic_ids.size(0)
        
        # Look up embeddings from each codebook
        embs = []
        for f in range(self.num_codebooks):
            emb_f = self.quantizers[f].codebook(semantic_ids[:, f])
            embs.append(emb_f)
        
        # [B, F * d_code]
        semantic_emb = torch.cat(embs, dim=-1)
        
        if len(original_shape) == 3:
            semantic_emb = semantic_emb.view(batch_size, seq_len, -1)
        
        return semantic_emb


class VQSemanticID(nn.Module):
    """
    VQ SemanticID module wrapper with caching support
    """
    
    def __init__(
        self,
        text_dim: int,
        num_codebooks: int = 4,
        codebook_size: int = 64,
        code_dim: int = 16,
        commitment_weight: float = 0.25,
        use_ema: bool = True,  # Enable EMA by default for better stability
        ema_decay: float = 0.99,
        recon_loss_type: str = "cosine_mse",
        usage_loss_weight: float = 0.1,
        assignment_temp: float = 0.2
    ):
        super().__init__()
        
        self.vq = MultiCodebookVQ(
            text_dim=text_dim,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            code_dim=code_dim,
            commitment_weight=commitment_weight,
            use_ema=use_ema,
            ema_decay=ema_decay,
            recon_loss_type=recon_loss_type,
            usage_loss_weight=usage_loss_weight,
            assignment_temp=assignment_temp
        )
        
        self.num_codebooks = num_codebooks
        self.code_dim = code_dim
        self.semantic_dim = num_codebooks * code_dim
        
        # Aliases for compatibility with ParallelMultiCodebookVQ
        self.num_facets = num_codebooks
        self.input_dim = text_dim
        self.quantizers = self.vq.quantizers
        self.encoder = self.vq.encoder
        self.decoder = self.vq.decoder
    
    def forward(
        self,
        text_emb: torch.Tensor,
        return_loss: bool = True
    ) -> Dict[str, torch.Tensor]:
        return self.vq(text_emb, return_loss=return_loss)
    
    def get_semantic_ids(self, text_emb: torch.Tensor) -> torch.Tensor:
        return self.vq.get_semantic_ids(text_emb)
    
    def get_semantic_emb(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        return self.vq.get_semantic_emb_from_ids(semantic_ids)
    
    def reset_dead_codes(self, text_embeddings: np.ndarray, threshold: int = 10):
        """
        Reset dead codes across all codebooks
        
        Args:
            text_embeddings: Sample text embeddings [N, text_dim]
            threshold: Minimum usage threshold
        """
        total_reset = 0
        with torch.no_grad():
            # Get latent representations
            batch = torch.from_numpy(text_embeddings.astype(np.float32)).to(
                next(self.parameters()).device
            )
            z = self.vq.encode(batch)  # [N, F, d_code]
            
            # Reset dead codes for each quantizer
            for f in range(self.num_codebooks):
                z_f = z[:, f, :]  # [N, d_code]
                n_reset = self.vq.quantizers[f].reset_dead_codes(z_f, threshold)
                total_reset += n_reset
        
        return total_reset
    
    def get_codebook_stats(self):
        """Get statistics for all codebooks"""
        stats = []
        for f in range(self.num_codebooks):
            stats.append(self.vq.quantizers[f].get_usage_stats())
        return stats
    
    def reset_usage_stats(self):
        """Reset usage statistics for all codebooks"""
        for f in range(self.num_codebooks):
            self.vq.quantizers[f].reset_usage_stats()
    
    @torch.no_grad()
    def encode_all_items(
        self,
        text_embeddings: np.ndarray,
        batch_size: int = 256,
        device: str = 'cuda'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode all items and return semantic IDs and embeddings
        
        Args:
            text_embeddings: [num_items, text_dim]
            batch_size: Batch size for encoding
            device: Device to use
        
        Returns:
            Tuple of (semantic_ids, semantic_embs)
        """
        self.eval()
        num_items = len(text_embeddings)
        
        all_ids = []
        all_embs = []
        
        for i in range(0, num_items, batch_size):
            batch = torch.from_numpy(
                text_embeddings[i:i + batch_size].astype(np.float32)
            ).to(device)
            
            result = self.vq(batch, return_loss=False)
            
            all_ids.append(result['semantic_ids'].cpu().numpy())
            all_embs.append(result['semantic_emb'].cpu().numpy())
        
        semantic_ids = np.concatenate(all_ids, axis=0)
        semantic_embs = np.concatenate(all_embs, axis=0)
        
        return semantic_ids, semantic_embs
    
    def save_semantic_cache(
        self,
        text_embeddings: np.ndarray,
        ids_path: str,
        embs_path: str,
        batch_size: int = 256,
        device: str = 'cuda'
    ):
        """
        Encode all items and save to cache files
        
        Args:
            text_embeddings: [num_items, text_dim]
            ids_path: Path to save semantic IDs
            embs_path: Path to save semantic embeddings
            batch_size: Batch size
            device: Device
        """
        import os
        
        semantic_ids, semantic_embs = self.encode_all_items(
            text_embeddings, batch_size, device
        )
        
        os.makedirs(os.path.dirname(ids_path), exist_ok=True)
        np.save(ids_path, semantic_ids)
        np.save(embs_path, semantic_embs)
        
        print(f"Saved semantic IDs to {ids_path}")
        print(f"Saved semantic embeddings to {embs_path}")


# Compatibility alias for train_vq.py
class ParallelMultiCodebookVQ(VQSemanticID):
    """
    Compatibility wrapper to replace old ParallelMultiCodebookVQ
    Maps old parameter names to new implementation
    """
    
    def __init__(
        self,
        input_dim: int,
        num_facets: int = 8,
        codebook_size: int = 256,
        code_dim: int = 64,
        encoder_hidden: list = None,
        decoder_hidden: list = None,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
        ema_decay: float = 0.99,
        dropout: float = 0.1,
        usage_loss_weight: float = 0.1,
        assignment_temp: float = 0.2
    ):
        # Map old parameter names to new
        super().__init__(
            text_dim=input_dim,
            num_codebooks=num_facets,
            codebook_size=codebook_size,
            code_dim=code_dim,
            commitment_weight=commitment_weight,
            use_ema=use_ema,
            ema_decay=ema_decay,
            usage_loss_weight=usage_loss_weight,
            assignment_temp=assignment_temp
        )
        
        # Store for compatibility
        self.codebook_size = codebook_size
    
    def forward(self, x: torch.Tensor):
        """
        Compatibility forward pass matching old interface
        
        Args:
            x: [batch, input_dim] item embeddings
        
        Returns:
            x_recon: [batch, input_dim]
            quantized: [batch, F, d]
            code_indices: [batch, F]
            losses: dict
        """
        result = self.vq(x, return_loss=True)
        
        # Map to old output format
        x_recon = result['reconstruction']
        quantized = result['quantized']
        code_indices = result['semantic_ids']
        
        losses = {
            'recon_loss': result['loss_recon'],
            'vq_loss': result['loss_vq'],
            'commitment_loss': result['loss_commit'],
            'usage_loss': result['loss_usage'],
            'total_loss': result['loss_total']
        }
        
        return x_recon, quantized, code_indices, losses
    
    def get_item_tokens(self, x: torch.Tensor):
        """Compatibility method for getting item tokens"""
        with torch.no_grad():
            result = self.vq(x, return_loss=False)
            return result['quantized'], result['semantic_ids']
    
    def lookup_tokens(self, indices: torch.Tensor):
        """Compatibility method for looking up tokens from indices"""
        return self.get_semantic_emb(indices).view(
            indices.size(0), self.num_facets, self.code_dim
        )
    
    def get_codebook_usage_stats(self, indices: torch.Tensor):
        """
        Compatibility method for codebook usage statistics
        
        Args:
            indices: [num_items, F]
        
        Returns:
            dict with stats
        """
        stats = {'per_facet_stats': []}
        
        for f in range(self.num_facets):
            codes = indices[:, f].cpu().numpy()
            counts = np.bincount(codes, minlength=self.codebook_size)
            
            usage_rate = np.sum(counts > 0) / self.codebook_size
            probs = counts / (counts.sum() + 1e-10)
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log2(probs + 1e-10))
            max_ratio = counts.max() / (counts.sum() + 1e-10)
            
            stats['per_facet_stats'].append({
                f'facet_{f}_usage': usage_rate,
                f'facet_{f}_entropy': entropy,
                f'facet_{f}_max_ratio': max_ratio,
                'usage': usage_rate,
                'entropy': entropy,
                'max_ratio': max_ratio
            })
        
        # Overall stats
        stats['avg_usage'] = np.mean([s['usage'] for s in stats['per_facet_stats']])
        stats['avg_entropy'] = np.mean([s['entropy'] for s in stats['per_facet_stats']])
        stats['avg_max_ratio'] = np.mean([s['max_ratio'] for s in stats['per_facet_stats']])
        
        return stats
