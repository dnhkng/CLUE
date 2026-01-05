import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .config import CLUEConfig
from .loss import uncertainty_loss, compute_calibration_metrics


def get_patch_coords(num_patches_h: int, num_patches_w: int, device: torch.device) -> torch.Tensor:
    """Get 2D patch center coordinates normalized to [-1, 1]."""
    coords_h = torch.arange(0.5, num_patches_h, device=device) / num_patches_h
    coords_w = torch.arange(0.5, num_patches_w, device=device) / num_patches_w
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
    coords = coords.flatten(0, 1)
    return 2.0 * coords - 1.0


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Apply rotary position embeddings to query and key, skipping CLS token."""
    q_cls, q_patches = q[:, :, :1], q[:, :, 1:]
    k_cls, k_patches = k[:, :, :1], k[:, :, 1:]

    q_patches = (q_patches * cos) + (rotate_half(q_patches) * sin)
    k_patches = (k_patches * cos) + (rotate_half(k_patches) * sin)

    return torch.cat([q_cls, q_patches], dim=2), torch.cat([k_cls, k_patches], dim=2)


class RoPE(nn.Module):
    """Rotary Position Embeddings for 2D patches."""

    def __init__(self, config: CLUEConfig):
        super().__init__()
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_patches_h = config.image_size // config.patch_size
        self.num_patches_w = config.image_size // config.patch_size
        self.pos_embed_rescale = config.pos_embed_rescale

        inv_freq = 1.0 / (config.rope_theta ** torch.arange(0, 1, 4 / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, device: torch.device, dtype: torch.dtype):
        coords = get_patch_coords(self.num_patches_h, self.num_patches_w, device)
        # Apply rescale to coordinates
        coords = coords * self.pos_embed_rescale
        
        angles = 2 * math.pi * coords[:, :, None] * self.inv_freq[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


class Attention(nn.Module):
    """Multi-head self-attention with RoPE and optional QK normalization."""

    def __init__(self, config: CLUEConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim ** -0.5
        self.is_causal = config.is_causal

        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.qkv_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

        if config.qk_norm:
            self.q_norm = nn.LayerNorm(
                self.head_dim, 
                eps=config.layer_norm_eps, 
                elementwise_affine=config.qk_norm_affine,
                bias=config.qk_norm_bias
            )
            self.k_norm = nn.LayerNorm(
                self.head_dim, 
                eps=config.layer_norm_eps, 
                elementwise_affine=config.qk_norm_affine,
                bias=config.qk_norm_bias
            )
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, output_attentions: bool = False):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rope(q, k, rope_cos, rope_sin)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if self.is_causal:
            mask = torch.full((T, T), float("-inf"), device=x.device).triu(1)
            attn = attn + mask

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, T, C)

        x = self.proj(x)
        
        if output_attentions:
            return x, attn
        return x


class MLP(nn.Module):
    """Feed-forward network, supports standard and gated (GLU) variants."""

    def __init__(self, config: CLUEConfig):
        super().__init__()
        self.use_gated_mlp = config.use_gated_mlp
        
        if config.hidden_act == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.ReLU() # Fallback

        if self.use_gated_mlp:
            self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size * 2)
        else:
            self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
            
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_gated_mlp:
            x = self.fc1(x)
            x, gate = x.chunk(2, dim=-1)
            return self.fc2(x * self.act(gate))
        else:
            return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm and LayerScale."""

    def __init__(self, config: CLUEConfig, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

        if config.layerscale_value > 0:
            self.ls1 = nn.Parameter(config.layerscale_value * torch.ones(config.hidden_size))
            self.ls2 = nn.Parameter(config.layerscale_value * torch.ones(config.hidden_size))
        else:
            self.ls1 = self.ls2 = None

        self.drop_path = drop_path

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, output_attentions: bool = False):
        if output_attentions:
            attn_out, attn_weights = self.attn(self.norm1(x), rope_cos, rope_sin, output_attentions=True)
        else:
            attn_out = self.attn(self.norm1(x), rope_cos, rope_sin)
            
        if self.ls1 is not None:
            attn_out = attn_out * self.ls1
        if self.drop_path > 0 and self.training:
            attn_out = self._drop_path(attn_out)
        x = x + attn_out

        mlp_out = self.mlp(self.norm2(x))
        if self.ls2 is not None:
            mlp_out = mlp_out * self.ls2
        if self.drop_path > 0 and self.training:
            mlp_out = self._drop_path(mlp_out)
        x = x + mlp_out

        if output_attentions:
            return x, attn_weights
        return x

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        keep_prob = 1 - self.drop_path
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep_prob, device=x.device, dtype=x.dtype))
        return x / keep_prob * mask


class CLUEModel(L.LightningModule):
    """CLUE: Calibrated Learned Uncertainty for Embeddings."""

    def __init__(
        self,
        config: CLUEConfig = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.05,
        warmup_epochs: int = 10,
        max_epochs: int = 100,
    ):
        super().__init__()
        self.save_hyperparameters()

        if config is None:
            config = CLUEConfig()
        self.config = config

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        # Special tokens
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        # Rotary position embeddings
        self.rope = RoPE(config)

        # Transformer blocks
        drop_path_rates = torch.linspace(0, config.drop_path_prob, config.num_hidden_layers).tolist()
        self.blocks = nn.ModuleList([
            TransformerBlock(config, drop_path=drop_path_rates[i])
            for i in range(config.num_hidden_layers)
        ])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # Uncertainty head
        self.embed_head = nn.Linear(config.hidden_size, config.hidden_size)
        self.log_var_head = nn.Linear(config.hidden_size, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.elementwise_affine:
                    nn.init.ones_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def create_random_mask(self, batch_size: int, num_patches: int) -> torch.Tensor:
        """Create random mask. True = masked (predict this patch)."""
        num_mask = int(num_patches * self.config.mask_ratio)
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=self.device)
        for i in range(batch_size):
            indices = torch.randperm(num_patches, device=self.device)[:num_mask]
            mask[i, indices] = True
        return mask

    def forward(self, pixel_values: torch.Tensor, mask: torch.Tensor = None, output_attentions: bool = False):
        B = pixel_values.shape[0]

        # Patch embedding
        x = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        num_patches = x.shape[1]

        # Store clean embeddings for target
        target_embed = x.clone()

        # Apply mask
        if mask is None:
            mask = self.create_random_mask(B, num_patches)

        mask_tokens = self.mask_token.expand(B, num_patches, -1)
        x = torch.where(mask.unsqueeze(-1), mask_tokens, x)

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        target_embed = torch.cat([cls_tokens.detach(), target_embed], dim=1)

        # RoPE
        rope_cos, rope_sin = self.rope(self.device, x.dtype)

        # Transformer
        attentions = []
        for block in self.blocks:
            if output_attentions:
                x, attn = block(x, rope_cos, rope_sin, output_attentions=True)
                attentions.append(attn)
            else:
                x = block(x, rope_cos, rope_sin)
        x = self.norm(x)

        # Predict embeddings and uncertainty
        pred_embed = self.embed_head(x)
        log_var = self.log_var_head(x)

        # Full mask including CLS
        full_mask = torch.cat([
            torch.zeros(B, 1, dtype=torch.bool, device=self.device),
            mask
        ], dim=1)

        output = {
            "pred_embed": pred_embed,
            "target_embed": target_embed,
            "log_var": log_var,
            "mask": full_mask,
        }
        
        if output_attentions:
            output["attentions"] = attentions
            
        return output

    def forward_for_analysis(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Forward pass without masking, returns uncertainty map for each patch."""
        B = pixel_values.shape[0]

        x = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        rope_cos, rope_sin = self.rope(self.device, x.dtype)

        for block in self.blocks:
            x = block(x, rope_cos, rope_sin)
        x = self.norm(x)

        log_var = self.log_var_head(x)
        # Return uncertainty for patches only (skip CLS)
        return log_var[:, 1:, 0]  # [B, num_patches]

    def training_step(self, batch, batch_idx):
        pixel_values = batch["pixel_values"]
        outputs = self(pixel_values)

        loss, metrics = uncertainty_loss(
            outputs["pred_embed"],
            outputs["target_embed"],
            outputs["log_var"],
            outputs["mask"],
        )

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/mse", metrics["mean_sq_error"])
        self.log("train/variance", metrics["mean_variance"])
        self.log("train/log_var_mean", metrics["mean_log_var"])
        self.log("train/log_var_std", metrics["std_log_var"])
        self.log("train/calibration_ratio", metrics["calibration_ratio"], prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        pixel_values = batch["pixel_values"]
        outputs = self(pixel_values)

        loss, metrics = uncertainty_loss(
            outputs["pred_embed"],
            outputs["target_embed"],
            outputs["log_var"],
            outputs["mask"],
        )

        mask = outputs["mask"]
        pred = F.normalize(outputs["pred_embed"], dim=-1)
        target = F.normalize(outputs["target_embed"].detach(), dim=-1)
        sq_error = ((pred - target) ** 2).sum(dim=-1)[mask]
        variance = torch.exp(outputs["log_var"].squeeze(-1))[mask]

        calib_metrics = compute_calibration_metrics(sq_error, variance)

        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/mse", metrics["mean_sq_error"], sync_dist=True)
        self.log("val/variance", metrics["mean_variance"], sync_dist=True)
        self.log("val/log_var_mean", metrics["mean_log_var"], sync_dist=True)
        self.log("val/log_var_std", metrics["std_log_var"], sync_dist=True)
        self.log("val/calibration_ratio", calib_metrics["calibration_ratio"], prog_bar=True, sync_dist=True)
        self.log("val/spearman_corr", calib_metrics["spearman_correlation"], sync_dist=True)

        return loss

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.999),
        )

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.hparams.warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_epochs - self.hparams.warmup_epochs,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.hparams.warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
