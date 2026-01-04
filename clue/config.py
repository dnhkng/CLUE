from dataclasses import dataclass


@dataclass
class CLUEConfig:
    """Configuration for CLUE model."""

    # Model architecture
    hidden_size: int = 384
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    intermediate_size: int = 1536
    image_size: int = 64
    patch_size: int = 8
    num_channels: int = 3

    # CLUE specific
    mask_ratio: float = 0.5

    # Regularization
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    drop_path_prob: float = 0.0

    # Other
    layer_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    rope_theta: float = 100.0
    qkv_bias: bool = True
    qk_norm: bool = True
    layerscale_value: float = 1e-5

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2
