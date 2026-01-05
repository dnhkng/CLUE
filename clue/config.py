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

    # NEPA / Architecture features
    is_causal: bool = False
    add_pooling_layer: bool = True
    hidden_act: str = "gelu"
    qk_norm: bool = True
    qk_norm_affine: bool = False
    qk_norm_bias: bool = False
    use_gated_mlp: bool = False
    num_prompt_token: int = 0
    
    # Positional embeddings (RoPE)
    rope_theta: float = 100.0
    pos_embed_rescale: float = 2.0
    pos_embed_jitter: float = None
    pos_embed_shift: float = None

    # CLUE specific
    mask_ratio: float = 0.5

    # Regularization
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    drop_path_prob: float = 0.0

    # Other
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    qkv_bias: bool = True
    layerscale_value: float = 1e-5

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @classmethod
    def base(cls, **kwargs):
        """Returns the base NEPA-style configuration."""
        config = cls(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            patch_size=14,
            image_size=224,
            qk_norm_affine=False,
            **kwargs
        )
        return config

    @classmethod
    def large(cls, **kwargs):
        """Returns the large NEPA-style configuration."""
        config = cls(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            patch_size=14,
            image_size=224,
            qk_norm_affine=True,
            **kwargs
        )
        return config
