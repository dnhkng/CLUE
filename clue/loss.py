import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


def uncertainty_loss(
    pred_embed: torch.Tensor,
    target_embed: torch.Tensor,
    log_var: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """
    Heteroscedastic Gaussian NLL loss for masked patch prediction.

    Args:
        pred_embed: [B, T, D] predicted embeddings
        target_embed: [B, T, D] target embeddings (will be detached)
        log_var: [B, T, 1] predicted log variance
        mask: [B, T] boolean mask (True = predict this patch)

    Returns:
        loss: scalar loss value
        metrics: dict with calibration info
    """
    target_embed = target_embed.detach()

    # Normalize embeddings (cosine similarity style)
    pred_norm = F.normalize(pred_embed, dim=-1)
    target_norm = F.normalize(target_embed, dim=-1)

    # Squared error per patch (sum over embedding dim)
    sq_error = ((pred_norm - target_norm) ** 2).sum(dim=-1)  # [B, T]

    # Heteroscedastic Gaussian NLL: 0.5 * (log_var + sq_error / exp(log_var))
    log_var_sq = log_var.squeeze(-1)  # [B, T]
    variance = torch.exp(log_var_sq)
    nll = 0.5 * (log_var_sq + sq_error / variance)

    # Apply mask - only compute loss on masked patches
    masked_nll = nll[mask]
    loss = masked_nll.mean()

    # Compute metrics for logging
    with torch.no_grad():
        masked_sq_error = sq_error[mask]
        masked_variance = variance[mask]

        metrics = {
            "loss": loss.item(),
            "mean_sq_error": masked_sq_error.mean().item(),
            "mean_variance": masked_variance.mean().item(),
            "mean_log_var": log_var_sq[mask].mean().item(),
            "std_log_var": log_var_sq[mask].std().item(),
            "calibration_ratio": (masked_sq_error.mean() / masked_variance.mean()).item(),
        }

    return loss, metrics


def compute_calibration_metrics(
    errors: torch.Tensor,
    predicted_vars: torch.Tensor,
    num_bins: int = 5,
) -> dict:
    """
    Compute detailed calibration metrics.

    Args:
        errors: [N] per-patch squared errors
        predicted_vars: [N] per-patch predicted variances

    Returns:
        dict with calibration metrics
    """
    errors = errors.detach().cpu()
    predicted_vars = predicted_vars.detach().cpu()

    # Overall calibration ratio
    calibration_ratio = (errors.mean() / predicted_vars.mean()).item()

    # Spearman correlation between error and predicted uncertainty
    try:
        corr, _ = spearmanr(errors.numpy(), predicted_vars.numpy())
    except Exception:
        corr = 0.0

    # Binned calibration
    sorted_indices = predicted_vars.argsort()
    bin_size = len(sorted_indices) // num_bins

    binned = []
    for i in range(num_bins):
        start = i * bin_size
        end = start + bin_size if i < num_bins - 1 else len(sorted_indices)
        idx = sorted_indices[start:end]

        bin_error = errors[idx].mean().item()
        bin_var = predicted_vars[idx].mean().item()
        binned.append({
            "bin": i,
            "mean_error": bin_error,
            "mean_var": bin_var,
            "ratio": bin_error / bin_var if bin_var > 0 else float("inf"),
        })

    return {
        "calibration_ratio": calibration_ratio,
        "spearman_correlation": corr if not (corr != corr) else 0.0,  # Handle NaN
        "binned_calibration": binned,
    }
