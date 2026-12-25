import numpy as np
import torch


def get_class_weights(
    labels,
    num_classes: int,
    device: torch.device,
    method: str = "power",
    alpha: float = 0.5,
    beta: float = 0.999,
) -> torch.Tensor:
    labels_np = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_np, minlength=num_classes).astype(np.float64)

    # Tránh chia cho 0 nếu một lớp chưa xuất hiện
    counts = np.maximum(counts, 1.0)
    total = counts.sum()

    if method == "balanced":
        weights = total / (num_classes * counts)
    elif method == "power":
        weights = (total / counts) ** alpha
    elif method == "effective":
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"Unsupported method: {method}")

    # Chuẩn hóa để trung bình trọng số = 1.0 (giữ nguyên thang đo loss & learning rate)
    weights = weights * (num_classes / weights.sum())

    return torch.tensor(weights, dtype=torch.float32, device=device)