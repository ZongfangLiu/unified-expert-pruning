import torch


class OnlineStatsTracker:
    """
    Numerically stable online mean tracker used for per-expert calibration scores.
    """

    def __init__(
        self,
        shape: tuple,
        count_shape: tuple | int = 1,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.count_shape = count_shape
        self.device = device
        self.dtype = dtype
        self.count = torch.zeros(
            count_shape, dtype=torch.long, device=self.device, requires_grad=False
        )
        self.mean = torch.zeros(
            shape, dtype=dtype, device=self.device, requires_grad=False
        )
        self.mean_compensation = torch.zeros(
            shape, dtype=dtype, device=self.device, requires_grad=False
        )

    def update(self, new_mean: torch.Tensor, new_count: int | torch.Tensor):
        new_mean = new_mean.to(self.device, dtype=self.dtype)
        new_count = torch.as_tensor(
            new_count, dtype=torch.long, device=self.device
        ).clamp_min(0)
        if new_count.shape != self.count.shape:
            new_count = new_count.expand_as(self.count)

        updated_count = self.count + new_count
        valid = updated_count > 0
        delta = new_mean - self.mean
        weight = torch.zeros_like(updated_count, dtype=self.dtype)
        weight[valid] = new_count[valid].to(self.dtype) / updated_count[valid].to(
            self.dtype
        )

        if weight.ndim < self.mean.ndim:
            weight = weight.reshape(*weight.shape, *([1] * (self.mean.ndim - weight.ndim)))
        y = delta * weight
        y = y - self.mean_compensation
        t = self.mean + y
        self.mean_compensation = (t - self.mean) - y
        self.mean = torch.where(valid, t, self.mean)
        self.count = updated_count
