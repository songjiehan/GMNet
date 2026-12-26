"""Depth metrics aggregated across valid pixels. Inputs are in metres."""

import math

import torch


class Metrics:
    def __init__(self):
        self.count = 0
        self.totals = torch.zeros(6, dtype=torch.float64)

    @torch.no_grad()
    def update(self, pred, gt):
        valid = torch.isfinite(gt) & (gt > 0)
        p, g = pred[valid].double().clamp_min(.001), gt[valid].double()
        if not torch.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        err = (p - g).abs()
        inv = (1/p - 1/g).abs()
        good = torch.maximum(p/g, g/p) < 1.25
        self.totals += torch.stack([err.square().sum(), err.sum(), inv.square().sum(),
                                    inv.sum(), (err/g).sum(), good.sum()]).cpu()
        self.count += g.numel()

    def compute(self, kitti=False):
        if not self.count:
            raise ValueError("No positive reference depths for evaluation")
        mse, mae, imse, imae, rel, delta = (self.totals / self.count).tolist()
        unit, inv, factor = ("mm", "1/km", 1000) if kitti else ("m", "1/m", 1)
        return {f"RMSE_{unit}": factor*math.sqrt(mse), f"MAE_{unit}": factor*mae,
                f"iRMSE_{inv}": factor*math.sqrt(imse), f"iMAE_{inv}": factor*imae,
                "Rel": rel, "delta1.25_pct": delta*100, "pixels": self.count}
