"""Depth projection and back-projection for rectified pinhole cameras."""

import numpy as np
import torch


def pixels(h, w, like):
    y, x = torch.meshgrid(torch.arange(h, device=like.device, dtype=like.dtype),
                          torch.arange(w, device=like.device, dtype=like.dtype), indexing="ij")
    return torch.stack((x, y), dim=-1)


def backproject(depth, K, stride=1):
    """B1HW -> BHW3. K refers to the full-resolution image before pooling."""
    h, w = depth.shape[-2:]
    uv = (pixels(h, w, depth) + .5) * stride - .5
    principal = K[:, None, None, :2, 2]
    focal = K.diagonal(dim1=-2, dim2=-1)[:, None, None, :2]
    rays = (uv - principal) / focal
    z = depth.permute(0, 2, 3, 1)
    return torch.cat((rays * z, z), -1)


def project_points(points, K, transform, shape):
    """Rectified LiDAR -> camera z-buffer in metres, zero for missing pixels."""
    h, w = shape
    cam = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    cam = cam[np.isfinite(cam).all(1) & (cam[:, 2] > 1e-5)]
    uvz = cam @ K.T
    x, y = np.rint(uvz[:, :2] / uvz[:, 2:3]).astype(np.int64).T
    keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    z = np.full((h, w), np.inf, np.float32)
    np.minimum.at(z, (y[keep], x[keep]), cam[keep, 2])
    z[~np.isfinite(z)] = 0
    return z
