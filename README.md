# GMNet: Multi-Sensor Fusion Graph Propagation for Depth Completion in Open-Pit Mining Scenes

GMNet combines sparse LiDAR measurements with RGB images to estimate depth between scan lines while preserving the edges of mine benches.

## Highlights

- Research highlight 1<br>
  GMNet selects neighbors in 3D to limit depth propagation across mine bench edges.

- Research highlight 2<br>
  Pixelwise confidence controls how image cues refine LiDAR depth estimates.

- Research highlight 3<br>
  The loss prioritizes sparsely sampled areas and penalizes surface normal errors.

- Research highlight 4<br>
  On AutoMine, GMNet reduces root mean square error by 25.4%–32.5% relative to BP-Net.

## Release status

Given the size of the PyTorch codebase, we are reviewing and releasing it module by module. The current release includes camera projection, back-projection, and depth evaluation utilities. The AutoMine results above refer to the full model described in the paper.

## Quick start

From the repository root, with Python 3.9 or newer:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The example and tests run on CPU with synthetic data.

```python
import numpy as np
import torch

from gmnet import Metrics, backproject, project_points

camera = np.array([[100., 0., 1.], [0., 100., 1.], [0., 0., 1.]])
points = np.array([[0., 0., 12.], [0., 0., 10.], [0.1, 0., 10.]])
depth = project_points(points, camera, np.eye(4), (3, 3))
reference = torch.from_numpy(depth)[None, None]
intrinsics = torch.tensor(camera, dtype=reference.dtype)[None]
xyz = backproject(reference, intrinsics)
print(xyz[0, 1, 2].tolist())

metrics = Metrics()
metrics.update(reference + 0.5, reference)
print(metrics.compute()["RMSE_m"])
```

The two center returns project to the same pixel, so the nearer depth (10 m) wins. The point one pixel to the right back-projects to approximately (0.1, 0, 10) m. The synthetic prediction has an RMSE of 0.5 m.

## Conventions

- `project_points(points, K, transform, shape)` accepts an array of LiDAR points with XYZ in the first three columns, a rectified 3 × 3 intrinsic matrix, a LiDAR-to-camera transform (3 × 4 or 4 × 4), and an image shape (height, width). It returns camera-axis depth in metres, with zero for missing pixels.
- `backproject(depth, K, stride=1)` maps depth tensors of shape (B, 1, H, W) to camera coordinates (B, H, W, 3). Supply full-resolution intrinsics (B, 3, 3) and the sampling stride. Zero-depth entries are not valid 3D observations.
- `Metrics.update(pred, gt)` pools errors over finite, positive reference pixels across calls, not over frame averages. Predictions are clamped to a minimum of 0.001 m. `compute()` reports RMSE, MAE, inverse-depth errors, mean absolute relative error, threshold accuracy at 1.25, and the valid pixel count. `compute(kitti=True)` switches distance units from metres to millimetres and inverse units from 1/m to 1/km.
