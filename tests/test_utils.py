import unittest

import numpy as np
import torch

from gmnet import Metrics, backproject, project_points


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.array([[100., 0., 1.], [0., 100., 1.], [0., 0., 1.]])

    def test_projection_keeps_closest_visible_point(self):
        points = np.array([[0., 0., 15.], [0., 0., 10.], [0., 0., -1.], [1., 0., 1.]])
        result = project_points(points, self.camera, np.eye(4), (3, 3))
        self.assertEqual(result[1, 1], 10.)
        self.assertEqual(np.count_nonzero(result), 1)

    def test_round_trip_with_translation(self):
        transform = np.eye(4)
        transform[0, 3] = 0.1
        depth = project_points(np.array([[0., 0., 10.]]), self.camera, transform, (3, 3))
        points = backproject(torch.from_numpy(depth)[None, None], torch.tensor(self.camera).float()[None])
        torch.testing.assert_close(points[0, 1, 2], torch.tensor([0.1, 0., 10.]))

    def test_downsampled_pixel_center(self):
        camera = torch.tensor(self.camera).float()[None]
        points = backproject(torch.full((1, 1, 1, 1), 10.), camera, stride=2)
        torch.testing.assert_close(points[0, 0, 0], torch.tensor([-0.05, -0.05, 10.]))


class MetricTests(unittest.TestCase):
    def test_global_metrics_and_units(self):
        stats = Metrics()
        stats.update(torch.tensor([4., 9.]), torch.tensor([2., 0.]))
        stats.update(torch.tensor([2., 2., 2.]), torch.tensor([2., 2., 2.]))
        result = stats.compute()
        self.assertEqual(result["pixels"], 4)
        self.assertEqual(result["RMSE_m"], 1.)
        self.assertEqual(result["MAE_m"], 0.5)
        self.assertEqual(result["Rel"], 0.25)
        self.assertEqual(result["delta1.25_pct"], 75.)
        converted = stats.compute(kitti=True)
        self.assertEqual(converted["RMSE_mm"], 1000.)
        self.assertEqual(converted["iRMSE_1/km"], 125.)

    def test_empty_reference(self):
        stats = Metrics()
        stats.update(torch.ones(2), torch.tensor([0., float("nan")]))
        with self.assertRaises(ValueError):
            stats.compute()


if __name__ == "__main__":
    unittest.main()
