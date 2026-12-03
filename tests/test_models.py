import torch

from tractwise.data.bundles import NUM_CLASSES
from tractwise.models.pointnet import PointNetClassifier
from tractwise.train import augment, num_steps


def test_forward_shape():
    model = PointNetClassifier(NUM_CLASSES).eval()
    x = torch.randn(7, 32, 3) * 50
    assert model(x).shape == (7, NUM_CLASSES)


def test_flip_invariance():
    model = PointNetClassifier(NUM_CLASSES).eval()
    x = torch.cumsum(torch.randn(5, 32, 3), dim=1) * 5
    torch.testing.assert_close(model(x), model(x.flip(1)), atol=1e-5, rtol=1e-5)


def test_augment_preserves_shape_and_rough_length():
    gen = torch.Generator().manual_seed(0)
    aug = {"rotate_deg": 10.0, "scale": 0.0, "translate_mm": 5.0, "jitter_mm": 0.0}
    x = torch.cumsum(torch.randn(4, 32, 3), dim=1)
    y = augment(x, aug, gen)
    assert y.shape == x.shape
    seg = lambda p: (p[:, 1:] - p[:, :-1]).norm(dim=-1)  # noqa: E731
    # Rotation + translation are rigid: segment lengths are unchanged.
    torch.testing.assert_close(seg(x), seg(y), atol=1e-4, rtol=1e-4)


def test_num_steps_drops_trailing_batch_of_one():
    assert num_steps(2048, 1024) == 2
    assert num_steps(2049, 1024) == 2  # batch of 1 would crash BatchNorm
    assert num_steps(2050, 1024) == 3
