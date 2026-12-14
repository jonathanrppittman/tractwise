import numpy as np

from tractwise.data.other import peaks_to_pam, select_other
from tractwise.data.streamlines import mdf_min, resample


def test_resample_endpoints_and_spacing():
    line = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float)
    out = resample([line], 21)
    assert out.shape == (1, 21, 3)
    np.testing.assert_allclose(out[0, [0, -1]], line[[0, -1]], atol=1e-5)
    seg = np.linalg.norm(np.diff(out[0], axis=0), axis=1)
    np.testing.assert_allclose(seg, 1.0, atol=1e-4)


def test_mdf_is_flip_invariant_and_finds_nearest():
    a = np.cumsum(np.random.default_rng(0).normal(size=(3, 10, 3)), 1)
    b = np.concatenate([a[::-1, ::-1] + 0.1, a + 50])  # flipped near-copies first
    dist, idx = mdf_min(a, b, device="cpu")
    np.testing.assert_allclose(dist, 0.1 * np.sqrt(3), atol=1e-5)
    assert idx.tolist() == [2, 1, 0]


def test_peaks_to_pam_marks_empty_voxels():
    peaks = np.zeros((2, 2, 2, 15))
    peaks[0, 0, 0, :3] = [0, 0, 2.0]
    pam = peaks_to_pam(peaks)
    assert pam.peak_indices[0, 0, 0, 0] >= 0
    assert (pam.peak_indices[1, 1, 1] == -1).all()
    np.testing.assert_allclose(pam.peak_values[0, 0, 0, 0], 2.0)


def test_select_other_keeps_far_and_handles_no_bundles():
    near = np.array([[0, 0, 0], [20, 0, 0]], float)
    far = near + [0, 50, 0]
    bundles = {"AF_L": [near + [0, 1, 0]]}
    kept, dist = select_other([near, far], bundles, device="cpu")
    assert len(kept) == 1 and np.array_equal(kept[0], far)
    assert dist[0] > 8.0
    kept, dist = select_other([near, far], {}, device="cpu")
    assert len(kept) == 2 and np.isinf(dist).all()
