import numpy as np

from tractwise.baseline import COMMON, COMMON_OTHER, EXCLUDED, ti_to_common
from tractwise.data.bundles import BUNDLES, OTHER
from tractwise.evaluate import auroc, rejection_curve


def test_auroc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    score = rng.integers(0, 5, 200).astype(float)
    pos = rng.random(200) < 0.3
    s_pos, s_neg = score[pos][:, None], score[~pos][None, :]
    brute = ((s_pos > s_neg) + 0.5 * (s_pos == s_neg)).mean()
    np.testing.assert_allclose(auroc(score, pos), brute)


def test_rejection_curve_drops_most_uncertain_first():
    u = np.array([0.9, 0.1, 0.2, 0.8])
    correct = np.array([0, 1, 1, 0])
    curve = dict(rejection_curve(u, correct, fractions=[0.0, 0.5]))
    assert curve[0.0] == 0.5 and curve[0.5] == 1.0


def test_common_label_mapping():
    idx = {n: i for i, n in enumerate(BUNDLES)}
    labels = np.array([idx["CC_Fr_2"], idx["CC_Pa"], idx["FAT_L"], idx["PYT_R"], OTHER])
    gt = ti_to_common(labels, ground_truth=True)
    pred = ti_to_common(labels, ground_truth=False)
    assert gt[0] == gt[1] == COMMON.index("CCMid")
    assert gt[2] == EXCLUDED and pred[2] == COMMON_OTHER
    assert gt[3] == COMMON.index("CST_R")
    assert gt[4] == pred[4] == COMMON_OTHER


def test_voxel_uncertainty_counts_each_streamline_once_per_voxel():
    from tractwise.figures import voxel_uncertainty

    # Two streamlines along x through the same voxels, with values 0 and 1.
    line = np.stack([np.linspace(0, 4, 32), np.zeros(32), np.zeros(32)], 1)
    pts = np.stack([line, line])
    mean, count = voxel_uncertainty(pts, np.array([0.0, 1.0]), np.eye(4), (6, 2, 2))
    assert count[:5, 0, 0].tolist() == [2] * 5
    np.testing.assert_allclose(mean[:5, 0, 0], 0.5)
    assert np.isnan(mean[5, 0, 0])


def test_n_fiber_populations():
    from tractwise.figures import n_fiber_populations

    peaks = np.zeros((1, 1, 2, 15))
    peaks[0, 0, 0, :6] = [1, 0, 0, 0, 0.5, 0]  # crossing: 2 populations
    peaks[0, 0, 1, :6] = [1, 0, 0, 0, 0.1, 0]  # minor peak below threshold
    assert n_fiber_populations(peaks).ravel().tolist() == [2, 1]
