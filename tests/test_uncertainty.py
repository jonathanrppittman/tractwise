import numpy as np

from tractwise.uncertainty import ensemble_uncertainty


def test_agreeing_confident_members_have_low_uncertainty():
    p = np.tile([[0.98, 0.01, 0.01]], (5, 1, 1))  # 5 members, 1 streamline
    u = ensemble_uncertainty(p)
    assert u["pred"][0] == 0
    assert u["mutual_info"][0] < 1e-9
    assert u["disagreement"][0] == 0
    assert u["entropy"][0] < 0.15


def test_confident_but_disagreeing_members_have_high_mutual_info():
    eye = np.eye(3)
    p = np.stack([eye[0], eye[1], eye[2], eye[0], eye[1]])[:, None, :]
    u = ensemble_uncertainty(p * 0.97 + 0.01)
    assert u["mutual_info"][0] > 0.8  # epistemic: members disagree
    assert u["expected_entropy"][0] < 0.2  # each member is individually sure
    np.testing.assert_allclose(u["disagreement"][0], 3 / 5)


def test_mutual_info_is_entropy_minus_expected_entropy():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=(5, 100))
    u = ensemble_uncertainty(p)
    np.testing.assert_allclose(
        u["mutual_info"], u["entropy"] - u["expected_entropy"], atol=1e-12
    )
    assert (u["mutual_info"] >= 0).all()
