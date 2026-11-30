import numpy as np

from tractwise.metrics import (
    confusion_matrix,
    dice,
    expected_calibration_error,
    macro_f1,
    per_class_prf,
)


def test_confusion_and_prf():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    prf = per_class_prf(y_true, y_pred, 3)
    np.testing.assert_allclose(prf["precision"][:2], [0.5, 2 / 3])
    np.testing.assert_allclose(prf["recall"], [0.5, 1.0, 0.0])
    np.testing.assert_allclose(prf["f1"], [0.5, 0.8, 0.0])


def test_macro_f1_ignores_absent_classes():
    y = np.array([0, 1, 1])
    assert macro_f1(y, y, num_classes=5) == 1.0


def test_ece_perfectly_calibrated_is_zero():
    conf = np.array([1.0, 1.0, 0.5, 0.5])
    correct = np.array([1, 1, 1, 0])
    assert expected_calibration_error(conf, correct, n_bins=10) == 0.0


def test_dice():
    a = np.zeros((4, 4, 4), bool)
    b = np.zeros((4, 4, 4), bool)
    a[:2] = True
    b[1:3] = True
    assert dice(a, b) == 0.5
