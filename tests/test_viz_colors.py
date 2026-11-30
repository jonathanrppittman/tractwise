import numpy as np

from tractwise.viz.colors import categorical_palette, directional_rgb


def test_directional_rgb_axis_aligned():
    lines = [
        np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float),  # L-R -> red
        np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]], float),  # S-I -> blue
    ]
    colors = directional_rgb(lines)
    assert colors.shape == (6, 3)
    np.testing.assert_allclose(colors[:3], [[1, 0, 0]] * 3)
    np.testing.assert_allclose(colors[3:], [[0, 0, 1]] * 3)


def test_directional_rgb_is_orientation_invariant():
    line = np.cumsum(np.random.default_rng(0).normal(size=(10, 3)), axis=0)
    np.testing.assert_allclose(
        directional_rgb([line]), directional_rgb([line[::-1]])[::-1], atol=1e-6
    )


def test_categorical_palette():
    pal = categorical_palette(12)
    assert pal.shape == (12, 3)
    assert pal.min() >= 0 and pal.max() <= 1
    assert len(np.unique(pal.round(3), axis=0)) == 12


def test_comet_intensity_peaks_at_head():
    from tractwise.viz.comet import comet_intensity

    arclen = np.linspace(0, 100, 101)[None]  # one 100 mm streamline, 1 mm spacing
    inten = comet_intensity(
        arclen,
        np.array([100.0]),
        t=1.0,
        phase=np.zeros(1),
        direction=np.ones(1),
        speed=40,
        tail=10,
        gap=50,
    )
    assert inten.argmax() == 40  # head at 40 mm after 1 s
    assert inten[0, 30] > inten[0, 20]  # tail fades behind the head
    assert inten[0, 50] < 1e-6  # only a short soft edge ahead of the head


def test_certainty_bounds():
    from tractwise.data.bundles import NUM_CLASSES
    from tractwise.viz.comet import certainty

    c = certainty(np.array([0.0, np.log(NUM_CLASSES)]))
    np.testing.assert_allclose(c, [1.0, 0.0])
