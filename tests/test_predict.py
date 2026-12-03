import json

import pytest

from tractwise.predict import check_members


def _state(seed=0, epochs=25, n_points=32):
    return {
        "config": {"seed": seed, "epochs": epochs, "cache": "data/cache"},
        "cache_config": {"n_points": n_points},
    }


def test_members_may_differ_only_in_seed(tmp_path):
    check_members([_state(seed=0), _state(seed=1)], tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        check_members([_state(seed=0), _state(seed=1, epochs=5)], tmp_path)


def test_members_must_match_cache_n_points(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"n_points": 32}))
    check_members([_state(), {"config": _state()["config"]}], tmp_path)  # old ckpt
    with pytest.raises(ValueError, match="16-point"):
        check_members([_state(n_points=16)], tmp_path)
