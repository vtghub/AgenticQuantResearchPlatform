"""A hypothesis re-examined later is not a new multiple-testing trial."""

from __future__ import annotations

from aqp.backtest.trial_registry import TrialRegistry
from aqp.core.db import make_engine


def _reg(tmp_path) -> TrialRegistry:
    return TrialRegistry(make_engine(f"sqlite:///{tmp_path / 't.sqlite'}"))


def test_keyed_screen_counts_once(tmp_path) -> None:
    reg = _reg(tmp_path)
    first = reg.record_screen("fam", "mom", 0.4, 250, key="mom:abc")
    again = reg.record_screen("fam", "mom", 0.9, 300, key="mom:abc")  # re-screen, new window
    assert again == first
    assert reg.n_trials("fam") == 1
    assert reg.sharpes("fam", kind="screen") == [0.4]  # the first look is what counted


def test_different_hypotheses_and_families_are_separate_trials(tmp_path) -> None:
    reg = _reg(tmp_path)
    reg.record_screen("fam", "mom", 0.4, 250, key="mom:abc")
    reg.record_screen("fam", "mom", 0.4, 250, key="mom:def")  # same name, new expression
    reg.record_screen("fam", "rev", 0.1, 250, key="rev:abc")
    reg.record_screen("other", "mom", 0.4, 250, key="mom:abc")
    assert reg.n_trials("fam") == 3
    assert reg.n_trials("other") == 1


def test_unkeyed_screens_still_each_count(tmp_path) -> None:
    reg = _reg(tmp_path)
    reg.record_screen("fam", "x", 0.0, 10)
    reg.record_screen("fam", "x", 0.0, 10)
    assert reg.n_trials("fam") == 2


def test_keyed_look_does_not_double_count_a_legacy_look(tmp_path) -> None:
    reg = _reg(tmp_path)
    legacy = reg.record_screen("fam", "mom", 0.4, 250)  # recorded before keys existed
    assert reg.record_screen("fam", "mom", 0.4, 250, key="mom:abc") == legacy
    assert reg.n_trials("fam") == 1
    # and rows already double-counted by that gap are cleaned up
    reg.record_screen("fam", "rev", 0.1, 250)
    from sqlalchemy.orm import Session

    from aqp.backtest.trial_registry import BacktestTrial

    with Session(reg.engine) as s:
        s.add(BacktestTrial(id="dup", family="fam", strategy="rev", config_hash="screen:rev:x",
                            sharpe=0.1, n_obs=250, result_json={}))
        s.commit()
    assert reg.n_trials("fam") == 3
    assert reg.consolidate_screens("fam") == 1
    assert reg.n_trials("fam") == 2


def test_consolidate_removes_only_legacy_duplicates(tmp_path) -> None:
    reg = _reg(tmp_path)
    for _ in range(3):  # legacy behaviour: same factor re-recorded each cycle
        reg.record_screen("fam", "mom", 0.4, 250)
        reg.record_screen("fam", "rev", 0.1, 250)
    reg.record_screen("fam", "val", 0.2, 250, key="val:1")  # keyed rows are untouched
    assert reg.n_trials("fam") == 7
    assert reg.consolidate_screens("fam") == 4
    assert reg.n_trials("fam") == 3
    assert reg.consolidate_screens("fam") == 0
