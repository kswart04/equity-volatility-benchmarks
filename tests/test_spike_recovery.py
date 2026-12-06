from benchmark.spike_recovery import phases


def test_recrossing_before_recovery_belongs_to_one_spike():
    assert list(phases([2, 5, 4, 5, 2, 3, 3, 3, 3, 3], 4, 2)) == [
        (0, "prior"), (1, "onset"), (4, "recovery"), (9, "five_days_later")
    ]


def test_partial_episodes_at_year_boundaries():
    assert list(phases([6, 2, 4, 5], 4, 2)) == [(2, "prior"), (3, "onset")]
