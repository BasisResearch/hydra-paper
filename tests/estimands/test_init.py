from hydra.estimands import natural_indirect_effect, nie, pie, pure_indirect_effect


def test_nie_pie_are_aliases_for_the_full_names():
    assert nie is natural_indirect_effect
    assert pie is pure_indirect_effect
