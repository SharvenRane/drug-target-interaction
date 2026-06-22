import numpy as np
import pytest

from src.data import (
    make_drug_fingerprints,
    make_protein_descriptors,
    make_interaction_rule,
    interaction_score,
    make_dataset,
)


def test_fingerprints_are_binary_and_shaped():
    rng = np.random.default_rng(1)
    fp = make_drug_fingerprints(50, 32, density=0.25, rng=rng)
    assert fp.shape == (50, 32)
    assert set(np.unique(fp)).issubset({0.0, 1.0})
    # Density should be roughly honored.
    assert 0.1 < fp.mean() < 0.4


def test_fingerprint_density_validation():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        make_drug_fingerprints(10, 8, density=0.0, rng=rng)
    with pytest.raises(ValueError):
        make_drug_fingerprints(10, 8, density=1.0, rng=rng)


def test_descriptors_shaped():
    rng = np.random.default_rng(2)
    desc = make_protein_descriptors(40, 12, rng)
    assert desc.shape == (40, 12)


def test_interaction_score_in_unit_interval():
    rng = np.random.default_rng(3)
    rule = make_interaction_rule(16, 8, 4, rng)
    fp = make_drug_fingerprints(100, 16, 0.3, rng)
    desc = make_protein_descriptors(100, 8, rng)
    score = interaction_score(fp, desc, rule)
    assert score.shape == (100,)
    assert np.all(score > 0.0) and np.all(score < 1.0)


def test_rule_is_deterministic():
    d1 = make_dataset(n=200, seed=7)
    d2 = make_dataset(n=200, seed=7)
    assert np.array_equal(d1.fingerprints, d2.fingerprints)
    assert np.allclose(d1.affinity, d2.affinity)
    assert np.array_equal(d1.labels, d2.labels)


def test_labels_balanced_by_median_threshold():
    d = make_dataset(n=2000, seed=0)
    frac = d.labels.mean()
    # Median threshold gives a roughly balanced split.
    assert 0.4 < frac < 0.6


def test_shared_rule_across_splits():
    train = make_dataset(n=500, seed=0)
    test = make_dataset(n=500, seed=1, rule=train.rule)
    assert test.rule is train.rule
    # Same rule, different sampled pairs.
    assert not np.array_equal(train.fingerprints, test.fingerprints)
