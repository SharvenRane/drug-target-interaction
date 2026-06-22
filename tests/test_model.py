import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data import make_dataset
from src.model import DTIModel, train_model


def _split(seed=0):
    train = make_dataset(n=3000, seed=seed)
    test = make_dataset(n=1500, seed=seed + 100, rule=train.rule)
    return train, test


def test_forward_shape():
    model = DTIModel(n_bits=32, n_desc=12)
    fp = torch.zeros(5, 32)
    desc = torch.zeros(5, 12)
    out = model(fp, desc)
    assert out.shape == (5,)


def test_training_reduces_loss():
    train, _ = _split()
    res = train_model(
        train.fingerprints, train.descriptors, train.labels,
        n_epochs=40, seed=0,
    )
    # Loss at the end should be clearly below loss at the start.
    assert res.losses[-1] < res.losses[0] * 0.8


def test_model_learns_rule_above_chance():
    train, test = _split()
    res = train_model(
        train.fingerprints, train.descriptors, train.labels,
        n_epochs=60, seed=0,
    )
    fp = torch.as_tensor(test.fingerprints, dtype=torch.float32)
    desc = torch.as_tensor(test.descriptors, dtype=torch.float32)
    proba = res.model.predict_proba(fp, desc).numpy()

    acc = ((proba >= 0.5).astype(int) == test.labels).mean()
    auc = roc_auc_score(test.labels, proba)
    # Well above the 0.5 chance level on held out data.
    assert acc > 0.7
    assert auc > 0.75


def test_predicted_affinity_correlates_with_ground_truth():
    train, test = _split(seed=3)
    res = train_model(
        train.fingerprints, train.descriptors, train.labels,
        n_epochs=60, seed=3,
    )
    fp = torch.as_tensor(test.fingerprints, dtype=torch.float32)
    desc = torch.as_tensor(test.descriptors, dtype=torch.float32)
    proba = res.model.predict_proba(fp, desc).numpy()

    rho, _ = spearmanr(proba, test.affinity)
    # Predicted binding probability tracks the continuous ground truth affinity.
    assert rho > 0.7


def test_predictions_are_probabilities():
    train, test = _split()
    res = train_model(
        train.fingerprints, train.descriptors, train.labels,
        n_epochs=20, seed=0,
    )
    fp = torch.as_tensor(test.fingerprints, dtype=torch.float32)
    desc = torch.as_tensor(test.descriptors, dtype=torch.float32)
    proba = res.model.predict_proba(fp, desc).numpy()
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
