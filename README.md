# drug-target-interaction

A compact, self contained example of predicting whether a drug binds a protein
target. A drug is represented by a binary fingerprint, the kind of bit vector you
get from a Morgan style substructure hash, and a protein is represented by a
real valued descriptor vector that stands in for physicochemical summaries of a
binding pocket. A small neural network reads both and predicts a binding
probability.

There is no rdkit and no torch geometric here. Everything runs on numpy and
plain torch so the project installs fast and the tests finish in a few seconds on
a CPU.

## The idea

Real drug target data is messy and hard to ship in a repo. Instead this project
generates synthetic data from a fixed, known interaction rule, so there is a
genuine signal for the model to recover and the tests can check that it did.

The ground truth affinity between a fingerprint and a descriptor combines three
effects:

1. A bilinear complementarity term. Each fingerprint bit prefers certain
   descriptor directions through a fixed coupling matrix, and the match between
   the pushed fingerprint and the descriptor raises affinity.
2. A pairwise term over fingerprint bits. A handful of specific substructure
   pairs, when both present, shift affinity up or down, which mimics cooperative
   or blocking effects between functional groups.
3. A small additive descriptor bias.

That continuous score is squashed through a logistic function into a binding
probability, and the binary interaction label is the probability thresholded at
its median so the two classes stay balanced. The rule is deterministic given a
seed, which lets a training split and a test split share exactly the same ground
truth while drawing different molecule and target samples.

## The model

`DTIModel` gives the drug fingerprint and the protein descriptor their own small
encoders, then fuses the two embeddings by concatenating them together with their
elementwise product. The elementwise product is what lets the network express
interactions between specific drug features and specific target features rather
than just adding the two sides. A small head turns the fused vector into a single
logit, and training minimizes binary cross entropy with Adam.

## Layout

```
src/data.py    synthetic fingerprints, descriptors, and the interaction rule
src/model.py   the DTIModel network and a train_model helper
tests/         pytest behavior checks
```

## Running it

Install the requirements and run the tests:

```
pip install -r requirements.txt
pytest tests/ -q
```

A quick programmatic run looks like this:

```python
import torch
from src.data import make_dataset
from src.model import train_model

train = make_dataset(n=3000, seed=0)
test = make_dataset(n=1500, seed=100, rule=train.rule)

res = train_model(train.fingerprints, train.descriptors, train.labels, n_epochs=60)

fp = torch.as_tensor(test.fingerprints, dtype=torch.float32)
desc = torch.as_tensor(test.descriptors, dtype=torch.float32)
proba = res.model.predict_proba(fp, desc).numpy()
```

## What the tests check

The tests are behavior checks rather than fixed numbers. They confirm that
fingerprints are binary and honor the requested density, that the ground truth
score stays inside the unit interval, and that the rule is reproducible across
calls. On the modeling side they confirm that training drives the loss down, that
held out accuracy and AUC sit well above chance, and that the predicted binding
probability correlates with the continuous ground truth affinity by Spearman rank
correlation. Because the data carries a real signal, a model that simply guessed
would fail these checks.
