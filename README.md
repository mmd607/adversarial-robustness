<p align="center"><img src="docs/banner.svg" width="100%" alt="Adversarial robustness"></p>

# Adversarial robustness: attacks, certificates, and the exact truth between them

[![tests](https://github.com/mmd607/adversarial-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/adversarial-robustness/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[What is implemented](#what-is-implemented) · [Results](#results-docsresultsjson) · [Honest caveats](#honest-caveats) · [Run it](#run-it)

Attacks, adversarial training, certified training and randomized smoothing from scratch in PyTorch.

An attack that fails proves nothing: a better one may succeed. A certificate that fails proves nothing either: a
tighter one may hold. So on small networks this project also computes the **exact** answer with integer programming,
and checks that every attack lands above it and every certificate below.

![benchmark](docs/benchmark.png)

## What is implemented

| module | contents |
|---|---|
| `attacks.py` | FGSM; PGD in L∞ and L2 with restarts; cross-entropy and margin losses, and their worst case |
| `verify.py` | interval bounds (IBP), CROWN linear relaxation, and **exact** verification as a mixed-integer programme |
| `train.py` | standard, FGSM, PGD, TRADES and certified (IBP) training |
| `smoothing.py` | randomized smoothing with Clopper–Pearson confidence bounds |
| `data.py` | synthetic 16×16 stroke digits, generated from a seed |

## Results (`docs/results.json`)

### (a, b) Five ways to train

CNN on 16×16 digits, L∞ attack of ε = 0.2 on pixels in [0, 1], 1,000 test images, mean of 3 seeds:

| training | clean | FGSM | strongest attack | **proven** robust | training time |
|---|---|---|---|---|---|
| standard | 100% | 12.7% | 0.1% | 0% | 9 s |
| FGSM | 100% | 98.1% | 50.9% | 0% | 13 s |
| PGD | 100% | 99.3% | 89.2% | 0% | 36 s |
| TRADES | 100% | 99.6% | **94.2%** | 0% | 44 s |
| certified (IBP) | 99.3% | 92.9% | 85.3% | **81.7%** | 31 s |

* **Best under attack is not best proven.** TRADES resists every attack here on 94% of images, yet neither
  certificate can prove a single one at this ε. At ε = 0.1 CROWN proves 54% of them.
* Certified training gives up 9 points under attack, and for 82% of images no attack of this size can ever work.
* Past the training ε it is also the most robust in practice: 56% at ε = 0.25, against 44% for TRADES.

### (c) Weak attacks flatter weak defences

A network trained on FGSM looks 98% robust when tested with FGSM. The strongest attack brings it down to 51%.

### (d) Where is the truth?

Three small networks (64-32-32-10), ε = 0.05, 100 images each, every one solved exactly:

| training | FGSM | PGD | **exact** | CROWN | IBP |
|---|---|---|---|---|---|
| standard | 26 | 19 | **18** | 5 | 0 |
| PGD | 91 | 88 | **87** | 55 | 0 |
| certified | 80 | 80 | **78** | 74 | 72 |

PGD overestimates by only 1–2 points. The certificates are the loose side, by up to 32 points for CROWN and 87 for
IBP, unless the network was trained to be easy to certify. The order IBP ≤ CROWN ≤ exact ≤ PGD held on all 300 images.

### (e) Fake robustness

Multiply an undefended network's outputs by 10. Its predictions do not change, but the cross-entropy gradient
underflows to zero on 98% of images. PGD then reports **97% robust accuracy instead of 16%**. The margin loss, which
ignores scale, still finds the truth. A defence that has only met one loss function has not been tested.

### (f) Randomized smoothing

Guarantees in L2, holding for each image with 99.9% confidence (300 images, 10,000 noise samples each):

| noise σ | accuracy | certified at radius 0.5 | certified at radius 1.0 |
|---|---|---|---|
| 0.25 | 100% | **99.3%** | 0% |
| 0.5 | 99.7% | 95.0% | **37.0%** |
| 1.0 | 80.3% | 32.0% | 4.0% |
| undefended network, under attack | 100% | 74.3% | 12.7% |

The cliff at 0.80 for σ = 0.25 comes from the sample count: with 10,000 draws no larger radius can be certified.

## Honest caveats

* The data are easy synthetic digits. The orderings are the point; the percentages will not transfer to natural images.
* "Strongest attack" is PGD with two losses, 50 steps and restarts: an upper bound on robustness, not AutoAttack.
* "0% proven" means these certificates fail, not that the network is unsafe. (d) shows how large that gap can be.
* Exact verification took about 1 s per image on networks this small. It is exponential in the worst case.
* FGSM training here is merely weak from the start. The sudden "catastrophic overfitting" reported elsewhere
  did not appear.
* CROWN here takes the better of its own bound and IBP's. For the certified network it added nothing over IBP.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                      # 10 tests, ~20 s on CPU
python -m robustlab benchmark                  # ~20 min with a GPU
python -m robustlab benchmark --quick          # smoke test
python -m robustlab benchmark --only exact     # one stage
```

```python
import torch
from robustlab import attacks, verify
from robustlab.data import make
from robustlab.models import cnn, dense
from robustlab.train import fit

X, Y = make(5000, seed=0)
x, y = make(100, seed=1)
torch.manual_seed(0)
net = cnn()
fit("PGD", net, X, Y, eps=0.1, steps=200)
print("under attack:", attacks.strongest(net, x, y, 0.1).float().mean().item())
print("proven:      ", (verify.crown(dense(net, (1, 16, 16)), x, y, 0.1) > 0).float().mean().item())
```

The tests check:
* attacks stay inside their ball, and PGD is optimal on a linear model, where the answer is known;
* bounds are correctly ordered, and the exact verifier equals brute force in two dimensions;
* training-time IBP equals the verifier's IBP;
* the smoothing radius of a linear classifier, and coverage of the confidence bound.

## References

* I. Goodfellow et al. (2015), *Explaining and harnessing adversarial examples*.
* A. Madry et al. (2018), *Towards deep learning models resistant to adversarial attacks*.
* H. Zhang et al. (2019), *Theoretically principled trade-off between robustness and accuracy* (TRADES).
* H. Zhang et al. (2018), *Efficient neural network robustness certification* (CROWN).
* S. Gowal et al. (2018), *On the effectiveness of interval bound propagation*.
* V. Tjeng et al. (2019), *Evaluating robustness of neural networks with mixed integer programming*.
* J. Cohen et al. (2019), *Certified adversarial robustness via randomized smoothing*.
* A. Athalye et al. (2018), *Obfuscated gradients give a false sense of security*.

MIT license.
