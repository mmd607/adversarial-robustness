import numpy as np
import torch
from scipy.stats import norm

from robustlab import attacks, smoothing, verify
from robustlab.data import make, shrink
from robustlab.models import cnn, dense, mlp
from robustlab.train import accuracy, fit, ibp_logits

torch.set_num_threads(2)


def small(seed=0, steps=250):
    torch.manual_seed(seed)
    x, y = make(3000, seed)
    net = mlp((64, 12, 12, 10))
    fit("standard", net, shrink(x), y, 0.0, steps=steps)
    return net, shrink(x), y


def test_data_is_valid_and_reproducible():
    x, y = make(200, 3)
    assert x.min() >= 0 and x.max() <= 1 and set(y.tolist()) == set(range(10))
    assert torch.equal(x, make(200, 3)[0]) and not torch.equal(x, make(200, 4)[0])


def test_dense_form_equals_network():
    torch.manual_seed(0)
    net = cnn(4)
    x = torch.rand(5, 1, 16, 16)
    z = x.flatten(1).double()
    L = dense(net, (1, 16, 16))
    for i, (W, b) in enumerate(L):
        z = (z.relu() if i else z) @ W.T + b
    assert torch.allclose(z.float(), net(x), atol=1e-4)


def test_attacks_stay_in_the_ball():
    net, x, y = small(steps=50)
    x, y = x[:50], y[:50]
    a = attacks.pgd(net, x, y, 0.1, 5)
    assert (a - x).abs().max() <= 0.1 + 1e-6 and a.min() >= 0 and a.max() <= 1
    b = attacks.pgd(net, x, y, 0.5, 5, norm="l2")
    assert (b - x).flatten(1).norm(dim=1).max() <= 0.5 + 1e-5


def test_pgd_is_optimal_for_a_linear_model():
    torch.manual_seed(1)
    net = mlp((64, 10))
    x, y = torch.rand(20, 1, 8, 8) * 0.4 + 0.3, torch.randint(0, 10, (20,))
    a = attacks.pgd(net, x, y, 0.05, 30, loss=attacks.margin, restarts=3)
    L = dense(net, (1, 8, 8))
    for f in (verify.ibp, verify.crown):                  # for one affine layer every certificate is exact
        assert torch.allclose(-f(L, x, y, 0.05), attacks.margin(net(a), y).double(), atol=2e-3)


def test_bounds_are_ordered_and_exact_matches_dense_sampling():
    net, x, y = small()
    L = dense(net, (1, 8, 8))
    ok = (net(x).argmax(1) == y).nonzero()[:6, 0]
    for i in ok:
        xi, yi = x[i:i + 1], y[i:i + 1]
        lo, mid = verify.ibp(L, xi, yi, 0.05).item(), verify.crown(L, xi, yi, 0.05).item()
        ex, solved, _ = verify.exact(L, xi, yi, 0.05)
        up = -attacks.margin(net(attacks.pgd(net, xi, yi, 0.05, 50, loss=attacks.margin, restarts=5)), yi).item()
        assert solved and lo <= mid + 1e-9 <= ex + 2e-6 and ex <= up + 1e-4
        assert up - ex < 0.5 * abs(ex) + 0.5


def test_exact_equals_brute_force_in_two_dimensions():
    torch.manual_seed(5)
    net = mlp((2, 6, 6, 3))
    L = dense(net, (2,))
    x, y = torch.tensor([[0.5, 0.5]]), torch.tensor([0])
    g = torch.linspace(0.3, 0.7, 401)
    P = torch.cartesian_prod(g, g)
    brute = -attacks.margin(net(P), torch.zeros(len(P), dtype=torch.long)).max().item()
    assert abs(verify.exact(L, x, y, 0.2)[0] - brute) < 2e-3


def test_training_ibp_equals_verifier_ibp():
    torch.manual_seed(0)
    net = cnn(4)
    x, y = make(6, 0)
    z = ibp_logits(net, x, y, 0.03)
    z = z.scatter(1, y[:, None], -float("inf")).max(1).values
    assert torch.allclose(-z.double(), verify.ibp(dense(net, (1, 16, 16)), x, y, 0.03), atol=1e-3)


def test_smoothing_radius_of_a_linear_classifier():
    """For a two-class linear f the smoothed classifier's true radius is the distance to the hyperplane."""
    torch.manual_seed(0)
    w = torch.randn(16)

    def f(x):
        s = x.flatten(1) @ w
        return torch.stack([s, -s], 1)

    x = 0.6 * w / w.norm()
    c, r = smoothing.certify(f, x, 0.5, n=20_000, k=2)
    assert c == 0 and 0.52 < r <= 0.6


def test_clopper_pearson_covers():
    rng = np.random.default_rng(0)
    k = rng.binomial(200, 0.8, 3000)
    cover = np.mean([smoothing.lower_bound(int(i), 200, 0.05) <= 0.8 for i in k])
    assert cover >= 0.94 and norm.ppf(0.5) == 0


def test_adversarial_training_helps():
    x, y = make(3000, 0)
    acc = {}
    for m in ("standard", "PGD"):
        torch.manual_seed(0)
        net = cnn(4)
        fit(m, net, x, y, 0.1, steps=250, batch=128, inner=3)
        t, u = make(300, 9)
        acc[m] = accuracy(net, attacks.pgd(net, t, u, 0.1, 10), u)
    assert acc["PGD"] > acc["standard"] + 0.15
