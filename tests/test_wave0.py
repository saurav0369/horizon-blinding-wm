import io
import json
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import RidgeCV

from src.envs import distractor_cartpole as E
from src.eval import probes_and_lqr as P
from src.models import world_models as W
from src.seeding import seed_everything
from src.theory import linear_analysis as L
from src.train import TrainConfig, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_cloud_data as D
import run_cloud_gate as G
import visual_check as V

U, S = L.default_modes()


# ------------------------------------------------------------------- theory
def test_one_step_values_by_hand():
    # start variance 0.1225, noise 0.0064, obs noise 0.0004
    v = 0.1225 + 0.0004
    err = 1.25 ** 2 * (0.1225 * 0.0004 / v) + 0.0064 + 0.0004
    assert L.cost_lat(U, 1) == pytest.approx(err / v, rel=1e-12)
    assert L.gain_obs(U, 1) == pytest.approx(1.25 ** 2 * 0.1225 ** 2 / v, rel=1e-12)


@pytest.mark.parametrize("m", [U, S])
@pytest.mark.parametrize("H", [1, 5, 12])
def test_cost_formula_matches_independent_regression(m, H):
    o, a = L.closed_loop_maps(m.lam, m.b, 0.0, m.P, m.sig2, m.va or 1.0, m.so2, H)
    assert L.direct_multistep_nmse(o, a) == pytest.approx(L.cost_lat(m, H), rel=1e-9)


def test_crossovers_and_sign_reversal():
    assert L.first_crossover(lambda H: L.gain_obs(U, H), lambda H: L.gain_obs(S, H)) == 5
    assert L.first_crossover(lambda H: L.cost_lat(U, H), lambda H: L.cost_lat(S, H)) == 7
    stable = replace(U, lam=0.95)
    assert L.first_crossover(lambda H: L.cost_lat(stable, H), lambda H: L.cost_lat(S, H)) is None


def test_pooled_variance_removes_latent_crossover():
    assert L.first_crossover(lambda H: L.cost_lat_pooled(U, H), lambda H: L.cost_lat(S, H)) is None
    assert L.cost_lat_pooled(U, 300) == pytest.approx(L.pooled_cost_limit(U), rel=0.01)


def test_simulated_selection_with_and_without_excess_distractors():
    big = L.mc_mode_selection(U, S, 40, 25, 12, 20000, 0)
    assert big[0]["retained_u_latent"] > 0.9 and big[11]["retained_u_latent"] < 0.1
    assert big[0]["retained_u_obs"] < 0.1 and big[11]["retained_u_obs"] > 0.9
    small = L.mc_mode_selection(U, S, 15, 25, 12, 20000, 1)
    assert min(r["retained_u_latent"] for r in small) > 0.999
    noisy = L.mc_mode_selection(U, S, 15, 25, 12, 20000, 2, n_noise=25)
    assert noisy[11]["retained_u_latent"] < 0.1


def test_idm_weight_growth():
    lam = [L.lambda_idm_star(U, S, H) for H in (3, 30, 31)]
    assert lam[0] == 0 and lam[2] / lam[1] == pytest.approx(1.25 ** 2, rel=0.01)


def test_discount_ordering_and_its_limits():
    ok = lambda u, g: all(L.cost_lat(u, H, g) < L.cost_lat(S, H, g) for H in range(1, 21))
    assert ok(U, 0.55)
    assert not ok(U, 0.9)                          # gamma above lam_u^-2
    assert not ok(replace(U, P=0.0625), 0.55)      # gamma below lam_u^-2 is not enough


def test_exact_discount_threshold():
    g = L.discount_threshold(U, S)
    ok = lambda q: all(L.cost_lat(U, H, q) < L.cost_lat(S, H, q) for H in range(1, 401))
    assert 0.55 < g < 1.25 ** -2 and ok(g - 0.002) and not ok(g + 0.002)
    u, s = replace(U, so2=0.0), replace(S, so2=0.0)
    assert L.discount_threshold(u, s) == pytest.approx(L.discount_threshold_noiseless(u, s), abs=1e-9)


def test_whitening_scopes_in_the_unbounded_model():
    first = L.first_crossover
    assert first(lambda H: L.cost_lat_per_step(U, H), lambda H: L.cost_lat(S, H)) is None
    stationary = L.Mode.stationary(0.9, 1.0, 0.01)
    for H in (1, 6):
        assert L.cost_lat(stationary, H) == pytest.approx(L.cost_lat_per_step(stationary, H)) == \
            pytest.approx(L.cost_lat_pooled(stationary, H))


def test_bounded_buffer_crossover_depends_on_action_strength():
    run = lambda c: L.mc_bounded_buffer(replace(U, b=c), S, 12, 40000, 0)["rolled_out"]
    mid, full = run(0.2), run(1.0)
    assert all(v["crossover"] is not None and v["crossover"] > 1 for v in mid.values())
    assert all(v["crossover"] is None for v in full.values())


def test_feedback_shortcut_shrinks_the_learned_pole():
    rows = [L.theorem2_row(c, 1.25, 1.0, .01, .0025, .25, 12, .85, 1.0) for c in (.95, .7, .3, 0.)]
    poles = [r["pole_learned"] for r in rows]
    assert poles == sorted(poles, reverse=True) and poles[0] > 1 > poles[1]
    assert all(r["nmse_learned"] < r["nmse_faithful"] for r in rows)
    o, a = L.closed_loop_maps(1.25, 1.0, 0.0, .26, .01, .25, 1e-10, 12)
    assert L.best_rollout_pole(o, a)[0] == pytest.approx(1.25, abs=1e-3)


def test_encoder_decoupling_selects_the_unstable_mode():
    (full, _), (sg, pole) = L.encoder_descent(U, S, 12, [(False, 0.785), (True, 0.785)], steps=300)
    assert full < 0.05 and sg > 0.95 and pole == pytest.approx(1.25, abs=0.02)


# -------------------------------------------------------------- environment
def test_unstable_pole_matches_closed_form():
    w = np.sqrt(9.8 / (0.5 * (4 / 3 - 0.1 / 1.1)))
    for skip in (1, 5):
        assert E.true_unstable_pole(E.EnvConfig(frame_skip=skip)) == pytest.approx(np.exp(w * .02 * skip), rel=1e-5)


def test_passive_dynamics_conserve_energy_and_push_has_the_right_sign():
    cfg = E.EnvConfig()

    def energy(s):
        x, xd, th, thd = s.T
        m, l = E.M_POLE, E.HALF_LEN
        ke = .5 * (E.M_CART + m) * xd ** 2 + m * l * xd * thd * np.cos(th) + 2 / 3 * m * l ** 2 * thd ** 2
        return ke + m * E.G * l * np.cos(th)

    s = np.array([[0., .3, .2, .5], [0., -.5, -1., 1.]])
    e0 = energy(s)
    for _ in range(100):
        s = E.physics_step(s, np.zeros(2), cfg)
    assert np.allclose(energy(s), e0, rtol=1e-4)
    s = E.physics_step(np.zeros((1, 4)), np.ones(1), cfg)[0]
    assert s[1] > 0 and s[3] < 0          # cart pushed right, pole tips left


def test_rendered_pole_leans_towards_positive_theta():
    s = np.zeros((2, 4)); s[:, 2] = [0.4, -0.4]
    img = E.render(s, np.full((2, 3, 64, 64), 0.6, np.float32)).astype(float)
    red = np.clip(img[:, 0] - img[:, 1], 0, None)
    col = (red.sum(1) * np.arange(64)).sum(1) / red.sum((1, 2))
    assert col[0] > 36 and col[1] < 27


@pytest.mark.parametrize("lam_cl", [0.95, 0.70, 0.30, 0.0])
def test_controller_places_the_pole(lam_cl):
    cfg = E.EnvConfig()
    A, B = E.linearize(cfg)
    ev = np.linalg.eigvals(A + B @ E.controller_gain(cfg, lam_cl))
    assert np.abs(ev - lam_cl).min() < 1e-4 and np.abs(ev).max() < 1


@pytest.mark.parametrize("mode,M", [("none", 0), ("low", 4), ("high", 338)])
def test_renderer_shape_and_speed(mode, M):
    f = E.DistractorField(mode)
    assert f.dim == M
    rng = np.random.default_rng(0)
    s, z = rng.normal(size=(64, 4)) * .2, rng.normal(size=(64, M))
    img = E.render(s, f.render(z))
    assert img.shape == (64, 3, 64, 64) and img.dtype == np.uint8 and img.std() > 1
    best = min(_timed(lambda: E.render(s, f.render(z))) for _ in range(5)) / 64
    assert best < 3e-3, f"{best * 1e3:.2f} ms per frame"


def _timed(fn):
    t = time.perf_counter(); fn(); return time.perf_counter() - t


def test_high_mode_background_rank_exceeds_latent_width():
    f = E.DistractorField("high")
    x = f.render(np.random.default_rng(0).normal(size=(1200, f.dim))).reshape(1200, -1)
    ev = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    assert int((np.cumsum(ev) / ev.sum() < 0.95).sum()) + 1 >= 192


def test_dataset_is_bounded_deterministic_and_windows_stay_in_episode():
    cfg = E.EnvConfig(distractor_mode="low", process_noise=0.0)
    a, b = (E.collect(cfg, 1000, 3) for _ in range(2))
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("frames", "states", "actions", "latents"))
    assert len(a.states) == 1000
    assert np.abs(a.states[:, 2]).max() <= E.THETA_LIMIT and np.abs(a.states[:, 0]).max() <= E.X_LIMIT
    t = a.windows(4)
    assert (a.episode[t - 1] == a.episode[t + 4]).all()
    nxt = E.physics_step(a.states[t].astype(float), a.actions[t].astype(float), cfg)
    assert np.abs(nxt - a.states[t + 1]).max() < 1e-5      # states are stored as float32


def test_window_count_is_reached_and_npz_round_trip_is_exact(tmp_path):
    cfg = E.EnvConfig(distractor_mode="low")
    assert (cfg.frame_skip, cfg.process_noise, cfg.distractor_contrast) == (3, 0.10, 0.35)
    d = E.collect(cfg, seed=4, min_windows=700, window_horizon=8)
    t = d.windows(8)
    assert 700 <= len(t) < 760 and d.info["n_windows"]["8"] == len(t)
    # count again without windows(): each run of n rows holds n - 9 windows (one past frame, eight future)
    cuts = np.flatnonzero(np.diff(d.episode)) + 1
    lengths = np.diff(np.r_[0, cuts, len(d.episode)])
    assert len(t) == np.maximum(lengths - 9, 0).sum() and lengths.min() >= 10
    assert (d.episode[t - 1] == d.episode[t + 8]).all()
    d.save(tmp_path / "d.npz")
    r = E.Dataset.load(tmp_path / "d.npz")
    for k in ("frames", "states", "actions", "latents", "episode", "dones"):
        x, y = getattr(d, k), getattr(r, k)
        assert x.dtype == y.dtype and np.array_equal(x, y), k
    assert r.frames.dtype == np.uint8 and r.states.dtype == np.float32
    assert r.info == json.loads(json.dumps(d.info)) and np.array_equal(r.windows(8), t)


def test_cart_pole_is_visible_and_the_background_stays_high_rank():
    cfg = E.EnvConfig(distractor_mode="high")
    d = E.collect(cfg, 15600, 0)
    assert 0.15 <= V.motion_share(d, cfg) <= 0.25
    r, _ = V.pixel_probe(d, d.states, x_max=V.X_CENTRAL)
    assert r.min() > 0.90, r
    q, rho = V.pixel_probe(d, d.latents)
    assert (q > 0.9).sum() >= 64 and np.median(rho[q > 0.9]) == pytest.approx(cfg.lam_s, abs=0.02)


def test_distractors_are_ar1_with_the_configured_pole():
    d = E.collect(E.EnvConfig(distractor_mode="high"), 2000, 0)
    t = d.windows(1)
    x, y = d.latents[t], d.latents[t + 1]
    assert (x * y).sum() / (x * x).sum() == pytest.approx(0.94, abs=0.01)
    assert x.std() == pytest.approx(1, abs=0.03)


def test_angular_velocity_needs_two_frames():
    """Ridge on raw pixels: the 9-channel input reveals thetadot, one frame does not.

    One 20 ms step: over a longer step the start angle is a small part of the final
    one, so theta itself would give thetadot away."""
    n = 1800
    rng = np.random.default_rng(0)
    s = rng.uniform(-1, 1, (n, 4)) * np.array([0.1, 0.3, 0.1, 1.0])
    bg = np.full((n, 3, 64, 64), 0.6, np.float32)
    nxt = E.physics_step(s, rng.uniform(-1, 1, n), E.EnvConfig(frame_skip=1))
    f0, f1 = E.render(s, bg), E.render(nxt, bg)
    obs = W.make_obs(torch.from_numpy(f0), torch.from_numpy(f1)).numpy()
    pool = lambda x: x.reshape(n, x.shape[1], 32, 2, 32, 2).mean((3, 5)).reshape(n, -1)
    tr = np.arange(n) < 1400
    r2 = {}
    for name, x in (("nine", obs), ("one", obs[:, 3:6])):
        X = pool(x); X = X[:, X.std(0) > 1e-6]
        r2[name] = RidgeCV(alphas=np.logspace(-4, 2, 7)).fit(X[tr], nxt[tr, 3]).score(X[~tr], nxt[~tr, 3])
    assert r2["nine"] > 0.9 and r2["one"] < 0.3, r2


# ------------------------------------------------------------------- models
def _batch(H=3, B=8, device="cpu"):
    g = torch.Generator().manual_seed(0)
    return (torch.randint(0, 256, (B, H + 2, 3, 64, 64), dtype=torch.uint8, generator=g).to(device),
            (torch.rand(B, H, generator=g) * 2 - 1).to(device))


def _model(mode, **kw):
    seed_everything(0)
    return W.WorldModel(W.ModelConfig(mode=mode, dim=32, horizon=3, **kw))


def _gmax(module):
    return max((0.0 if p.grad is None else float(p.grad.abs().max())) for p in module.parameters())


def test_encoder_size_and_shape():
    e = W.Encoder(192)
    assert e(torch.zeros(2, 9, 64, 64)).shape == (2, 192)
    assert 1.2e6 < sum(p.numel() for p in e.parameters()) < 1.8e6


@pytest.mark.parametrize("predictor", ["linear", "mlp"])
@pytest.mark.parametrize("mode", W.MODES)
def test_every_module_gets_gradient(mode, predictor):
    m = _model(mode, predictor=predictor)
    out = m.loss(*_batch())
    out["total"].backward()
    assert torch.isfinite(out["total"]) and out["pred_h"].shape == (3,)
    for name, child in m.named_children():
        assert _gmax(child) > 0, name


@pytest.mark.parametrize("mode,blocked", [("jepa_sg", True), ("jepa_sigreg", False)])
def test_stop_grad_blocks_only_the_encoder_beyond_one_step(mode, blocked):
    m = _model(mode)
    m.loss(*_batch())["pred_h"][1:].sum().backward()
    assert (_gmax(m.encoder) == 0) is blocked
    assert _gmax(m.predictor) > 0
    m.zero_grad()
    m.loss(*_batch())["pred_h"][0].backward()
    assert _gmax(m.encoder) > 0 and _gmax(m.predictor) > 0


def test_stop_grad_keeps_loss_values_and_the_full_one_step_encoder_gradient():
    a, b = _model("jepa_sigreg"), _model("jepa_sg")
    pa, pb = a.loss(*_batch())["pred_h"], b.loss(*_batch())["pred_h"]
    assert torch.allclose(pa, pb, rtol=1e-5)
    pa[0].backward(); pb[0].backward()
    for x, y in zip(a.encoder.parameters(), b.encoder.parameters()):
        assert torch.allclose(x.grad, y.grad, rtol=1e-3, atol=1e-7)


def test_discount_weights():
    w = _model("jepa_discount").horizon_weights()
    assert torch.allclose(w, torch.tensor([1, .55, .55 ** 2]) / (1 + .55 + .55 ** 2))


@pytest.mark.parametrize("reg", [W.sigreg, W.cov_whiten, W.vicreg])
def test_regularisers_prefer_isotropic_unit_variance(reg):
    torch.manual_seed(0)
    z = torch.randn(4000, 16)
    base = reg(z)
    corr = z.clone(); corr[:, 1:] = z[:, :1]
    assert reg(z * 0.1) > 5 * base and reg(corr) > 5 * base


@pytest.mark.parametrize("scope,steps", [("per_step", [0, 1, 2, 3]), ("first_frame", [0]), ("pooled", [0, 1, 2, 3])])
def test_scope_selects_the_regularised_frames(scope, steps):
    torch.manual_seed(0)
    z = torch.randn(50, 4, 6, requires_grad=True)
    W.cov_whiten(W.scoped(z, scope)).backward()
    assert [h for h in range(4) if z.grad[:, h].abs().max() > 0] == steps


@pytest.mark.parametrize("reg", [W.sigreg, W.cov_whiten])
def test_scopes_differ_when_variance_changes_along_the_window(reg):
    """Frames with variance 0.5 and 1.5: white when pooled, not white at any step."""
    torch.manual_seed(0)
    z = torch.randn(20000, 2, 4) * torch.tensor([0.5, 1.5]).sqrt()[None, :, None]
    per, first, pool = (float(reg(W.scoped(z, s))) for s in ("per_step", "first_frame", "pooled"))
    assert pool < 0.2 * per and pool < 0.2 * first
    one = torch.stack([reg(z[:, h]) for h in (0, 1)]).mean()
    assert per == pytest.approx(float(one), rel=0.2 if reg is W.sigreg else 1e-4)


def test_cov_whiten_value_by_hand():
    z = torch.tensor([[1., 0.], [-1., 0.], [0., 2.], [0., -2.]]) + torch.tensor([3., 0.])
    # Cov = diag(2/3, 8/3), mean = (3, 0)
    want = ((2 / 3 - 1) ** 2 + (8 / 3 - 1) ** 2) / 2 + 9 / 2
    assert float(W.cov_whiten(z)) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("scope", W.SCOPES)
@pytest.mark.parametrize("reg_type", ["sigreg", "cov_whiten"])
def test_every_scope_and_regulariser_trains(reg_type, scope):
    m = _model("jepa_sigreg", reg_type=reg_type, sigreg_scope=scope)
    out = m.loss(*_batch())
    (m.cfg.reg_weight * out["reg"]).backward()
    assert out["reg"] > 0 and _gmax(m.encoder) > 0 and _gmax(m.predictor) == 0


# --------------------------------------------------------------- evaluation
def test_whitening_diagnostics():
    rng = np.random.default_rng(0)
    white = P.whitening(rng.normal(size=(50000, 8)))
    assert white["cov_frob_err"] < 0.05 and white["cov_eff_rank"] > 7.9
    flat = P.whitening(rng.normal(size=(50000, 8)) * np.r_[2.0, np.zeros(7)])
    assert flat["cov_eff_rank"] == pytest.approx(1) and flat["cov_eig_min"] == 0
    assert flat["cov_frob_err"] == pytest.approx(np.sqrt((9 + 7) / 8), rel=0.03)


def test_refit_and_lqr_on_a_known_linear_latent():
    cfg = E.EnvConfig(distractor_mode="none")
    A, B = E.linearize(cfg)
    rng = np.random.default_rng(0)
    T = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    s, a = rng.normal(size=(500, 4)), rng.uniform(-1, 1, 500)
    fit = lambda ridge: P.refit_dynamics(s @ T.T, a, (s @ A.T + a[:, None] * B.T) @ T.T, ridge)
    err = lambda m: P.pole_error(m[0], E.true_unstable_pole(cfg))["pole_error"]
    assert err(fit(1e-10)) < 1e-6 and err(fit(1e-4)) < 5e-4      # exact without a penalty, close with it
    Ar, Br, full = fit(1e-4)
    assert full
    K, how = P.lqr_gain(Ar, Br)
    assert how == "dare"
    r = P.run_rollouts(lambda p, c, st: -((st @ T.T) @ K.T)[:, 0], cfg, 50, 300, needs_frames=False)
    assert r["lqr_success_rate"] == 1.0 and r["lqr_mfs"] > 0.99


def test_reference_controllers():
    r = P.reference_controllers(E.EnvConfig(frame_skip=1, process_noise=0.0), 50, 300)
    assert r["true_state_lqr"]["lqr_success_rate"] == r["true_state_lqr"]["lqr_held_rate"] == 1.0
    z = r["zero_action"]
    # the end-state rule is fooled by a free pole that swings round; held_rate is not
    assert z["lqr_held_rate"] == 0.0 and z["lqr_success_rate"] > 0 and z["lqr_mfs"] < 0.7


def _oracle_lqr(scale, noise, gain):
    """z = Q [scale * s, d] with 60 AR(1) distractors and a random 64 x 64 rotation Q.
    Identify the dynamics from exploratory data, design with gain(A, B, Z), run 100 trials."""
    cfg = E.EnvConfig(distractor_mode="none")
    assert cfg.frame_skip == 3
    rng, lam = np.random.default_rng(0), cfg.lam_s
    Q = np.linalg.qr(rng.normal(size=(64, 64)))[0]
    s, a, _, ep, _ = E.simulate(cfg, 1, min_windows=5000)
    new = np.r_[True, ep[1:] != ep[:-1]]
    e = rng.standard_normal((len(s), 60))
    d = e.copy()
    for i in np.flatnonzero(~new):
        d[i] = lam * d[i - 1] + np.sqrt(1 - lam ** 2) * e[i]
    sd = s.std(0)
    enc = lambda s, d: np.hstack([scale * (s + noise * sd * rng.standard_normal(s.shape)), d]) @ Q.T
    Z, t = enc(s, d), np.flatnonzero(~new[1:])
    A, B, _ = P.refit_dynamics(Z[t], a[t], Z[t + 1])
    K = gain(A, B, Z[t])
    bg = [rng.standard_normal((100, 60))]

    def policy(prev, cur, state):
        bg[0] = lam * bg[0] + np.sqrt(1 - lam ** 2) * rng.standard_normal((100, 60))
        return -(enc(state, bg[0]) @ K.T)[:, 0]
    pole = P.pole_error(A, E.true_unstable_pole(cfg))["pole_error"]
    return P.run_rollouts(policy, cfg, 100, 300, needs_frames=False)["lqr_held_rate"], pole


def test_latent_lqr_holds_the_pole_from_a_rotated_64d_oracle():
    held, pole_error = _oracle_lqr(1.0, 0.0, lambda A, B, Z: P.latent_lqr_gain(A, B, Z)[0])
    assert held >= 0.90 and pole_error < 0.02


def test_latent_lqr_does_not_depend_on_the_scale_of_the_state_directions():
    """State directions at 1% of the distractor scale, as in a nearly collapsed encoder.
    Q = I in raw latent coordinates loses the pole here, so this check can fail."""
    white = lambda A, B, Z: P.latent_lqr_gain(A, B, Z)[0]
    assert _oracle_lqr(0.01, 0.1, white)[0] >= 0.90
    assert _oracle_lqr(0.01, 0.1, lambda A, B, Z: P.lqr_gain(A, B)[0])[0] < 0.80


def test_lqr_survives_an_uncontrollable_unstable_mode():
    K, how = P.lqr_gain(np.diag([1.1, 1.05]), np.array([[1.0], [0.0]]))
    assert how == "finite_horizon" and np.isfinite(K).all() and abs(1.1 - K[0, 0]) < 1


def test_probe_reports_information_and_its_absence():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 8)); Y = np.stack([Z[:, 0] + .1 * rng.normal(size=2000), rng.normal(size=2000)], 1)
    r = P.probe_r2(Z[:1500], Y[:1500], Z[1500:], Y[1500:])
    assert r[0] > 0.97 and abs(r[1]) < 0.05


def test_probe_penalty_respects_episodes():
    """Targets constant within an episode and unrelated to the features must not
    look predictable, and must not drag R^2 far below zero."""
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60), 30)
    Z = rng.normal(size=(60, 40))[g] + 0.1 * rng.normal(size=(1800, 40))
    Y = rng.normal(size=(60, 3))[g]
    tr = g < 48
    fit = lambda grp: P.probe_r2(Z[tr], Y[tr], Z[~tr], Y[~tr], grp).mean()
    assert fit(g[tr]) > -0.15 and fit(g[tr]) > fit(None) + 0.2


# ----------------------------------------------------------------- training
def _train(device, mode, seed=0):
    seed_everything(seed)
    d = E.collect(E.EnvConfig(distractor_mode="low"), 400, 0)
    return train(W.ModelConfig(mode=mode, dim=32, horizon=2),
                 TrainConfig(epochs=2, batch_size=32, device=device, anchor_horizon=4), d, log=lambda *_: None)


def test_cpu_training_is_deterministic_and_evaluates():
    (m, i), (_, j) = _train("cpu", "jepa_sigreg"), _train("cpu", "jepa_sigreg")
    assert [h["total"] for h in i["history"]] == [h["total"] for h in j["history"]]
    cfg = E.EnvConfig(distractor_mode="low")
    r = P.evaluate(m, E.collect(cfg, 400, 9), cfg, n_rollouts=4, steps=10)
    assert np.isfinite(r["encoder_retention"]["r2_unstable"])
    assert 0 <= r["latent_lqr"]["refit"]["lqr_mfs"] <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", W.MODES)
def test_fp16_training_on_cuda(mode):
    _, info = _train("cuda", mode)
    assert np.isfinite(info["history"][-1]["total"]) and info["skipped_amp_steps"] < info["steps"]


# ------------------------------------------------------------ cloud scripts
def test_default_scope_is_the_first_frame():
    assert W.ModelConfig().sigreg_scope == W.SCOPES[0] == "first_frame"


def test_shards_split_every_job_once_and_evenly():
    jobs = G.jobs_for("gate", [1, 12], range(5), [20.0])
    assert len(jobs) == 24 and len({j["name"] for j in jobs}) == 24
    parts = [G.shard(jobs, k, 2) for k in (0, 1)]
    assert sorted(j["name"] for p in parts for j in p) == sorted(j["name"] for j in jobs)
    load = [sum(j["cost"] for j in p) for p in parts]
    assert max(load) < 1.05 * min(load)


def _dry_run(monkeypatch, capsys, tmp_path, *args):
    monkeypatch.setattr(sys, "argv", ["run_cloud_gate.py", "--out-dir", str(tmp_path), "--dry-run", *args])
    G.main()
    cmds = [l.split() for l in capsys.readouterr().out.splitlines() if "--mode" in l]
    at = lambda c, k: c[c.index(k) + 1] if k in c else None
    assert all(at(c, "--window-horizon") == "12" for c in cmds)
    return [(at(c, "--mode"), int(at(c, "--horizon")), at(c, "--reg-weight"), int(at(c, "--dim"))) for c in cmds]


def test_default_stages_run_horizons_1_and_12(monkeypatch, capsys, tmp_path):
    run = lambda *a: _dry_run(monkeypatch, capsys, tmp_path, *a)
    assert sorted(run("--stage", "calib"), key=str) == sorted(
        [("obs_pred", H, None, 64) for H in (1, 12)] + [("jepa_sigreg", H, w, 64) for H in (1, 12) for w in ("5.0", "20.0")], key=str)
    gate = run("--stage", "gate", "--reg-weight", "20")
    assert len(gate) == 24 and {j[1] for j in gate} == {1, 12}
    mid = run("--stage", "gate", "--reg-weight", "20", "--include-mid-horizon")
    assert len(mid) == 36 and {j[1] for j in mid} == {1, 8, 12}
    with pytest.raises(SystemExit):
        run("--stage", "calib", "--include-mid-horizon")


def test_resume_does_not_reuse_runs_made_with_other_windows(monkeypatch, capsys, tmp_path):
    p = tmp_path / "obs_pred_H1_d64_s0.json"
    for H, left in ((12, 5), (8, 6)):
        a = dict(epochs=50, window_horizon=H, mode="obs_pred", horizon=1, dim=64, seed=0, reg_weight=1.0)
        held = dict(lqr_held_rate=0.0)
        p.write_text(json.dumps(dict(args=a, wall_seconds=dict(train=1.0), metrics=dict(
            whitening=dict(cov_frob_err=1.0), encoder_retention=dict(r2_unstable=0.0),
            latent_lqr=dict(learned_predictor=held, refit=held)))))
        assert len(_dry_run(monkeypatch, capsys, tmp_path, "--stage", "calib")) == left


def test_data_cache_defaults_to_12_step_windows(monkeypatch, tmp_path):
    def prepare(*args):
        monkeypatch.setattr(sys, "argv", ["prepare_cloud_data.py", "--out-dir", str(tmp_path), "--seeds", "0",
                                          "--min-windows", "40", "--eval-windows", "30", *args])
        D.main()
        return json.loads((tmp_path / "manifest.json").read_text())
    m = prepare()
    assert m["args"]["window_horizon"] == 12
    for f, n in zip(m["files"], (40, 30)):
        d = E.Dataset.load(tmp_path / f["file"])
        assert len(d.windows(12)) == f["n_windows"]["12"] >= n
        assert len(d.windows(1)) > len(d.windows(4)) > len(d.windows(8)) > len(d.windows(12))
    assert [f["status"] for f in prepare()["files"]] == ["kept", "kept"]
    with pytest.raises(SystemExit):
        prepare("--window-horizon", "8")          # never relabels files made with other windows


def test_held_out_windows_are_enough_to_detect_whitening():
    """A perfectly white AR(1) latent, sampled like the held-out set, must pass the limit."""
    cfg = E.EnvConfig(distractor_mode="none")
    lam, rng = cfg.lam_s, np.random.default_rng(0)

    def floor(**kw):
        _, _, _, ep, _ = E.simulate(cfg, D.EVAL_SEED, **kw)
        z = rng.standard_normal((len(ep), 192))
        for i in np.flatnonzero(ep[1:] == ep[:-1]) + 1:
            z[i] = lam * z[i - 1] + np.sqrt(1 - lam ** 2) * z[i]
        t = np.arange(1, len(ep) - 12)
        t = t[ep[t - 1] == ep[t + 12]]
        return [P.whitening(z[t][:, :d])["cov_frob_err"] for d in (64, 192)]
    assert max(floor(min_windows=15000, window_horizon=12)) < 0.8 * G.WHITE
    assert min(floor(n_transitions=20000)) > G.WHITE          # the earlier 20,000-row set could not


def _fake_run(path, weight, H, frob, r2):
    path.write_text(json.dumps(dict(args=dict(reg_weight=weight, horizon=H), metrics=dict(
        whitening=dict(cov_frob_err=frob), encoder_retention=dict(r2_unstable=r2)))))


def test_weight_choice_requires_whitening_at_every_horizon(tmp_path):
    f = lambda w, H, frob, r2: _fake_run(tmp_path / f"jepa_sigreg_H{H}_d64_s0_w{w:g}.json", w, H, frob, r2)
    f(5.0, 1, 0.2, 0.9); f(5.0, 8, 0.5, 0.9)
    assert G.pick_weight(tmp_path)[0] is None          # 5 fails at H = 8
    f(20.0, 1, 0.3, 0.4); f(20.0, 8, 0.3, 0.1)
    f(50.0, 1, 0.1, 0.2); f(50.0, 8, 0.1, 0.8)
    assert G.pick_weight(tmp_path)[0] == 20.0          # most retained at the shortest horizon


def test_first_h5_is_found_inside_a_nested_zip():
    payload = b"\x89HDF\r\n\x1a\n" + np.random.default_rng(0).bytes(200_000)
    for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
        inner, outer = io.BytesIO(), io.BytesIO()
        with zipfile.ZipFile(inner, "w", method) as z:
            z.writestr("notes.txt", "x" * 1000)
            z.writestr("a/push.h5", payload)
        with zipfile.ZipFile(outer, "w", zipfile.ZIP_STORED) as z:
            z.writestr("inner.zip", inner.getvalue())
        assert D.first_h5(io.BytesIO(outer.getvalue()))[:2] == ("a/push.h5", payload)
    with pytest.raises(RuntimeError):
        D.first_h5(io.BytesIO(outer.getvalue()[:100_000]))


def test_mit_check_logs_a_failure_and_does_not_raise(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr(D.urllib.request, "urlopen", refuse)
    D.check_mit(tmp_path)
    r = json.loads((tmp_path / "mit_pushing_check.json").read_text())
    assert not r["ok"] and r["stage"] == "open page" and "no network" in r["error"]
