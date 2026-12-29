"""Exact formulas vs Monte Carlo for Theorems 1-3 and the EP-IDM corollary.

Writes results/theory_verification.json. Exits 1 if any check fails. Entries in
"qualifications" are places where the claim as worded needs an extra condition;
each one is backed by a computed counterexample.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.theory import linear_analysis as L

HS = [1, 2, 3, 4, 6, 8, 10, 12]
M, D, GAMMA = 250, 192, 0.55
checks, qualifications = [], []


def check(name, ok, detail):
    checks.append(dict(name=name, passed=bool(ok), detail=detail))


def close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


SCOPES = ("first_frame", "per_step", "pooled")
BUFFER_ACTIONS = (0.1, 0.2, 0.4, 1.0)      # action effect relative to the default b_u


def bounded_buffer(res):
    """res[(scale, seed)] from mc_bounded_buffer. The crossover depends on how strongly
    actions move the state, so the whole map is reported."""
    rows = [dict(action_scale=c, seed=i, predictor=p, n_windows=r["n_windows"], start_variance=r["start_variance"],
                 **{k: r[p][k]["crossover"] for k in SCOPES}, **{"cost_H12_" + k: r[p][k]["cost_Hmax"] for k in SCOPES})
            for (c, i), r in res.items() for p in ("rolled_out", "separate_per_step")]
    get = lambda c, p: [r[k] for r in rows if r["action_scale"] == c and r["predictor"] == p for k in SCOPES]
    mid, full, weak = (get(c, "rolled_out") for c in (0.2, 1.0, 0.1))
    check("T1 bounded buffer, actions at 0.2x default: crossover at H > 1 under all three whitening scopes",
          all(h is not None and h > 1 for h in mid), f"H_lat* ({', '.join(SCOPES)}; two seeds) = {mid}")
    check("T1 bounded buffer: no crossover by H=12 at default actions, u already loses at H=1 at 0.1x",
          all(h is None for h in full) and all(h == 1 for h in weak), f"default {full}; 0.1x {weak}")
    qualifications.append(dict(
        claim="With bounded frame variance, pooled whitening also shows the Theorem 1 crossover",
        statement="In a buffer with resets, all three whitening scopes can show the crossover, but only for "
                  "intermediate action strength relative to process noise.",
        finding="Not confirmed at the default parameters. Only windows that stay in bounds are kept, which limits "
                "the error the unstable mode can build up. Strong actions leave it well predicted at every H; weak "
                "actions make it lose already at H=1. first_frame shows the crossover earliest and per_step latest.",
        evidence=dict(default_actions=full, actions_0_2x=mid, actions_0_1x=weak)))
    return rows


def theorem1(u, s, mc, mc_small, mc_noise):
    rows = []
    for H in HS:
        r = dict(H=H, gain_obs_u=L.gain_obs(u, H), gain_obs_s=L.gain_obs(s, H),
                 cost_lat_u=L.cost_lat(u, H), cost_lat_s=L.cost_lat(s, H),
                 cost_lat_pooled_u=L.cost_lat_pooled(u, H))
        m = mc[H - 1]
        r.update(mc_gain_obs_u=m["gain_u"], mc_gain_obs_s=m["gain_s"],
                 mc_cost_lat_u=m["cost_u"], mc_cost_lat_s=m["cost_s"],
                 mc_retained_u_obs=m["retained_u_obs"],
                 mc_retained_u_latent=m["retained_u_latent"])
        rows.append(r)
    Ho = L.first_crossover(lambda H: L.gain_obs(u, H), lambda H: L.gain_obs(s, H))
    Hl = L.first_crossover(lambda H: L.cost_lat(u, H), lambda H: L.cost_lat(s, H))
    mHo = next((m["H"] for m in mc if m["gain_u"] > m["gain_s"]), None)
    mHl = next((m["H"] for m in mc if m["cost_u"] > m["cost_s"]), None)
    check("T1 exact vs MC gains and costs agree within 4%",
          all(close(r[k], r["mc_" + k], 0.04) for r in rows
              for k in ("gain_obs_u", "gain_obs_s", "cost_lat_u", "cost_lat_s")),
          "max rel. error %.4f" % max(abs(r[k] / r["mc_" + k] - 1) for r in rows
              for k in ("gain_obs_u", "gain_obs_s", "cost_lat_u", "cost_lat_s")))
    check("T1 crossovers exist and MC finds the same integers", Ho and Hl and Ho == mHo and Hl == mHl,
          f"exact H_obs*={Ho}, H_lat*={Hl}; MC H_obs*={mHo}, H_lat*={mHl}")
    check("T1 dichotomy in the simulated 251-dim system (d=192)",
          mc[0]["retained_u_latent"] > .9 and mc[11]["retained_u_latent"] < .1
          and mc[0]["retained_u_obs"] < .1 and mc[11]["retained_u_obs"] > .9,
          "retained u, H=1 -> H=12: latent %.3f -> %.3f, obs %.3f -> %.3f" % (
              mc[0]["retained_u_latent"], mc[11]["retained_u_latent"],
              mc[0]["retained_u_obs"], mc[11]["retained_u_obs"]))
    # failure control: replace the unstable pole by a stable one
    uc = replace(u, lam=0.95)
    hc = L.first_crossover(lambda H: L.cost_lat(uc, H), lambda H: L.cost_lat(s, H))
    check("T1 failure control: lam_u=0.95 gives no latent crossover", hc is None, f"H_lat*={hc}")
    # negative control
    check("T1 negative control, M=100 < d-1, p=M+1 channels: u kept at every H",
          all(m["retained_u_latent"] > .999 for m in mc_small),
          "min retained %.4f" % min(m["retained_u_latent"] for m in mc_small))
    H_noise = L.first_crossover(lambda H: L.cost_lat(u, H), lambda H: 1.0)
    check("T1 M=100 plus 150 noise-only channels: u is ejected once Cost_lat(u) > 1",
          mc_noise[0]["retained_u_latent"] > .9 and mc_noise[11]["retained_u_latent"] < .1,
          "exact threshold H=%d; retained at H=1 %.3f, at H=12 %.3f" % (
              H_noise, mc_noise[0]["retained_u_latent"], mc_noise[11]["retained_u_latent"]))
    qualifications.append(dict(
        claim="Negative control: no ejection when M < d - r_u",
        statement="If the observation has exactly M + r_u <= d independent directions, no mode is ejected at any "
                  "H. If it has at least d, the unstable mode is ejected once Cost_lat(u;H) exceeds the cost of "
                  "the d-th cheapest direction, which is at most 1 for whitened noise.",
        finding="True when the observation has only M + r_u independent directions. If it also has "
                "noise-only directions, isotropic whitening can fill spare latent dimensions with "
                "amplified noise at cost 1, and u is still ejected once Cost_lat(u;H) > 1.",
        evidence=dict(H_threshold_noise=H_noise,
                      retained_u_H12_with_noise_channels=mc_noise[11]["retained_u_latent"],
                      retained_u_H12_without=mc_small[11]["retained_u_latent"])))
    # pooled variance
    pooled = [L.cost_lat_pooled(u, H) for H in range(1, 61)]
    Hp = L.first_crossover(lambda H: L.cost_lat_pooled(u, H), lambda H: L.cost_lat(s, H))
    lim = L.pooled_cost_limit(u)
    check("T1 pooled-variance edge case: cost stays bounded and no crossover up to H=60",
          Hp is None and max(pooled) < 1 and close(L.cost_lat_pooled(u, 300), lim, .01),
          "max pooled cost %.4f, limit %.4f, value at H=300 %.4f" % (max(pooled), lim, L.cost_lat_pooled(u, 300)))
    per = [L.cost_lat_per_step(u, H) for H in range(1, 61)]
    Hs = L.first_crossover(lambda H: L.cost_lat_per_step(u, H), lambda H: L.cost_lat(s, H))
    check("T1 per-step whitening of unbounded trajectories also has no crossover up to H=60",
          Hs is None, "max per-step cost %.4f" % max(per))
    qualifications.append(dict(
        claim="Longer horizons eject the unstable mode under isotropic whitening",
        finding="For unbounded trajectories this needs unit variance enforced at the window's first frame "
                "(sigreg_scope=first_frame). Pooled whitening (Toso & LeCun) and per-step whitening both "
                "divide the growing error by a growing variance, and the reversal does not occur. The scopes "
                "agree when frame variance is bounded; see the bounded-buffer check.",
        evidence=dict(pooled_cost_limit_u=lim, max_pooled_cost_u=max(pooled), H_lat_star_pooled=Hp,
                      max_per_step_cost_u=max(per), H_lat_star_per_step=Hs)))
    return dict(rows=rows, H_obs_star=Ho, H_lat_star=Hl, mc_H_obs_star=mHo, mc_H_lat_star=mHl,
                pooled_cost_limit_u=lim, negative_control=mc_small, noise_channel_control=mc_noise,
                H_threshold_noise_channels=H_noise)


def sensitivity(u, s):
    out = []
    for P in (0.03, 0.0625, 0.09, 0.1225, 0.25, 0.5, 1.0):
        v = replace(u, P=P)
        lu, ls = L.discounted_limits(v, s, GAMMA)
        out.append(dict(P_u=P,
            H_obs_star=L.first_crossover(lambda H: L.gain_obs(v, H), lambda H: L.gain_obs(s, H)),
            H_lat_star=L.first_crossover(lambda H: L.cost_lat(v, H), lambda H: L.cost_lat(s, H)),
            discount_ordering_holds_H1_20=all(L.cost_lat(v, H, GAMMA) < L.cost_lat(s, H, GAMMA) for H in range(1, 21)),
            discounted_limit_u=lu, discounted_limit_s=ls))
    return out


def epidm(u, s, mcg, mcu, mcs):
    rows = []
    for H in range(1, 21):
        r = dict(H=H, cost_gap=L.cost_lat(u, H) - L.cost_lat(s, H), idm_gain=L.idm_gain(u, H),
                 lambda_idm_star=L.lambda_idm_star(u, s, H),
                 u_weight_at_lambda_1=L.optimal_mixture(u, s, H, 1.0))
        if H in mcg:
            r["mc_lambda_idm_star"] = max(0., mcu[:H].mean() - mcs[:H].mean()) / mcg[H]
        rows.append(r)
    lam = {r["H"]: r["lambda_idm_star"] for r in rows}
    far = L.lambda_idm_star(u, s, 41) / L.lambda_idm_star(u, s, 40)
    slope = np.polyfit(range(14, 21), np.log([lam[H] for H in range(14, 21)]), 1)[0]
    check("EP-IDM weight grows like lam_u^(2H)", close(far, u.lam ** 2, .01),
          "ratio at H=40->41 %.4f vs lam_u^2=%.4f; log-slope over H=14..20 %.4f vs %.4f" % (
              far, u.lam ** 2, slope, 2 * np.log(u.lam)))
    pairs = [(r["lambda_idm_star"], r["mc_lambda_idm_star"]) for r in rows if "mc_lambda_idm_star" in r and r["H"] >= 8]
    check("EP-IDM exact vs MC lambda* within 6% (H=8,10,12)", all(close(a, b, .06) for a, b in pairs), str(
        [(round(a, 2), round(b, 2)) for a, b in pairs]))
    check("EP-IDM gain is bounded by Var(a)/H", all(r["idm_gain"] <= u.va / r["H"] for r in rows), "H=1..20")
    # globally optimal single coordinate when mixtures of u and a distractor are allowed
    mix = []
    for H in (8, 12, 20):
        ls = L.lambda_idm_star(u, s, H)
        mix.append(dict(H=H, lambda_idm_star=ls, **{f"u_share_at_{n}": L.optimal_mixture(u, s, H, l) for n, l in
                        (("lambda_8", 8.0), ("1.05x_star", 1.05 * ls), ("3x_star", 3 * ls))}))
    qualifications.append(dict(
        claim="lambda_IDM*(H) is the EP-IDM weight needed to keep the unstable mode",
        statement="Among encoders with one mode per coordinate, keeping u needs weight at least "
                  "lambda_IDM*(H) = (Cost_lat(u;H) - Cost_lat(s;H))_+ / Gain_IDM(u;H), and "
                  "lambda_IDM*(H+1)/lambda_IDM*(H) -> lam_u^2.",
        finding="It is where a coordinate dedicated to u ties with one dedicated to a distractor. When mixed "
                "coordinates are allowed, the optimum below and well above that weight can be a distractor "
                "coordinate with a trace of u, so lambda* is necessary but not sufficient at long H. State the "
                "corollary for dedicated coordinates, or prove the mixed case.",
        evidence=mix))
    return dict(rows=rows, mixtures=mix)


def discounting(u, s, mcu, mcs):
    rows, mc_ok = [], True
    for H in range(1, 21):
        w = GAMMA ** np.arange(H)
        r = dict(H=H, cost_u=L.cost_lat(u, H, GAMMA), cost_s=L.cost_lat(s, H, GAMMA),
                 mc_cost_u=float((w * mcu[:H]).sum() / w.sum()), mc_cost_s=float((w * mcs[:H]).sum() / w.sum()))
        rows.append(r); mc_ok &= r["mc_cost_u"] < r["mc_cost_s"]
    check("T3 discount 0.55 keeps Cost(u) < Cost(s) for H=1..20 (exact and MC)",
          mc_ok and all(r["cost_u"] < r["cost_s"] for r in rows),
          "smallest margin %.4f" % min(r["cost_s"] - r["cost_u"] for r in rows))
    bad = L.first_crossover(lambda H: L.cost_lat(u, H, .9), lambda H: L.cost_lat(s, H, .9), 20)
    check("T3 failure control: gamma=0.9 > lam_u^-2 breaks the ordering by H=20", bad is not None, f"first H={bad}")
    g, g0 = L.discount_threshold(u, s), L.discount_threshold_noiseless(u, s)
    holds = lambda q: all(L.cost_lat(u, H, q) < L.cost_lat(s, H, q) for H in range(1, 401))
    check("T3 exact threshold gamma*: ordering holds just below it and fails just above (H=1..400)",
          holds(g - .002) and not holds(g + .002) and GAMMA < g < u.lam ** -2,
          "gamma*=%.5f (%.5f without observation noise), lam_u^-2=%.2f" % (g, g0, u.lam ** -2))
    v = replace(u, P=0.0625)
    hb = L.first_crossover(lambda H: L.cost_lat(v, H, GAMMA), lambda H: L.cost_lat(s, H, GAMMA), 60)
    lu, ls = L.discounted_limits(v, s, GAMMA)
    qualifications.append(dict(
        claim="gamma < lam_u^-2 keeps Cost_gamma(u;H) < Cost_gamma(s;H)",
        statement="Given Cost_lat(u;1) < Cost_lat(s;1), the ordering holds for every H iff gamma <= gamma*, where "
                  "gamma* is the unique root of the H -> infinity cost difference. Without observation noise, "
                  "gamma* = (q - r)/(q lam_u^2 - r lam_s^2) with q = 1 - lam_s^2 and r = sigma_u^2/P_u. "
                  "Always gamma* < lam_u^-2.",
        finding="gamma < lam_u^-2 makes the discounted cost finite, not smaller. Without observation noise the "
                "ordering as H grows needs (sigma_u^2/P_u)/(1-gamma lam_u^2) < (1-lam_s^2)/(1-gamma lam_s^2).",
        evidence=dict(gamma_star=g, gamma_star_noiseless=g0, gamma_star_at_P_u_0_0625=L.discount_threshold(v, s),
                      P_u=0.0625, gamma=GAMMA, first_H_violated=hb, limit_u=lu, limit_s=ls)))
    return rows


def theorem2(jobs_mc):
    rows = []
    for lc in (0.95, 0.70, 0.30, 0.00):
        r = L.theorem2_row(lc, 1.25, 1.0, .01, .0025, .25, 12, .85, 1.0)
        r.update(jobs_mc[lc]); rows.append(r)
    check("T2 exact vs MC: errors within 3%, pole within 0.02",
          all(close(r["nmse_faithful"], r["mc_nmse_faithful"], .03) and close(r["nmse_learned"], r["mc_nmse_learned"], .03)
              and abs(r["pole_learned"] - r["mc_pole_learned"]) < .02 for r in rows), "4 closed-loop poles")
    check("T2 learned predictor beats the faithful one and has a smaller pole at every lam_cl",
          all(r["nmse_learned"] < r["nmse_faithful"] and r["pole_learned"] < 1.25 for r in rows),
          "poles " + ", ".join("%.3f" % r["pole_learned"] for r in rows))
    check("T2 for lam_cl <= 0.7: faithful costs more than the distractor, learned costs less, pole looks stable",
          all(r["nmse_faithful"] > r["nmse_stable_distractor"] > r["nmse_learned"] and r["pole_learned"] < 1 for r in rows[1:]),
          "holds for 0.70, 0.30, 0.00")
    o, a = L.closed_loop_maps(1.25, 1.0, 0.0, .26, .01, .25, 1e-10, 12)
    az = L.best_rollout_pole(o, a)[0]
    check("T2 failure control: without feedback (K=0) and noise the true pole is recovered", abs(az - 1.25) < 1e-3, "pole %.5f" % az)
    lcs = [round(.05 * i, 2) for i in range(20)]
    poles, cross = L.pole_bias_sweep(lcs)
    check("T2 pole bias grows monotonically with feedback on lam_cl = 0, 0.05, ..., 0.95",
          all(x < y for x, y in zip(poles, poles[1:])) and poles[-1] < 1.25,
          "pole %.3f at 0 to %.3f at 0.95; crosses 1 at lam_cl=%.4f" % (poles[0], poles[-1], cross))
    qualifications.append(dict(
        claim="Feedback leakage makes the learned pole look stable",
        statement="In the tested system the learned pole is below lam_u at every lam_cl and falls as feedback gets "
                  "stronger. It drops below 1 only under strong enough feedback.",
        finding="At lam_cl=0.95 the learned pole is still above 1 and the faithful predictor already costs less "
                "than the distractor. Monotonicity is checked on a grid for one parameter set, not proved.",
        evidence=dict({k: rows[0][k] for k in ("lam_cl", "pole_learned", "nmse_faithful", "nmse_stable_distractor")},
                      lam_cl_where_pole_is_1=cross)))
    return dict(rows=rows, sweep=[dict(lam_cl=c, pole_learned=p) for c, p in zip(lcs, poles)], lam_cl_where_pole_is_1=cross)


def mc_t2(lc, N, seed):
    K, P = lc - 1.25, .26 / (1 - lc ** 2)
    o, a = L.mc_closed_loop(1.25, 1.0, K, P, .01, .25, .0025, 12, N, seed)
    az, bz, nm = L.best_rollout_pole(o, a)
    return dict(mc_nmse_faithful=L.rollout_nmse(o, a, 1.25, 1.0)[0], mc_nmse_learned=nm, mc_pole_learned=az)


def table(title, rows, cols):
    print("\n" + title)
    print("  ".join(f"{c[-18:]:>18}" for c in cols))
    for r in rows:
        print("  ".join(f"{'none' if r[c] is None else format(r[c], '.4g') if isinstance(r[c], float) else r[c]!s:>18}" for c in cols))


def main():
    t0 = time.time()
    u, s = L.default_modes()
    runs = [(dec, p) for dec in (False, True) for p in (0.2, 0.4, 0.785, 1.2)]
    with ProcessPoolExecutor(4) as ex:
        f1 = ex.submit(L.mc_mode_selection, u, s, M, D, 12, 60000, 0)
        f2 = ex.submit(L.mc_mode_selection, u, s, 100, D, 12, 40000, 1)
        f3 = ex.submit(L.mc_mode_selection, u, s, 100, D, 12, 40000, 2, 150)
        fu = ex.submit(L.mc_cost_steps, u, 20, 400000, 3)
        fs = ex.submit(L.mc_cost_steps, s, 20, 400000, 4)
        fg = {H: ex.submit(L.mc_idm_gain, u, H, 200000, 5 + H) for H in HS}
        f_t2 = {lc: ex.submit(mc_t2, lc, 400000, 40 + i) for i, lc in enumerate((0.95, 0.70, 0.30, 0.00))}
        fb = {(c, i): ex.submit(L.mc_bounded_buffer, replace(u, b=u.b * c), s, 12, 120000, 60 + i)
              for c in BUFFER_ACTIONS for i in range(2)}
        fd = ex.submit(L.encoder_descent, u, s, 12, runs)
        mcu, mcs = fu.result(), fs.result()
        t1 = theorem1(u, s, f1.result(), f2.result(), f3.result())
        bb = bounded_buffer({k: f.result() for k, f in fb.items()})
        idm = epidm(u, s, {H: f.result() for H, f in fg.items()}, mcu, mcs)
        disc = discounting(u, s, mcu, mcs)
        desc = [dict(decoupled=r[0], phi0=r[1], u_weight=w, pole=az) for r, (w, az) in zip(runs, fd.result())]
        t2 = theorem2({lc: f.result() for lc, f in f_t2.items()})
    check("T3 decoupling: at H=12 every start ends on u with stop-grad, on s without",
          all((r["u_weight"] > .95) if r["decoupled"] else (r["u_weight"] < .05) for r in desc),
          "u weight: decoupled %s, full %s" % ([round(r["u_weight"], 3) for r in desc if r["decoupled"]],
                                              [round(r["u_weight"], 3) for r in desc if not r["decoupled"]]))
    sens = sensitivity(u, s)
    out = dict(parameters=dict(unstable=asdict(u), stable=asdict(s), M=M, d=D, gamma=GAMMA,
                               not_in_brief=["P_u=0.1225", "P_s=1", "b_u=1", "Var(a)=0.25 for Theorem 1",
                                             "lam_s=0.85 and P_s=1 for the Theorem 2 distractor"]),
               theorem1=t1, bounded_buffer=bb, sensitivity_to_P_u=sens, ep_idm=idm, discount=disc, decoupling=desc, theorem2=t2,
               checks=checks, qualifications=qualifications,
               n_passed=sum(c["passed"] for c in checks), n_failed=sum(not c["passed"] for c in checks),
               wall_seconds=time.time() - t0)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/theory_verification.json").write_text(json.dumps(out, indent=1, default=float))
    table("Theorem 1  (H_obs*=%s, H_lat*=%s)" % (t1["H_obs_star"], t1["H_lat_star"]), t1["rows"],
          ["H", "gain_obs_u", "gain_obs_s", "cost_lat_u", "cost_lat_s", "mc_cost_lat_u", "mc_retained_u_obs", "mc_retained_u_latent", "cost_lat_pooled_u"])
    table("Sensitivity to the start-state variance P_u", sens, list(sens[0]))
    table("EP-IDM weight", [r for r in idm["rows"] if r["H"] in HS + [16, 20]], ["H", "cost_gap", "idm_gain", "lambda_idm_star", "u_weight_at_lambda_1"])
    table("EP-IDM: share of u in the best mixed coordinate", idm["mixtures"], list(idm["mixtures"][0]))
    table("Discount gamma=0.55", [r for r in disc if r["H"] in HS + [16, 20]], ["H", "cost_u", "cost_s", "mc_cost_u", "mc_cost_s"])
    table("Encoder decoupling, H=12", desc, ["decoupled", "phi0", "u_weight", "pole"])
    table("Bounded buffer: H_lat* by whitening scope", bb, ["action_scale", "seed", "predictor", "n_windows", *SCOPES])
    table("Theorem 2, H=12", t2["rows"], ["lam_cl", "nmse_faithful", "nmse_learned", "pole_learned", "mc_pole_learned", "nmse_direct_multistep", "nmse_stable_distractor"])
    print()
    for c in checks:
        print("PASS" if c["passed"] else "FAIL", "|", c["name"], "|", c["detail"])
    for q in qualifications:
        print("QUALIFY |", q["claim"], "|", q["finding"])
    print(f"\n{out['n_passed']} passed, {out['n_failed']} failed, {out['wall_seconds']:.1f}s")
    return 1 if out["n_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
