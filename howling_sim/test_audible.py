"""Tests for the notch-filter action and the audible-state POMDP experiment
(docs/plan_audio_only.md, changes 2-4)."""

import numpy as np
import pytest
from scipy.signal import sosfilt, sosfreqz

import howling_sim as hs
import hsi_audible as aud
import hsi_features as feat
import hsi_live as live
import hsi_notch as notch
import hsi_pomdp as pomdp

FS = hs.FS


# ------------------------------------------------------------- in-loop filter
class _FixedSOS:
    def __init__(self, sos):
        self.sos = sos
        self.zi = np.zeros((len(sos), 2))

    def process(self, x):
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y


def test_simulate_loop_with_in_loop_filter_matches_naive():
    rng = np.random.default_rng(0)
    F = rng.standard_normal(60) * np.exp(-np.arange(60) / 15) * 0.2
    n, d = 1500, 8
    v = rng.standard_normal(n) * 0.1
    g = np.full(n, 0.9)
    sos = notch.peaking_sos(1000.0, -10.0, 100.0)
    # naive: pre[t] = g[t-d] y[t-d]; w = filter(pre) sample by sample; u = clip(w)
    y, u = np.zeros(n), np.zeros(n)
    pre = np.zeros(n)
    zi = np.zeros((1, 2))
    for t in range(n):
        if t >= d:
            pre[t] = g[t - d] * y[t - d]
        w, zi = sosfilt(sos, pre[t:t + 1], zi=zi)
        u[t] = np.clip(w[0], -0.5, 0.5)
        k = np.arange(min(len(F), t + 1))
        y[t] = v[t] + F[k] @ u[t - k]
    out = hs.simulate_loop(v, F, g, delay=d, clip=0.5, block=3, filt=_FixedSOS(sos))
    np.testing.assert_allclose(out.y, y, atol=1e-10)
    np.testing.assert_allclose(out.u, u, atol=1e-10)


# ------------------------------------------------------------------ notch bank
def _gain_db(sos, f):
    w, h = sosfreqz(sos, worN=[f], fs=FS)
    return 20 * np.log10(np.abs(h[0]))


def test_peaking_notch_depth_and_width():
    sos = notch.peaking_sos(2000.0, -10.0, 2000.0 / 30)
    assert _gain_db(sos, 2000.0) == pytest.approx(-10.0, abs=0.05)
    assert abs(_gain_db(sos, 3000.0)) < 0.3
    assert abs(_gain_db(sos, 1000.0)) < 0.3


def test_notch_bank_adds_deepens_and_caps():
    bank = notch.NotchBank()
    bank.add(1000.0)
    assert bank.depth_total_db() == pytest.approx(notch.NOTCH_DEPTH_DB)
    bank.add(1005.0)                                    # inside the first notch: deepen
    assert len(bank.notches) == 1
    assert bank.notches[0][1] == pytest.approx(2 * notch.NOTCH_DEPTH_DB)
    for _ in range(5):
        bank.add(1000.0)
    assert bank.notches[0][1] == pytest.approx(notch.MAX_DEPTH_DB)
    for f in range(9):
        bank.add(200.0 + 700 * f)
    assert len(bank.notches) == notch.MAX_NOTCHES
    assert _gain_db(bank.sos(), 200.0 + 700 * 8) == pytest.approx(-notch.NOTCH_DEPTH_DB, abs=0.5)
    # the repeatedly confirmed (deep) notch survives; the oldest shallow ones go
    assert [1000.0, notch.MAX_DEPTH_DB] in bank.notches
    assert all(f != 200.0 and f != 900.0 for f, _ in bank.notches)


def test_notch_bandwidth_has_a_floor_for_low_howls():
    assert notch.bandwidth_hz(150.0) == pytest.approx(notch.MIN_BW_HZ)
    assert notch.bandwidth_hz(3000.0) == pytest.approx(3000.0 / notch.Q)


def test_empty_bank_passes_audio_unchanged():
    x = np.random.default_rng(1).standard_normal(1000)
    np.testing.assert_array_equal(notch.NotchBank().process(x), x)


# ------------------------------------------------------------- audible states
def test_howl_rise_small_for_clean_audio_large_for_howl():
    rng = np.random.default_rng(2)
    t = np.arange(6 * FS) / FS
    v = (0.1 * np.sin(2 * np.pi * 330 * t) * (1 + np.sin(2 * np.pi * 1.5 * t))
         + 0.02 * rng.standard_normal(len(t)))
    howl = 0.3 * 10 ** (40 * (t - t[-1]) / 20) * np.sin(2 * np.pi * 2100 * t)  # 40 dB/s
    r_clean = aud.howl_rise(v, v)
    r_howl = aud.howl_rise(v + howl, v)
    assert np.median(r_clean) < aud.EMERGING_DB
    assert r_howl[-1] > aud.LOUD_DB
    assert len(r_howl) == len(feat.decision_ends(len(v)))


def test_audible_states_use_hysteresis():
    E, L, Eo, Lo = aud.EMERGING_DB, aud.LOUD_DB, aud.EMERGING_OFF_DB, aud.LOUD_OFF_DB
    r = np.array([0, E - .1, E, Eo, Eo - .1, L, Lo, Lo - .1, 0, L - .1])
    np.testing.assert_array_equal(aud.to_audible_states(r), [0, 0, 1, 1, 0, 2, 2, 1, 0, 1])
    assert Eo < E < Lo < L


# ------------------------------------------------------------- closed loop
class _OracleNotch:
    """Notches the clip's true howl frequency at the first decision."""
    needs_audio = True

    def __init__(self, f):
        self.f = f

    def reset(self):
        self.done = False

    def decide(self, t, obs):
        if self.done:
            return pomdp.KEEP
        self.done = True
        return pomdp.NOTCH

    def notch_freq(self, extractor):
        return self.f


def test_oracle_notch_at_howl_frequency_reduces_loud_howl(hsi_clip):
    row, root, src = hsi_clip
    delay = int(round(float(row["delay_ms"]) / 1000 * FS))
    _, info = hs.normalise_air_to_msg(live.load_raw_air(root, 1), delay, FS, float(row["msg_db"]))
    never = live.simulate_closed_loop(row, root, src, pomdp.NeverCutPolicy())
    oracle = live.simulate_closed_loop(row, root, src, _OracleNotch(info.freq_hz))
    assert never["loud_s"] > 1.0
    assert oracle["loud_s"] < never["loud_s"]
    assert oracle["notch_depth_db"] == pytest.approx(notch.NOTCH_DEPTH_DB)
    assert oracle["reward_audible"] > never["reward_audible"]
    assert 0 < oracle["music_loss_db"] < 0.5          # one narrow notch barely touches the music
    assert never["music_loss_db"] == pytest.approx(0.0)


def test_audible_metrics_are_consistent(hsi_clip):
    row, root, src = hsi_clip
    res = live.simulate_closed_loop(row, root, src, pomdp.NeverCutPolicy())
    st = res["audible_states"]
    dt = pomdp.DT_S
    assert res["loud_s"] == pytest.approx(dt * np.sum(st == aud.LOUD))
    assert res["howl_s"] == pytest.approx(dt * np.sum(st >= aud.EMERGING))
    assert res["reward_audible"] == pytest.approx(
        -aud.LOUD_PER_S * res["loud_s"] - aud.EMERGING_PER_S * (res["howl_s"] - res["loud_s"]))
    assert res["false_actions"] == 0
    np.testing.assert_array_equal(res["music_loss_t"], 0.0)


def test_actions_are_charged_by_music_loss_while_they_last(hsi_clip):
    row, root, src = hsi_clip
    res = live.simulate_closed_loop(row, root, src, _OracleNotch(1000.0))
    loss = res["music_loss_t"]
    assert loss[0] > 0 and np.all(loss == loss[0])          # notch from the first step on
    assert loss[-1] == pytest.approx(res["music_loss_db"])
    howl = -aud.LOUD_PER_S * res["loud_s"] - aud.EMERGING_PER_S * (res["howl_s"] - res["loud_s"])
    assert res["reward_audible"] == pytest.approx(
        howl - aud.LOSS_COST_PER_DB_S * pomdp.DT_S * loss.sum())


def test_rule_can_notch_instead_of_cut():
    names = feat.FEATURE_NAMES
    rule = pomdp.ThresholdRulePolicy({"papr": 20}, refractory_s=0.0, action=pomdp.NOTCH)
    o = np.zeros(len(names))
    o[names.index("papr")] = 25
    assert rule.decide(0.0, o) == pomdp.NOTCH


# ----------------------------------------------------- audible POMDP (semi-MDP)
def test_estimate_models_counts_keep_hold_and_macro_transitions():
    K = 3
    logs = [{"states": np.array([0, 0, 1, 2, 2, 1, 0, 0, 0, 1]),
             "actions": np.array([0, 0, 0, 2, 0, 0, 0, 0, 0, 0]),
             "obs": np.zeros((10, len(feat.FEATURE_NAMES)))}]
    m = aud.estimate_counts(logs, hold_steps=K)
    # notch at t=3: hold transitions are t=3..5 -> (2,2), (2,1), (1,0)
    assert m["hold"].sum() == 3 and m["hold"][2, 1] == 1 and m["hold"][1, 0] == 1
    assert m["macro"].sum() == 1 and m["macro"][2, 0] == 1         # s_3 -> s_6
    # natural dynamics only: transitions before the first intervention (t = 0..2);
    # later steps are shaped by the notch that is still in the loop
    assert m["keep"].sum() == 3


def test_natural_logs_define_keep_dynamics():
    natural = [{"states": np.array([0, 1, 2, 2, 2, 2]), "actions": np.zeros(6, int)}]
    explore = [{"states": np.array([0, 2, 0, 0]), "actions": np.array([0, 0, 0, 0])}]
    m = aud.estimate_counts(explore, hold_steps=2, natural_logs=natural)
    assert m["keep"][2, 2] == 3 and m["keep"][2, 0] == 0      # from the natural run only


def test_semi_mdp_prefers_notch_when_it_ends_a_loud_howl():
    P_keep = np.array([[.99, .01, 0], [0, .9, .1], [0, 0, 1.]])
    P_macro = np.array([[1., 0, 0], [.9, .1, 0], [.8, .2, 0]])
    R_keep = np.array([0.0, -0.3, -1.6])
    R_macro = np.array([-2.5, -4.0, -12.0])
    Q = aud.semi_mdp_q(P_keep, P_macro, R_keep, R_macro, hold_steps=31)
    assert Q[aud.LOUD, 1] > Q[aud.LOUD, 0]
    assert Q[aud.NONE, 0] > Q[aud.NONE, 1]


def test_audible_policy_holds_and_uses_hold_transitions():
    rng = np.random.default_rng(3)
    obs = pomdp.NaiveBayesObs.fit([rng.normal(m, 1, (300, len(feat.FEATURE_NAMES)))
                                   for m in range(3)], feature_names=feat.FEATURE_NAMES)
    Q = np.array([[0.0, -5.0], [-1.0, 0.0], [-10.0, 0.0]])
    P_keep = np.full((3, 3), 1 / 3)
    P_hold = np.array([[1., 0, 0], [1., 0, 0], [1., 0, 0]])
    pol = aud.AudibleQMDPPolicy(Q, P_keep, P_hold, obs, tau=1.0, hold_steps=5)
    pol.reset()
    loud = np.full(len(feat.FEATURE_NAMES), 2.0)
    acts = [pol.decide(k * pomdp.DT_S, loud) for k in range(20)]
    i = acts.index(pomdp.NOTCH)
    assert acts[i + 1:i + 5] == [pomdp.KEEP] * 4          # held
    np.testing.assert_allclose(pol.belief.sum(), 1.0)
    assert pomdp.NOTCH in acts[i + 5:]                     # free again after the hold


def _toy_audible_policy(act_bias):
    class Flat:
        def log_lik(self, obs):
            return np.zeros(aud.N_AUD)
    Q = np.array([[0.0, -5.0], [0.0, -5.0], [0.0, -5.0]])   # notching looks 5 worse everywhere
    P = np.full((3, 3), 1 / 3)
    return aud.AudibleQMDPPolicy(Q, P, P, Flat(), tau=1.0, act_bias=act_bias)


def test_act_bias_makes_the_policy_more_sensitive():
    obs = np.zeros(6)
    assert _toy_audible_policy(0.0).decide(0.0, obs) == pomdp.KEEP
    assert _toy_audible_policy(4.9).decide(0.0, obs) == pomdp.KEEP
    assert _toy_audible_policy(5.1).decide(0.0, obs) == pomdp.NOTCH


def test_random_explore_ignores_audio_and_respects_the_hold():
    runs = []
    for obs in (np.zeros(6), np.full(6, 1e6)):
        pol = aud.RandomExplorePolicy(prob=0.2, seed=3, n_steps=700)
        runs.append([pol.decide(i * pomdp.DT_S, obs) for i in range(700)])
    assert runs[0] == runs[1]                     # notch times do not depend on the audio
    t = np.flatnonzero(np.array(runs[0]) == pomdp.NOTCH)
    assert len(t) > 2 and np.diff(t).min() >= aud.HOLD_STEPS


def test_random_explore_start_times_cover_the_clip():
    first = []
    for seed in range(60):
        pol = aud.RandomExplorePolicy(prob=1.0, seed=seed, n_steps=700)
        first.append(next(i for i in range(700) if pol.decide(0, np.zeros(6)) == pomdp.NOTCH))
    assert min(first) < 150 and max(first) > 550


def test_run_loop_matches_simulate_closed_loop(hsi_clip):
    """The generic loop runner (used for full songs) is the same simulation."""
    row, root, src = hsi_clip
    s, a, c, delay, msg_db, base = live._clip_setup(row)
    F, _ = hs.normalise_air_to_msg(live.load_raw_air(root, a), delay, live.FS, msg_db)
    v = live.reconstruct_v(row, src, s, a, c)
    pol = pomdp.ThresholdRulePolicy({"papr": 15.0}, action=pomdp.NOTCH)
    out, rec = live.run_loop(v, F, base, delay, pol)
    r = live.simulate_closed_loop(row, root, src, pol)
    np.testing.assert_array_equal(out.y, r["y"])
    np.testing.assert_array_equal(rec["actions"], r["actions"])


def test_paired_macro_q_compares_keep_and_notch_over_the_same_time():
    # notching and keeping lead to the same place, notching only costs 2 more
    P = np.array([[.9, .1, 0], [.3, .5, .2], [0, .1, .9]])
    R = np.array([0.0, -5.0, -40.0])
    Q = aud.paired_macro_q(P, R, P, R - 2.0)
    np.testing.assert_allclose(Q[:, 0] - Q[:, 1], 2.0, atol=1e-6)
    # notch clears an emerging howl: worth doing there, not in 'none'
    P_notch = np.array([[.9, .1, 0], [.9, .1, 0], [.5, .4, .1]])
    Q = aud.paired_macro_q(P, R, P_notch, R - 2.0)
    assert Q[aud.EMERGING, 1] > Q[aud.EMERGING, 0]
    assert Q[aud.NONE, 1] < Q[aud.NONE, 0]


def test_paired_counts_use_the_same_clip_and_step():
    n = 20
    nat = np.zeros(n, int); nat[10:] = aud.LOUD          # noqa: E702
    one = np.zeros(n, int)                               # notch stops the howl
    acts = np.full(n, pomdp.KEEP); acts[5] = pomdp.NOTCH  # noqa: E702
    c = aud.paired_macro_counts([{"states": one, "actions": acts}], [{"states": nat}], hold_steps=8)
    assert c["keep"][aud.NONE, aud.LOUD] == 1 and c["notch"][aud.NONE, aud.NONE] == 1
    assert c["keep"].sum() == c["notch"].sum() == 1


# ------------------------------------------------------- start/stop songs
def test_start_stop_profile_goes_over_the_limit_and_back():
    import run_full_songs as songs
    n, msg = 180 * FS, 10.0
    g, eps = songs.start_stop_profile(n, msg, np.random.default_rng(1))
    assert len(g) == n and len(eps) >= 3
    assert g[0] == pytest.approx(msg - songs.START_BELOW_DB)
    for on, off, over in eps:
        assert 0.2 <= over <= 3.0
        mid = int((on + off) / 2 * FS)
        assert g[mid] == pytest.approx(msg + over)
        assert g[int(off * FS) + 5 * FS] == pytest.approx(msg - songs.START_BELOW_DB)
