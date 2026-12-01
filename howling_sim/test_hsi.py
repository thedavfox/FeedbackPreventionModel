"""Tests for the single-instrument POMDP pipeline (HSI dataset, features,
decision clock, closed-loop evaluation and baselines)."""

import numpy as np
import pytest
from scipy.io import wavfile

import howling_sim as hs
import generate_single_instrument_dataset as gen
import hsi_features as feat
import hsi_ground_truth as gt
import hsi_live as live
import hsi_pomdp as pomdp
from build_transition_matrix import to_states
from test_howling_sim import naive_loop

FS = hs.FS


# ------------------------------------------------------------- simulator
def test_simulate_loop_blocks_shorter_than_delay_are_exact():
    rng = np.random.default_rng(0)
    F = rng.standard_normal(60) * np.exp(-np.arange(60) / 15) * 0.2
    v = rng.standard_normal(2000) * 0.1
    g = np.full(2000, 0.8)
    y_ref, u_ref = naive_loop(v, F, g, delay=8, clip=1.0)
    ends = []
    out = hs.simulate_loop(v, F, g, delay=8, clip=1.0, block=3,
                           on_block=lambda e, y, g_arr: ends.append(e))
    np.testing.assert_allclose(out.y, y_ref, atol=1e-10)
    np.testing.assert_allclose(out.u, u_ref, atol=1e-10)
    assert ends[:3] == [3, 6, 9] and ends[-1] == 2000


def test_simulate_loop_rejects_block_longer_than_delay():
    with pytest.raises(ValueError):
        hs.simulate_loop(np.zeros(100), np.ones(4), np.ones(100), delay=8, block=9)


# ------------------------------------------------------------- generator
def test_start_gain_does_not_reveal_msg():
    """The first known-gain reading must not give the room's MSG away:
    start gap below MSG is drawn independently of MSG."""
    rng = np.random.default_rng(1)
    draws = np.array([gen.sample_levels(rng) for _ in range(4000)])
    msg, gap, overshoot = draws.T
    assert msg.min() >= gen.MSG_DB_RANGE[0] and msg.max() <= gen.MSG_DB_RANGE[1]
    assert gap.min() >= gen.START_BELOW_MSG_DB_RANGE[0]
    assert gap.max() <= gen.START_BELOW_MSG_DB_RANGE[1]
    assert gen.START_BELOW_MSG_DB_RANGE[0] > 3.0       # every clip starts 'stable'
    assert np.std(gap) > 1.0
    assert abs(np.corrcoef(msg, gap)[0, 1]) < 0.1
    start_gain = msg - gap
    near = np.abs(start_gain - np.median(start_gain)) < 0.25
    assert np.ptp(msg[near]) > 4.0                      # same start gain, many possible MSGs
    assert overshoot.min() >= gen.END_MARGIN_DB_RANGE[0]


# --------------------------------------------- tiny HSI fixture for live tests
@pytest.fixture
def hsi_clip(tmp_path):
    rng = np.random.default_rng(2)
    (tmp_path / "AIRs").mkdir()
    wavfile.write(tmp_path / "AIRs" / "AIR_001.wav", FS,
                  hs.make_synthetic_air(rng).astype(np.float32))
    t = np.arange(14 * FS) / FS
    src = (0.2 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 2 * t))
           + 0.05 * rng.standard_normal(len(t)))
    src_path = tmp_path / "src.wav"
    wavfile.write(src_path, FS, src.astype(np.float32))
    row = {"clip": "single_00100101", "crop_start_s": "1.00", "delay_ms": "25.00",
           "msg_db": "10.00", "start_gain_db": "4.0", "end_gain_db": "11.5",
           "ramp_start_s": "4.00", "ramp_len_s": "2.00", "status": "ok"}
    return row, tmp_path, str(src_path)


def test_never_cut_reproduces_open_loop_audio(hsi_clip):
    row, root, src = hsi_clip
    res = live.simulate_closed_loop(row, root, src, pomdp.NeverCutPolicy())
    delay = int(round(25e-3 * FS))
    F, _ = hs.normalise_air_to_msg(live.load_raw_air(root, 1), delay, FS, 10.0)
    v = live.reconstruct_v(row, src, 1, 1, 1)
    g = hs.db2lin(gt.gain_curve(row))
    ref = hs.simulate_loop(v, F, g, delay, clip=1.0)
    np.testing.assert_allclose(res["y"], ref.y, atol=1e-9)
    assert not res["actions"].any()
    assert res["howled"]


# ------------------------------------------------------------- decision clock
def test_transition_counts_are_per_decision_step(hsi_clip):
    import build_transition_matrix_single as btm
    row, _, _ = hsi_clip
    counts = btm.transition_counts([row])
    assert counts.sum() == len(gt.decision_states(row)) - 1


def test_hop_is_shorter_than_every_mixer_delay():
    assert feat.HOP_N <= int(round(gen.DELAY_MS_RANGE[0] * FS / 1000))




def test_live_observations_equal_offline_features_on_same_clock(hsi_clip):
    row, root, src = hsi_clip
    res = live.simulate_closed_loop(row, root, src, pomdp.NeverCutPolicy())
    n = len(res["y"])
    ends = feat.decision_ends(n)
    np.testing.assert_allclose(res["times"], ends / FS)
    np.testing.assert_allclose(np.diff(ends), feat.HOP_N)
    np.testing.assert_allclose(res["obs"], feat.extract_features(res["y"]), atol=1e-9)
    assert res["obs"].shape[1] == len(feat.FEATURE_NAMES)


def test_ground_truth_labels_use_the_decision_clock(hsi_clip):
    row, _, _ = hsi_clip
    n = int(round(gen.CLIP_S * FS))
    idx = np.minimum(feat.decision_ends(n), n - 1)
    np.testing.assert_array_equal(gt.decision_states(row), to_states(gt.margin_curve(row)[idx]))


# --------------------------------------------------------- howl features
def _sine(f, seconds=2.0, amp=0.1, growth_db_s=0.0, noise=1e-3, seed=0):
    t = np.arange(int(seconds * FS)) / FS
    env = amp * 10 ** (growth_db_s * (t - t[-1]) / 20)
    return env * np.sin(2 * np.pi * f * t) + noise * np.random.default_rng(seed).standard_normal(len(t))


def _noise(seconds=2.0, seed=1):
    return 0.05 * np.random.default_rng(seed).standard_normal(int(seconds * FS))


def _last(y, name):
    return feat.extract_features(y)[-1, feat.FEATURE_NAMES.index(name)]


def test_papr_high_for_tone_low_for_noise():
    assert _last(_sine(1000), "papr") > 25
    assert _last(_noise(), "papr") < 12


def test_phpr_high_for_pure_tone_low_for_harmonic_note():
    t = np.arange(2 * FS) / FS
    saw = sum(np.sin(2 * np.pi * 300 * m * t) / m for m in range(1, 12)) * 0.05
    assert _last(_sine(1000), "phpr") > 30
    assert _last(saw, "phpr") < 10


def test_pnpr_high_for_tone_low_for_narrowband_noise():
    from scipy.signal import butter, sosfilt
    sos = butter(6, [900, 1100], btype="band", fs=FS, output="sos")
    band = sosfilt(sos, _noise())
    assert _last(_sine(1000), "pnpr") > 25
    assert _last(band, "pnpr") < 12


def test_ipmp_one_for_steady_tone_low_for_noise():
    assert _last(_sine(1000), "ipmp") == pytest.approx(1.0)
    assert _last(_noise(), "ipmp") < 0.4


def test_slope_and_imsd_track_exponential_growth():
    y = _sine(1500, growth_db_s=30.0, amp=0.5)
    assert _last(y, "slope") == pytest.approx(30.0, rel=0.1)
    assert _last(y, "imsd") < 0.1
    assert _last(_noise(), "imsd") > 0.5


def test_features_are_causal():
    y = _sine(1000, growth_db_s=20.0)
    a = feat.extract_features(y)
    y2 = y.copy()
    y2[-3000:] = 0.0                          # change the future only
    b = feat.extract_features(y2)
    k = np.searchsorted(feat.decision_ends(len(y)), len(y) - 3000, side="right")
    np.testing.assert_allclose(a[:k], b[:k])


# ------------------------------------------------------- observation model
def test_naive_bayes_observation_model_ranks_states():
    rng = np.random.default_rng(4)
    by_state = [rng.normal(m, 1.0, (2000, 2)) for m in (0.0, 2.0, 4.0, 6.0)]
    obs = pomdp.NaiveBayesObs.fit(by_state, feature_names=["a", "b"], n_bins=10)
    for s, m in enumerate((0.0, 2.0, 4.0, 6.0)):
        assert np.argmax(obs.log_lik(np.array([m, m]))) == s
    assert np.all(np.isfinite(obs.log_probs))           # smoothing: no log(0)


def test_naive_bayes_round_trips_through_npz(tmp_path):
    rng = np.random.default_rng(5)
    obs = pomdp.NaiveBayesObs.fit([rng.normal(m, 1, (300, 3)) for m in range(4)],
                                  feature_names=list("abc"))
    obs.save(tmp_path / "o.npz", hop_ms=feat.HOP_MS)
    back = pomdp.NaiveBayesObs.load(tmp_path / "o.npz")
    x = rng.normal(1, 1, 3)
    np.testing.assert_allclose(back.log_lik(x), obs.log_lik(x))


def _toy_qmdp(tau, refractory_s=0.0):
    rng = np.random.default_rng(6)
    obs = pomdp.NaiveBayesObs.fit([rng.normal(m, 1, (500, len(feat.FEATURE_NAMES)))
                                   for m in range(4)], feature_names=feat.FEATURE_NAMES)
    d = 1e-3      # slow drift, like the real ramp: a cut buys many safe steps
    P = pomdp.build_transition_models(np.array([[1 - d, d, 0, 0], [0, 1 - d, d, 0],
                                                [0, 0, 1 - d, d], [0, 0, 0, 1.]]))
    return pomdp.QMDPPolicy(pomdp.value_iteration(P), P, obs, tau=tau,
                            refractory_s=refractory_s), P


def test_tau_zero_ignores_observations():
    pol, P = _toy_qmdp(tau=0.0)
    pol.reset()
    b = np.array([1.0, 0, 0, 0])
    for t in range(4):
        prev = pol.last_action
        pol.decide(t * feat.HOP_MS / 1000, np.full(len(feat.FEATURE_NAMES), 50.0))
        b = b @ P[prev] if t else b
        np.testing.assert_allclose(pol.belief, b, atol=1e-12)


def test_refractory_blocks_back_to_back_cuts():
    pol, _ = _toy_qmdp(tau=1.0, refractory_s=0.5)
    pol.reset()
    howl = np.full(len(feat.FEATURE_NAMES), 3.0)
    acts = [pol.decide(k * feat.HOP_MS / 1000, howl) for k in range(80)]
    cut_t = np.nonzero(acts)[0] * feat.HOP_MS / 1000
    assert len(cut_t) >= 2
    assert np.diff(cut_t).min() >= 0.5 - 1e-9


def test_rule_detector_needs_every_threshold():
    names = feat.FEATURE_NAMES
    rule = pomdp.ThresholdRulePolicy({"papr": 20, "ipmp": 0.5}, refractory_s=0.0)
    o = np.zeros(len(names))
    o[names.index("papr")], o[names.index("ipmp")] = 25, 0.4
    assert rule.decide(0.0, o) == pomdp.KEEP
    o[names.index("ipmp")] = 0.6
    assert rule.decide(0.0, o) == pomdp.CUT


def test_value_iteration_horizon_is_seconds_not_steps():
    assert pomdp.GAMMA == pytest.approx(1 - feat.HOP_MS / 1000 / pomdp.HORIZON_S)


# ------------------------------------------------------------- reward / scoring
class _CutAtFirstStep:
    needs_audio = False

    def reset(self):
        self.done = False

    def decide(self, t, obs):
        if self.done:
            return pomdp.KEEP
        self.done = True
        return pomdp.CUT


def test_reward_charges_howling_per_second(hsi_clip):
    row, _, _ = hsi_clip
    never = live.simulate_no_audio(row, pomdp.NeverCutPolicy())
    n_howl = int(np.sum(gt.decision_states(row) == pomdp.HOWLING))
    dt = feat.HOP_MS / 1000
    assert never["reward"] == pytest.approx(-pomdp.HOWL_PENALTY_PER_S * dt * n_howl)
    assert never["false_cuts"] == 0


def test_reward_charges_cuts_for_as_long_as_they_last(hsi_clip):
    row, _, _ = hsi_clip
    res = live.simulate_no_audio(row, _CutAtFirstStep())
    n_steps = len(gt.decision_states(row))
    dt = feat.HOP_MS / 1000
    assert not res["howled"]                         # 4 dB beats the 1.5 dB overshoot
    assert res["reward"] == pytest.approx(
        -pomdp.CUT_COST_PER_DB_S * pomdp.CUT_STEP_DB * dt * n_steps)
    assert res["false_cuts"] == 1                    # cut while 'stable'


def test_no_audio_evaluation_matches_closed_loop(hsi_clip):
    row, root, src = hsi_clip
    a = live.simulate_closed_loop(row, root, src, _CutAtFirstStep())
    b = live.simulate_no_audio(row, _CutAtFirstStep())
    for k in ("howled", "lead_time", "gain_lost_db", "n_cuts", "reward", "false_cuts"):
        assert a[k] == pytest.approx(b[k]), k
