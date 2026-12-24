"""LinUCB contextual bandit for personalised wellness tips (numpy, from scratch).

Algorithm
---------
Linear Stochastic Bandit with Upper-Confidence-Bound action selection (Li et al.,
*"A Contextual-Bandit Approach to Personalized News Article Recommendation"*, 2010),
**disjoint** variant: one ridge regression per arm.

    theta_a = (A_a + λI)^-1 b_a
    p_a     = xᵀθ_a + α · sqrt(xᵀ (A_a + λI)^-1 x)      # UCB
    a*      = argmax_a p_a                               # pick
    A_a     += x xᵀ ,  b_a += r x                        # update with reward r

``x`` is the fatigue context, ``r`` in [0, 1] is how much the tip helped.  The
exploration bonus shrinks as an arm is used, so the policy starts exploratory and
settles on what actually works for *this* user — measured below as cumulative
regret that flattens out (sub-linear), which is the theoretical signature of LinUCB.

No RL library is used: just ``numpy`` matrix algebra (~8×8 systems).

    python src/recommendations.py --rounds 3000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, SETTINGS, get_logger  # noqa: E402

log = get_logger("aura.recommend")

CONTEXT_FEATURES = (
    "bias",
    "risk",
    "perclos",
    "blink_rate",
    "eye_openness",
    "pitch",
    "tod_sin",
    "session_length",
)


# --------------------------------------------------------------------------- #
# Action space
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Tip:
    """A wellness intervention the bandit can choose."""

    tip_id: str
    title: str
    text: str
    category: str
    duration_s: int
    #: coefficients of the (hidden) ground-truth affinity used by the simulated
    #: reward model — only used for *offline* evaluation, never at decision time.
    affinity: tuple[float, ...] = (0.0,) * len(CONTEXT_FEATURES)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("affinity", None)
        return d


TIP_POOL: tuple[Tip, ...] = (
    Tip(
        "break_20_20_20",
        "20-20-20 screen break",
        "Look at something 20 feet (6 m) away for 20 seconds, then blink slowly 10 times.",
        "eyes",
        25,
        (0.20, 1.15, 1.10, 0.55, 0.35, 0.10, 0.10, 0.20),
    ),
    Tip(
        "hydrate",
        "Drink 300 ml of water",
        "Mild dehydration alone measurably degrades vigilance; a glass of water is cheap and fast.",
        "body",
        60,
        (0.30, 0.55, 0.20, 0.15, 0.10, 0.35, 0.05, 0.55),
    ),
    Tip(
        "stretch",
        "Neck & shoulder stretch",
        "Roll shoulders back 10 times, then tilt each ear toward the shoulder for 20 s.",
        "body",
        45,
        (0.25, 0.60, 0.25, 0.20, 0.30, 0.95, 0.15, 0.45),
    ),
    Tip(
        "walk",
        "2-minute walk",
        "Stand up and walk a short loop — the fastest way to clear adenosine build-up at the desk.",
        "arousal",
        120,
        (0.35, 1.05, 0.90, 0.60, 0.55, 0.30, 0.25, 0.95),
    ),
    Tip(
        "cool_water",
        "Splash cool water on your face",
        "Cold water on the face triggers the diving reflex and briefly raises heart rate and alertness.",
        "arousal",
        40,
        (0.30, 0.95, 1.00, 0.45, 0.30, 0.15, 0.65, 0.35),
    ),
    Tip(
        "ventilate",
        "Get fresh air / raise O₂",
        "Open a window or step outside for 60 s — stuffy rooms (high CO₂) are a classic drowsiness cause.",
        "environment",
        70,
        (0.30, 0.75, 0.55, 0.35, 0.20, 0.25, -0.15, 0.75),
    ),
    Tip(
        "caffeine",
        "Caffeine, timed right",
        "A coffee now needs ~20 min to peak; pair it with a 15-20 min power nap for a 'nappuccino'.",
        "chemistry",
        30,
        (0.35, 0.85, 0.70, 0.40, 0.25, 0.10, -0.85, 0.85),
    ),
    Tip(
        "posture",
        "Reset posture & eye level",
        "Sit back, screen top at eye level, feet flat — upright posture keeps the head from drooping.",
        "ergonomics",
        30,
        (0.20, 0.35, 0.20, 0.30, 0.85, 1.25, 0.15, 0.30),
    ),
)


def tip_pool() -> tuple[Tip, ...]:
    return TIP_POOL


def tip_by_id(tip_id: str) -> Tip | None:
    return next((t for t in TIP_POOL if t.tip_id == tip_id), None)


# --------------------------------------------------------------------------- #
# Context encoding
# --------------------------------------------------------------------------- #
def encode_context(
    *,
    risk: float = 0.0,
    perclos: float = 0.0,
    blink_rate: float = 12.0,
    eye_openness: float = 1.0,
    pitch: float = 0.0,
    time_of_day: float | None = None,
    session_length_min: float = 0.0,
) -> np.ndarray:
    """Dict-ish signals -> the fixed-length numeric context vector.

    Every component is squashed to roughly [0, 1] so one α means one thing for all
    arms.  ``time_of_day`` enters as a sine so 23:00 and 01:00 are neighbours.
    """
    hour = time.localtime().tm_hour + time.localtime().tm_min / 60.0 if time_of_day is None else float(time_of_day)
    c = np.zeros(len(CONTEXT_FEATURES), dtype=float)
    c[CONTEXT_FEATURES.index("bias")] = 1.0
    c[CONTEXT_FEATURES.index("risk")] = float(np.clip(risk, 0.0, 1.0))
    c[CONTEXT_FEATURES.index("perclos")] = float(np.clip(perclos, 0.0, 1.0))
    c[CONTEXT_FEATURES.index("blink_rate")] = float(np.clip(1.0 - blink_rate / 25.0, 0.0, 1.0))
    c[CONTEXT_FEATURES.index("eye_openness")] = float(np.clip(eye_openness, 0.0, 1.5)) / 1.5
    c[CONTEXT_FEATURES.index("pitch")] = float(np.clip((pitch + 15.0) / 45.0, 0.0, 1.0))
    c[CONTEXT_FEATURES.index("tod_sin")] = math.sin(2 * math.pi * (hour / 24.0))
    c[CONTEXT_FEATURES.index("session_length")] = float(np.clip(session_length_min / 90.0, 0.0, 1.0))
    return c


def context_from_detector_features(
    features: dict[str, Any], *, risk: float = 0.0, time_of_day: float | None = None, session_length_min: float = 0.0
) -> np.ndarray:
    """Adapt the detector's feature dict to :func:`encode_context`."""

    def g(k: str, d: float = 0.0) -> float:
        v = features.get(k, d)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return d
        return d if math.isnan(v) else v

    return encode_context(
        risk=risk,
        perclos=g("perclos"),
        blink_rate=g("blink_rate", 12.0),
        eye_openness=g("ear", 1.0),
        pitch=g("pitch"),
        time_of_day=time_of_day,
        session_length_min=session_length_min,
    )


# --------------------------------------------------------------------------- #
# LinUCB
# --------------------------------------------------------------------------- #
@dataclass
class Recommendation:
    """Result of one bandit query."""

    tip_id: str
    title: str
    text: str
    arm: int
    score: float
    confidence: float
    expected_reward: float
    uncertainty: float
    ranking: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tip(self) -> Tip | None:
        return tip_by_id(self.tip_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tip_id": self.tip_id,
            "title": self.title,
            "text": self.text,
            "arm": self.arm,
            "score": round(self.score, 4),
            "confidence": round(self.confidence, 4),
            "expected_reward": round(self.expected_reward, 4),
            "uncertainty": round(self.uncertainty, 4),
            "ranking": self.ranking,
        }


class LinUCB:
    """Disjoint LinUCB over :data:`TIP_POOL`."""

    def __init__(
        self,
        n_arms: int | None = None,
        *,
        dim: int | None = None,
        alpha: float | None = None,
        ridge: float = 1.0,
        rounds: int = 0,
        seed: int | None = None,
        state_path: str | Path | None = None,
        autosave: bool = False,
    ) -> None:
        self.n_arms = n_arms or len(TIP_POOL)
        self.dim = dim or len(CONTEXT_FEATURES)
        self.alpha = SETTINGS.linucb_alpha if alpha is None else alpha
        self.ridge = ridge
        self.state_path = Path(state_path or SETTINGS.bandit_state_path)
        self.autosave = autosave
        self.rng = np.random.default_rng(SETTINGS.seed if seed is None else seed)
        self.A = [np.eye(self.dim) for _ in range(self.n_arms)]          # += x xᵀ (prior is the ridge)
        self.b = [np.zeros(self.dim) for _ in range(self.n_arms)]
        self.Ainv = [np.eye(self.dim) for _ in range(self.n_arms)]
        self.counts = np.zeros(self.n_arms, dtype=float)
        self.rewards = np.zeros(self.n_arms, dtype=float)
        self.total_rounds = 0
        self.cumulative_regret = 0.0
        self.regret_curve: list[float] = []
        if rounds > 0:
            self.warm_start(rounds, seed=self.rng.integers(1 << 30))

    # -- math -------------------------------------------------------------- #
    def _theta(self, a: int) -> np.ndarray:
        return self.Ainv[a] @ self.b[a]

    def scores(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ucb, mean, uncertainty)`` per arm for context ``x``."""
        x = np.asarray(x, dtype=float).reshape(self.dim)
        mean = np.array([float(x @ self._theta(a)) for a in range(self.n_arms)])
        unc = np.array([self.alpha * math.sqrt(max(float(x @ self.Ainv[a] @ x), 1e-12)) for a in range(self.n_arms)])
        return mean + unc, mean, unc

    # -- policy ------------------------------------------------------------ #
    def recommend(self, context: dict[str, Any] | Sequence[float] | None = None, *, top_k: int = 3) -> Recommendation:
        """Pick the best tip for this context (pure exploit-UCB, no update).

        ``context`` may be a :func:`encode_context` vector or a detector feature dict
        (``{"risk":..,"perclos":..,"blink_rate":..,"pitch":..,"ear":..,
        "time_of_day":..,"session_length_min":..}``).
        """
        x = self._as_vector(context)
        ucb, mean, unc = self.scores(x)
        arm = int(np.argmax(ucb))
        order = np.argsort(-ucb)[: max(1, top_k)]
        ranking = [
            {
                "tip_id": TIP_POOL[i].tip_id,
                "title": TIP_POOL[i].title,
                "score": round(float(ucb[i]), 4),
                "expected_reward": round(float(mean[i]), 4),
                "uncertainty": round(float(unc[i]), 4),
                "pulls": int(self.counts[i]),
            }
            for i in order
        ]
        tip = TIP_POOL[arm]
        # confidence: 1 - normalised uncertainty, blended with how often we have tried it
        conf = float(np.clip(1.0 - unc[arm] / (np.nanmax(unc) + 1e-9), 0.0, 1.0))
        seen = float(min(1.0, self.counts[arm] / 12.0))
        return Recommendation(
            tip_id=tip.tip_id,
            title=tip.title,
            text=tip.text,
            arm=arm,
            score=float(ucb[arm]),
            confidence=round(0.65 * conf + 0.35 * seen, 4),
            expected_reward=float(mean[arm]),
            uncertainty=float(unc[arm]),
            ranking=ranking,
        )

    def choose(self, x: np.ndarray) -> int:
        return int(np.argmax(self.scores(x)[0]))

    def update(self, arm: int, reward: float, x: np.ndarray | None = None, context: Any = None) -> None:
        """Ridge update with the observed reward."""
        x = np.asarray(x if x is not None else self._as_vector(context), dtype=float).reshape(self.dim)
        r = float(np.clip(reward, 0.0, 1.0))
        self.A[arm] = self.A[arm] + np.outer(x, x)
        self.b[arm] = self.b[arm] + r * x
        # Sherman-Morrison would be cheaper; at dim=8 a direct inverse is fine.
        try:
            self.Ainv[arm] = np.linalg.inv(self.A[arm])
        except np.linalg.LinAlgError:  # pragma: no cover
            self.Ainv[arm] = np.linalg.pinv(self.A[arm])
        self.counts[arm] += 1.0
        self.rewards[arm] += r
        self.total_rounds += 1
        if self.autosave and self.total_rounds % 25 == 0:
            self.save()

    # -- simulated training ------------------------------------------------ #
    def warm_start(self, rounds: int = 1000, *, seed: int | None = None) -> dict[str, float]:
        """Run online learning against the simulated reward model.

        The environment's "true" affinity is ``sigmoid(tip.affinity · x)``, so regret
        is measurable; a production deployment replaces this with real feedback via
        :meth:`report_feedback` (implicit: did risk fall after the tip?).
        """
        rng = np.random.default_rng(SETTINGS.seed if seed is None else seed)
        truth = np.array([t.affinity for t in TIP_POOL], dtype=float)
        total_regret = 0.0
        regret_at: list[float] = []
        for step in range(rounds):
            hour = float(rng.uniform(6, 24))
            x = encode_context(
                risk=float(np.clip(rng.beta(2.2, 2.2), 0, 1)),
                perclos=float(np.clip(rng.beta(1.8, 3.2), 0, 1)),
                blink_rate=float(rng.uniform(2, 26)),
                eye_openness=float(np.clip(rng.normal(1.0, 0.25), 0.1, 1.5)),
                pitch=float(rng.normal(8, 10)),
                time_of_day=hour,
                session_length_min=float(rng.uniform(0, 120)),
            )
            expected = 1.0 / (1.0 + np.exp(-truth @ x))
            best = float(expected.max())
            arm = self.choose(x)
            p = float(np.clip(expected[arm] + rng.normal(0, 0.05), 0.0, 1.0))
            self.update(arm, p, x=x)
            total_regret += best - expected[arm]
            regret_at.append(total_regret)
            if step % 25 == 0 or step == rounds - 1:
                self.regret_curve.append(round(total_regret, 3))
        self.cumulative_regret += total_regret
        return self._regret_of(regret_at, rounds)

    def _regret_of(self, cumulative: list[float], rounds: int) -> dict[str, float]:
        """Regret summary for one training run, from its cumulative-regret trace."""
        inc = np.diff(np.array([0.0] + list(cumulative), dtype=float)) if len(cumulative) > 1 else np.array([0.0])
        k = max(1, len(inc) // 10)
        early = float(inc[:k].mean())
        late = float(inc[-k:].mean())
        return {
            "rounds": int(rounds),
            "cumulative_regret": round(float(inc.sum()), 3),
            "mean_regret": round(float(inc.mean()), 5),
            "regret_per_round_first_decile": round(early, 5),
            "regret_per_round_last_decile": round(late, 5),
            "decreasing": bool(late < early),
        }

    def regret_stats(self, rounds: int | None = None) -> dict[str, float]:
        n = rounds or max(1, self.total_rounds)
        curve = self.regret_curve or [0.0]
        inc = np.diff(np.array([0.0] + list(curve), dtype=float)) if len(curve) > 1 else np.array([0.0])
        k = max(1, len(inc) // 10)
        return {
            "rounds": int(n),
            "cumulative_regret": round(float(self.cumulative_regret), 3),
            "mean_regret": round(float(self.cumulative_regret / n), 5),
            "regret_per_round_first_decile": round(float(inc[:k].mean()), 5),
            "regret_per_round_last_decile": round(float(inc[-k:].mean()), 5),
            "decreasing": bool(inc[-k:].mean() < inc[:k].mean()),
        }

    # -- production feedback ----------------------------------------------- #
    def report_feedback(
        self,
        arm: int,
        *,
        risk_before: float,
        risk_after: float,
        acknowledged: bool | None = None,
        x: np.ndarray | None = None,
        context: Any = None,
    ) -> float:
        """Turn a real interaction into a reward in [0, 1].

        reward = 0.6 * normalised risk drop + 0.25 * acknowledged + 0.15 * (band improved)
        This is the stub a live deployment wires to: the API calls it when a user
        clicks "that helped" (or automatically ~4 minutes after a tip is shown).
        """
        drop = float(np.clip((risk_before - risk_after) / max(risk_before, 1e-3), 0.0, 1.0))
        ack = 1.0 if acknowledged else (0.4 if acknowledged is None else 0.0)
        reward = float(np.clip(0.6 * drop + 0.25 * ack + 0.15 * (1.0 if risk_after < 0.5 else 0.0), 0.0, 1.0))
        self.update(int(arm), reward, x=x, context=context)
        return reward

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": "linucb-disjoint",
            "dim": self.dim,
            "n_arms": self.n_arms,
            "alpha": self.alpha,
            "ridge": self.ridge,
            "total_rounds": self.total_rounds,
            "cumulative_regret": self.cumulative_regret,
            "counts": self.counts.tolist(),
            "mean_reward": (self.rewards / np.maximum(self.counts, 1)).tolist(),
            "A": [a.tolist() for a in self.A],
            "b": [b.tolist() for b in self.b],
            "arms": [t.tip_id for t in TIP_POOL],
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path.write_text(json.dumps(payload))
        return path

    @classmethod
    def load(cls, path: str | Path | None = None, *, rounds: int = 0) -> "LinUCB":
        path = Path(path or SETTINGS.bandit_state_path)
        bandit = cls(rounds=rounds)
        if not path.exists():
            if rounds > 0:
                # Persist the warm start. Two reasons: the next process boots in ~0 s
                # instead of re-running `rounds` simulated updates, and the API, the
                # dashboard and the notebook then all describe *one* policy instead of
                # three policies learned from three different random seeds.
                try:
                    bandit.save(path)
                    log.info("warm-started bandit (%d rounds) and persisted to %s", rounds, path.name)
                except OSError as exc:
                    log.warning("could not persist bandit state: %s", exc)
            return bandit
        try:
            data = json.loads(path.read_text())
        except Exception as exc:  # pragma: no cover
            log.warning("bandit state unreadable (%s); starting fresh", exc)
            return bandit
        if data.get("dim") != bandit.dim or len(data.get("A", [])) != bandit.n_arms:
            log.warning("bandit state shape mismatch; starting fresh")
            return bandit
        bandit.A = [np.array(a, dtype=float) for a in data["A"]]
        bandit.b = [np.array(b, dtype=float) for b in data["b"]]
        bandit.Ainv = [np.linalg.pinv(a) for a in bandit.A]
        bandit.counts = np.array(data.get("counts", [0] * bandit.n_arms), dtype=float)
        bandit.rewards = np.array(data.get("mean_reward", [0] * bandit.n_arms), dtype=float) * np.maximum(bandit.counts, 1)
        bandit.total_rounds = int(data.get("total_rounds", 0))
        bandit.cumulative_regret = float(data.get("cumulative_regret", 0.0))
        log.info("restored bandit state from %s (%d rounds)", path.name, bandit.total_rounds)
        return bandit

    # -- introspection ----------------------------------------------------- #
    def policy_table(self) -> list[dict[str, Any]]:
        mean_reward = self.rewards / np.maximum(self.counts, 1)
        return [
            {
                "arm": i,
                "tip_id": TIP_POOL[i].tip_id,
                "title": TIP_POOL[i].title,
                "pulls": int(self.counts[i]),
                "share": round(float(self.counts[i] / max(1.0, self.counts.sum())), 4),
                "mean_reward": round(float(mean_reward[i]), 4),
            }
            for i in range(self.n_arms)
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "algorithm": "LinUCB (disjoint ridge, numpy)",
            "dim": self.dim,
            "n_arms": self.n_arms,
            "alpha": self.alpha,
            "total_rounds": self.total_rounds,
            "cumulative_regret": round(float(self.cumulative_regret), 3),
            "arms": self.policy_table(),
            "context_features": list(CONTEXT_FEATURES),
        }

    def _as_vector(self, context: Any) -> np.ndarray:
        if context is None:
            return encode_context()
        if isinstance(context, dict):
            if "perclos" in context or "ear" in context or "blink_rate" in context:
                return context_from_detector_features(
                    context,
                    risk=float(context.get("risk", context.get("risk_score", 0.0)) or 0.0),
                    time_of_day=context.get("time_of_day"),
                    session_length_min=float(context.get("session_length_min", context.get("session_length", 0.0)) or 0.0),
                )
            return encode_context(
                risk=float(context.get("risk", 0.0)),
                perclos=float(context.get("perclos", 0.0)),
                blink_rate=float(context.get("blink_rate", 12.0)),
                eye_openness=float(context.get("eye_openness", 1.0)),
                pitch=float(context.get("pitch", 0.0)),
                time_of_day=context.get("time_of_day"),
                session_length_min=float(context.get("session_length_min", 0.0)),
            )
        arr = np.asarray(context, dtype=float).reshape(-1)
        if arr.size != self.dim:
            raise ValueError(f"context must have {self.dim} components, got {arr.size}")
        return arr


# --------------------------------------------------------------------------- #
# CLI demo
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LinUCB wellness-tip bandit demo")
    ap.add_argument("--rounds", type=int, default=SETTINGS.bandit_rounds)
    ap.add_argument("--alpha", type=float, default=SETTINGS.linucb_alpha)
    ap.add_argument("--save", action="store_true", help="persist the learned state to models/linucb_state.json")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    bandit = LinUCB(alpha=args.alpha)
    stats = bandit.warm_start(args.rounds)
    print(f"warm-started LinUCB on {args.rounds} simulated rounds in {time.perf_counter() - t0:.2f}s")
    print(
        f"cumulative regret {stats['cumulative_regret']:.1f}  "
        f"({stats['regret_per_round_first_decile']:.4f}/round early -> "
        f"{stats['regret_per_round_last_decile']:.4f}/round late, decreasing={stats['decreasing']})"
    )
    print("\npolicy learned:")
    for row in bandit.policy_table():
        bar = "#" * int(row["share"] * 60)
        print(f"  {row['tip_id']:15s} pulls={row['pulls']:5d} share={row['share']*100:5.1f}% r={row['mean_reward']:.3f} {bar}")

    print("\nexample queries:")
    for tag, ctx in {
        "wide awake, mid-morning": {"risk": 0.1, "perclos": 0.02, "blink_rate": 22, "ear": 1.0, "pitch": 2, "time_of_day": 10},
        "eyes closing, late night": {"risk": 0.9, "perclos": 0.55, "blink_rate": 4, "ear": 0.45, "pitch": 22, "time_of_day": 23.5},
        "long session, slouching": {"risk": 0.6, "perclos": 0.3, "blink_rate": 9, "ear": 0.7, "pitch": 16, "time_of_day": 15, "session_length_min": 110},
    }.items():
        rec = bandit.recommend(ctx)
        print(f"  [{tag}]")
        print(f"     -> {rec.title} ({rec.tip_id})  conf={rec.confidence:.2f} E[r]={rec.expected_reward:.3f} unc={rec.uncertainty:.3f}")
        print(f"        {rec.text}")
    if args.save:
        print("\nstate ->", bandit.save())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
