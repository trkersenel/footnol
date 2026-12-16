"""Geometry-conditioned models of possession directness (Day 7).

Unit of observation: a possession; unit of independence: a match. Every model is OLS, fitted on
training matches (including spline knots and category levels), and compared on validation matches by
out-of-sample R^2 / MSE. Intervals resample whole matches; the per-match cross-products trick makes a
resample a weighted sum, with exactly the resampling sequence of ``team_effects.bootstrap_fit``.

Nothing here identifies a cause: coefficients are associations given the other terms in the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from footnol.analytics import geometry as geo
from footnol.analytics import team_effects as te

REGAIN_REF = "ball_recovery"
THIRD_REF = "defensive"
MIN_CELL = 20                      # matched comparison: possessions of each group per location cell
N_BOOT = te.N_BOOT
SEED = te.BOOT_SEED


@dataclass(frozen=True)
class Spec:
    """Terms of one model. ``categorical``: ((column, reference), ...); ``geometry``: a name from
    :func:`geometry.geometry` or None."""

    team: bool = False
    opponent: bool = False
    context: bool = False
    categorical: tuple = ()
    geometry: str | None = None


def nested_specs(geometry: str = "G") -> dict[str, Spec]:
    """The pre-specified model sequence (docs/DAY7_PLAN.md §4)."""
    typ = (("regain_type", REGAIN_REF),)
    third = (("regain_third", THIRD_REF),)
    return {
        "intercept": Spec(),
        "A": Spec(team=True, opponent=True, context=True),
        "A+T3": Spec(team=True, opponent=True, context=True, categorical=typ + third),
        "B": Spec(geometry=geometry),
        "C": Spec(context=True, geometry=geometry),
        "D": Spec(categorical=typ, geometry=geometry),
        "A+G": Spec(team=True, opponent=True, context=True, geometry=geometry),
        "E": Spec(team=True, opponent=True, context=True, categorical=typ, geometry=geometry),
        "E+third": Spec(team=True, opponent=True, context=True, categorical=typ + third, geometry=geometry),
    }


PAIRS = (("B", "intercept"), ("C", "B"), ("D", "B"), ("A+G", "A"), ("E", "A+G"), ("E+third", "E"),
         ("A+T3", "A"))


class Design:
    """Design matrix of a :class:`Spec`; levels, knots and bins are learned in :meth:`fit` (training)."""

    def __init__(self, spec: Spec, teams: list[str]):
        self.spec, self.teams = spec, list(teams)

    def _categoricals(self):
        terms = [(c, te.REFERENCE_LEVELS[c]) for c in te.CONTEXT_TERMS] if self.spec.context else []
        return terms + list(self.spec.categorical)

    def columns(self) -> list[str]:
        cols = [c for c, _ in self._categoricals()]
        cols += ["team"] if self.spec.team else []
        cols += ["opponent"] if self.spec.opponent else []
        return cols

    def fit(self, train: pd.DataFrame) -> Design:
        self.levels_ = {}
        for c, ref in self._categoricals():
            present = set(pd.unique(train[c]))
            if ref not in present:
                raise ValueError(f"reference {ref!r} of {c} absent from training")
            self.levels_[c] = [v for v in sorted(present, key=str) if v != ref]
        self.geometry_ = geo.geometry(self.spec.geometry).fit(train) if self.spec.geometry else None
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        if df[self.columns()].isna().any().any():
            raise ValueError("missing values in model columns: not imputed")
        cols, names = [np.ones(len(df))], ["intercept"]
        if self.spec.team:
            cols.append(te._effect_code(df["team"], self.teams))
            names += [f"team[{t}]" for t in self.teams[:-1]]
        if self.spec.opponent:
            cols.append(te._effect_code(df["opponent"], self.teams))
            names += [f"opponent[{t}]" for t in self.teams[:-1]]
        for c, ref in self._categoricals():
            v = df[c].to_numpy()
            unseen = set(pd.unique(v)) - set(self.levels_[c]) - {ref}
            if unseen:
                raise ValueError(f"levels of {c} not seen in training: {sorted(map(str, unseen))}")
            if self.levels_[c]:
                cols.append(np.column_stack([v == lv for lv in self.levels_[c]]).astype(float))
            names += [f"{c}[{lv}]" for lv in self.levels_[c]]
        if self.geometry_ is not None:
            G, gn = self.geometry_.transform(df)
            cols.append(G)
            names += gn
        return np.column_stack(cols), names


def _rank_ok(X: np.ndarray) -> bool:
    return int(np.linalg.matrix_rank(X)) == X.shape[1]


def _r2(y, p) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def evaluate(train: pd.DataFrame, held: pd.DataFrame, outcome: str, specs: dict[str, Spec], pairs, teams,
             n_boot: int = N_BOOT, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every spec on ``train``, score on ``held``. Returns (models, pairs): per model train / held R^2,
    held MSE, columns, condition number; per (new, reference) pair the held R^2 gain with a 95% interval
    from resampling held matches (the same resamples for every pair, fitted models held fixed)."""
    for d in (train, held):
        if d[outcome].isna().any():
            raise ValueError(f"missing {outcome}: not imputed")
    if set(train["match_id"]) & set(held["match_id"]):
        raise ValueError("a match is in both the fitting and the scoring set")
    y, yh = train[outcome].to_numpy(float), held[outcome].to_numpy(float)
    m = pd.factorize(held["match_id"], sort=True)[0]
    M = m.max() + 1
    per = {"n": np.bincount(m, minlength=M).astype(float), "sy": np.bincount(m, yh, M), "syy": np.bincount(m, yh ** 2, M)}
    rows, sse = {}, {}
    for name, spec in specs.items():
        d = Design(spec, teams).fit(train)
        Xtr, names = d.transform(train)
        Xho, _ = d.transform(held)
        if not _rank_ok(Xtr):
            raise ValueError(f"{name}: training design is rank deficient")
        absent = ~Xtr.any(axis=0)
        if absent.any():
            raise ValueError(f"{name}: columns empty in training: {[n for n, a in zip(names, absent, strict=True) if a]}")
        beta, *_ = np.linalg.lstsq(Xtr, y, rcond=None)
        ph = Xho @ beta
        sse[name] = np.bincount(m, (yh - ph) ** 2, M)
        sd = Xtr[:, 1:].std(axis=0)
        scaled = np.column_stack([Xtr[:, :1], (Xtr[:, 1:] - Xtr[:, 1:].mean(axis=0)) / np.where(sd > 0, sd, 1)])
        rows[name] = {"columns": len(names), "condition_number": float(np.linalg.cond(Xtr)),
                      "condition_number_standardized": float(np.linalg.cond(scaled)),
                      "r2_train": _r2(y, Xtr @ beta), "r2_held": _r2(yh, ph), "mse_held": float(((yh - ph) ** 2).mean()),
                      "train_possessions": len(train), "held_possessions": len(held), "held_matches": int(M)}
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.choice(M, size=M, replace=True), minlength=M) for _ in range(n_boot)]).astype(float)
    sst = W @ per["syy"] - (W @ per["sy"]) ** 2 / (W @ per["n"])
    out = []
    for new, ref in pairs:
        gain_b = (W @ sse[ref] - W @ sse[new]) / sst
        out.append({"model": new, "reference": ref, "r2_gain_held": rows[new]["r2_held"] - rows[ref]["r2_held"],
                    "lo": float(np.quantile(gain_b, 0.025)), "hi": float(np.quantile(gain_b, 0.975)),
                    "extra_columns": rows[new]["columns"] - rows[ref]["columns"]})
    return pd.DataFrame(rows).T, pd.DataFrame(out)


def fit_bootstrap(df: pd.DataFrame, outcome: str, spec: Spec, teams: list[str], n_boot: int = N_BOOT,
                  seed: int = SEED) -> tuple[pd.Series, pd.DataFrame, int, Design]:
    """Coefficients (and team effects if the spec has teams) on ``df``, with match-bootstrap draws.
    Resamples use ``rng.choice(match_ids)`` exactly as ``team_effects.bootstrap_fit`` does; rank-deficient
    resamples are dropped and counted."""
    if df[outcome].isna().any():
        raise ValueError(f"missing {outcome}: not imputed")
    d = Design(spec, teams).fit(df)
    X, names = d.transform(df)
    if not _rank_ok(X):
        raise ValueError("design is rank deficient on this data")
    y = df[outcome].to_numpy(float)
    m = pd.factorize(df["match_id"], sort=True)[0]
    M, p = m.max() + 1, X.shape[1]
    XtX = np.zeros((M, p, p))
    Xty = np.zeros((M, p))
    for k in range(M):
        r = m == k
        XtX[k] = X[r].T @ X[r]
        Xty[k] = X[r].T @ y[r]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    team_idx = [names.index(f"team[{t}]") for t in teams[:-1]] if spec.team else []

    def with_effects(b):
        if not spec.team:
            return b
        t = b[team_idx]
        return np.concatenate([b, np.append(t, -t.sum())])

    cols = names + ([f"effect[{t}]" for t in teams] if spec.team else [])
    rng = np.random.default_rng(seed)
    ids = np.arange(M)
    draws, deficient = [], 0
    for _ in range(n_boot):
        w = np.bincount(rng.choice(ids, size=M, replace=True), minlength=M).astype(float)
        A = np.tensordot(w, XtX, axes=1)
        if np.linalg.matrix_rank(A, hermitian=True) < p:
            deficient += 1
            continue
        draws.append(with_effects(np.linalg.solve(A, np.tensordot(w, Xty, axes=1))))
    return pd.Series(with_effects(beta), index=cols), pd.DataFrame(draws, columns=cols), deficient, d


def coefficient_table(point: pd.Series, draws: pd.DataFrame, prefixes, level: float = 0.95) -> pd.DataFrame:
    a = (1 - level) / 2
    keep = [c for c in point.index if c.startswith(tuple(prefixes))]
    return pd.DataFrame({"estimate": point[keep], "lo": draws[keep].quantile(a), "hi": draws[keep].quantile(1 - a)})


def team_table(point: pd.Series, draws: pd.DataFrame, teams: list[str], df: pd.DataFrame) -> pd.DataFrame:
    """Team effects with 95% and Bonferroni (all teams) intervals, rank (1 = most direct) with a 95% rank
    interval from the same resamples, possessions and matches per team."""
    eff = [f"effect[{t}]" for t in teams]
    k = len(teams)
    a = 0.05 / (2 * k)
    ranks = (-draws[eff]).rank(axis=1, method="average")
    out = pd.DataFrame({
        "estimate": point[eff].to_numpy(), "lo": draws[eff].quantile(0.025).to_numpy(),
        "hi": draws[eff].quantile(0.975).to_numpy(), "lo_bonferroni": draws[eff].quantile(a).to_numpy(),
        "hi_bonferroni": draws[eff].quantile(1 - a).to_numpy(),
        "rank_lo": ranks.quantile(0.025).to_numpy(), "rank_hi": ranks.quantile(0.975).to_numpy()}, index=teams)
    out["rank"] = (-out["estimate"]).rank(method="min").astype(int)
    out["possessions"] = df.groupby("team").size().reindex(teams).to_numpy()
    out["matches"] = df.groupby("team")["match_id"].nunique().reindex(teams).to_numpy()
    return out


def leave_one_team_out(df: pd.DataFrame, outcome: str, spec: Spec, teams: list[str], prefix: str) -> pd.DataFrame:
    """Coefficients starting with ``prefix`` refitted without each team's matches."""
    rows = []
    for t in teams:
        sub = df[~df["match_id"].isin(df.loc[df["team"] == t, "match_id"].unique())]
        rest = [x for x in teams if x in set(sub["team"])]
        d = Design(spec, rest).fit(sub)
        X, names = d.transform(sub)
        beta, *_ = np.linalg.lstsq(X, sub[outcome].to_numpy(float), rcond=None)
        rows.append({"left_out": t, **{n: b for n, b in zip(names, beta, strict=True) if n.startswith(prefix)}})
    return pd.DataFrame(rows).set_index("left_out")


def matched_difference(df: pd.DataFrame, group: str, level, reference, cell: str, outcome: str,
                       min_n: int = MIN_CELL, n_boot: int = N_BOOT, seed: int = SEED, alpha_bonferroni: float = 0.01) -> dict:
    """Difference in mean ``outcome`` between ``level`` and ``reference`` within location cells.

    Eligible cells: at least ``min_n`` possessions of both groups (fixed on the full sample). The
    matched difference averages the within-cell differences with the level's cell counts as weights (an
    average over the level's own start locations). Possessions outside eligible cells are excluded and
    counted; nothing is extrapolated. Intervals resample matches with the eligible cells fixed; a cell
    that loses either group in a resample is dropped from that resample."""
    sub = df[df[group].isin([level, reference])]
    if sub[[cell, outcome]].isna().any().any():
        raise ValueError("missing cell or outcome: not imputed")
    n = pd.crosstab(sub[cell], sub[group])
    for g in (level, reference):
        if g not in n.columns:
            n[g] = 0
    eligible = n.index[(n[level] >= min_n) & (n[reference] >= min_n)]
    raw = float(sub.loc[sub[group] == level, outcome].mean() - sub.loc[sub[group] == reference, outcome].mean())
    res = {"level": level, "reference": reference, "raw_difference": raw, "cells_eligible": len(eligible),
           "cells_with_level": int((n[level] > 0).sum()), "level_possessions": int(n[level].sum()),
           "level_retained": int(n.loc[eligible, level].sum()), "reference_possessions": int(n[reference].sum()),
           "reference_retained": int(n.loc[eligible, reference].sum()), "min_cell": min_n}
    if len(eligible) == 0:
        return {**res, "matched_difference": np.nan, "lo": np.nan, "hi": np.nan, "lo_bonferroni": np.nan,
                "hi_bonferroni": np.nan}
    e = sub[sub[cell].isin(eligible)]
    mi = pd.factorize(e["match_id"], sort=True)[0]
    ci = pd.Categorical(e[cell], categories=list(eligible)).codes
    M, C = mi.max() + 1, len(eligible)
    arrays = {}
    for g in (level, reference):
        r = (e[group] == g).to_numpy()
        flat = mi[r] * C + ci[r]
        arrays[g] = (np.bincount(flat, e.loc[r, outcome].to_numpy(float), M * C).reshape(M, C),
                     np.bincount(flat, minlength=M * C).reshape(M, C).astype(float))

    def stat(w):
        sL, nL = w @ arrays[level][0], w @ arrays[level][1]
        sR, nR = w @ arrays[reference][0], w @ arrays[reference][1]
        ok = (nL > 0) & (nR > 0)
        if not ok.any():
            return np.nan
        diff = sL[ok] / nL[ok] - sR[ok] / nR[ok]
        return float((nL[ok] * diff).sum() / nL[ok].sum())

    point = stat(np.ones(M))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(np.bincount(rng.choice(M, size=M, replace=True), minlength=M).astype(float))
                      for _ in range(n_boot)])
    boots = boots[~np.isnan(boots)]
    return {**res, "matched_difference": point, "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "lo_bonferroni": float(np.quantile(boots, alpha_bonferroni / 2)),
            "hi_bonferroni": float(np.quantile(boots, 1 - alpha_bonferroni / 2)), "resamples": len(boots)}


def binned_profile(df: pd.DataFrame, x: str, outcome: str, width: float = 5.0, min_n: int = 50,
                   n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Mean outcome by fixed-width bins of ``x`` with 95% match-bootstrap intervals (ratio of sums);
    bins under ``min_n`` possessions get no interval and are flagged."""
    b = geo.x_bin(df[x], width)
    rng = np.random.default_rng(seed)
    rows = []
    for edge in np.unique(b[~np.isnan(b)]):
        g = df[b == edge]
        r = {"bin_left": float(edge), "bin_mid": float(edge + width / 2), "possessions": len(g),
             "matches": g["match_id"].nunique(), "mean": float(g[outcome].mean()), "small": len(g) < min_n}
        if r["small"]:
            r["lo"] = r["hi"] = np.nan
        else:
            s = g.groupby("match_id")[outcome].agg(["sum", "count"])
            draws = rng.integers(0, len(s), size=(n_boot, len(s)))
            v = s["sum"].to_numpy(float)[draws].sum(1) / s["count"].to_numpy(float)[draws].sum(1)
            r["lo"], r["hi"] = float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))
        rows.append(r)
    return pd.DataFrame(rows)


def adopt_interaction(models: pd.DataFrame, pairs: pd.DataFrame, base: str, candidate: str) -> bool:
    """Pre-specified rule (validation only): use ``candidate`` instead of ``base`` if it has the lower
    held-out MSE **and** the 95% interval of its R^2 gain over ``base`` excludes 0."""
    row = pairs[(pairs["model"] == candidate) & (pairs["reference"] == base)]
    if len(row) != 1:
        raise KeyError(f"no ({candidate}, {base}) comparison")
    return bool(models.loc[candidate, "mse_held"] < models.loc[base, "mse_held"] and row["lo"].iloc[0] > 0)
