"""Tests for the thermometer: do the chances on the pick sheet come true?

The audit is tested on small simulated leagues whose truth is known. In the *calm*
league the prices, the scores and the model all come from the same goal rates, so
every chance is honest and the thermometer must say so. In the *skewed* league the
scores come from rates 30% above what the market believes, so the over/under markets
are mispriced and the thermometer must find them.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src import logging_config
from src import reliability as rel
from src.backtest import batch_start, cluster_bootstrap
from src.implied import Anchor
from src.labels import describe_selection
from src.markets import market_set, score_matrices
from src.odds_history import KEY, MARKETS, price_column
from src.picks import PickConfig, choose_picks, selection_table
from src.reliability import (
    ABOUT_RIGHT,
    FAMILY_NAMES,
    GAP_COLUMNS,
    LIMIT_COLUMNS,
    OPINION_COLUMNS,
    OVERRATED,
    PICK_COLUMNS,
    PRICE_COLUMNS,
    TOO_FEW,
    UNCLEAR,
    UNDERRATED,
    Replay,
    Thermometer,
    _reading,
    anchor_history,
    band_index,
    band_label,
    estimate_rho,
    format_thermometer,
    gap_table,
    main,
    opinion_table,
    price_check,
    replay_history,
    run_thermometer,
    save_thermometer,
    verdict,
)
from src.stretch import walk_forward_rates

RHO = -0.06
FRIDAY = pd.Timestamp("2024-01-05")


def friday(week: int) -> pd.Timestamp:
    """The Friday ``week`` weeks after the first one."""
    return FRIDAY + pd.Timedelta(7 * week, unit="D")


GRID = 10  # the score grid holds 0 to 10 goals a side
N_SELECTIONS = len(market_set().catalog)  # 208 selections in 55 markets

#: The settings every full run of the audit uses on the small leagues below.
SETTINGS: dict[str, Any] = {
    "rho": RHO,
    "model_first_season": 2022,
    "min_calibration_matches": 200,
    "test_from_season": 2024,
    "n_resamples": 300,
    "min_group": 60,
}


@pytest.fixture
def isolated_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    root = logging.getLogger()
    original_level, original_hook = root.level, sys.excepthook
    monkeypatch.setattr(logging_config, "LOG_DIR", tmp_path / "logs")
    yield
    logging_config._remove_engine_handlers(root)
    root.setLevel(original_level)
    sys.excepthook = original_hook


# --------------------------------------------------------------------------- #
# Leagues to test on
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class League:
    """Simulated matches, their prices, the model's predictions and the true rates."""

    enriched: pd.DataFrame
    oof: pd.DataFrame
    lam: np.ndarray
    mu: np.ndarray

    @property
    def results(self) -> pd.DataFrame:
        return self.enriched[["match_id", "home_goals", "away_goals"]]


def _outcome_chances(
    lam: np.ndarray, mu: np.ndarray, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """1X2 and over/under 2.5 chances (columns in the order of ``MARKETS``)."""
    boards = score_matrices(lam, mu, rho, GRID)
    boards = boards / boards.sum(axis=(1, 2), keepdims=True)
    home, away = np.indices((GRID + 1, GRID + 1))
    p_home = (boards * (home > away)).sum(axis=(1, 2))
    p_draw = (boards * (home == away)).sum(axis=(1, 2))
    p_away = (boards * (home < away)).sum(axis=(1, 2))
    p_over = (boards * (home + away >= 3)).sum(axis=(1, 2))
    return (
        np.column_stack([p_home, p_draw, p_away]),
        np.column_stack([p_over, 1.0 - p_over]),
    )


def make_league(
    seasons: tuple[int, ...] = (2021, 2022, 2023, 2024),
    per_season: int = 250,
    *,
    seed: int = 0,
    rho: float = RHO,
    spread: float = 0.30,
    goal_boost: float = 1.0,
    market_noise: float = 0.0,
    early_noise: float = 0.0,
    compress: float = 1.0,
    predict_noise: float = 0.0,
) -> League:
    """Matches with true goal rates, scores drawn from them, prices and predictions.

    Args:
        seasons: Seasons of the league, ``per_season`` matches each, spread over 40
            weeks from 10 August.
        per_season: Matches per season.
        seed: Seed of the simulation.
        rho: Dixon-Coles ``rho`` of the true score boards.
        spread: Standard deviation of the log of the true goal rates.
        goal_boost: The scores come from the true rates times this; the market does
            not know it (above 1 it underrates goals).
        market_noise: Standard deviation of the log error of the rates the market
            believes, early and at the close alike.
        early_noise: Extra log error of the early prices only (the close is the
            market's view).
        compress: The model predicts ``true_rate ** (1 / compress)``: above 1 its
            forecasts are too close together.
        predict_noise: Standard deviation of the log noise of the predictions.

    Every book prices 1X2 and over/under 2.5 from the same rates with its own
    proportional margin (Pinnacle 3%, the average 5%, Bet365 6%, the best price 0%),
    so removing the margin recovers the rates the market believed.
    """
    rng = np.random.default_rng(seed)
    season = np.repeat(np.asarray(seasons), per_season)
    order = np.tile(np.arange(per_season), len(seasons))
    n = len(season)
    date = pd.to_datetime([f"{s}-08-10" for s in season]) + pd.to_timedelta(
        order * 280 // per_season, unit="D"
    )
    lam = np.exp(rng.normal(np.log(1.45), spread, n))
    mu = np.exp(rng.normal(np.log(1.15), spread, n))
    boards = score_matrices(lam * goal_boost, mu * goal_boost, rho, GRID)
    flat = boards.reshape(n, -1)
    flat = flat / flat.sum(axis=1, keepdims=True)
    cell = (rng.random(n)[:, None] > flat.cumsum(axis=1)).sum(axis=1)
    cell = np.minimum(cell, flat.shape[1] - 1)
    frame = pd.DataFrame(
        {
            "match_id": [f"{s}-{i:03d}" for s, i in zip(season, order)],
            "season": season,
            "date": date,
            "home_goals": (cell // (GRID + 1)).astype(float),
            "away_goals": (cell % (GRID + 1)).astype(float),
        }
    )
    error_home, error_away = (
        rng.normal(0, market_noise, n),
        rng.normal(0, market_noise, n),
    )
    early_home, early_away = (
        rng.normal(0, early_noise, n),
        rng.normal(0, early_noise, n),
    )
    views = {
        "close": (lam * np.exp(error_home), mu * np.exp(error_away)),
        "early": (
            lam * np.exp(error_home + early_home),
            mu * np.exp(error_away + early_away),
        ),
    }
    margins = {"ps": 0.03, "avg": 0.05, "b365": 0.06, "max": 0.0}
    prices: dict[str, np.ndarray] = {}
    for snapshot, (view_home, view_away) in views.items():
        one_x_two, over_under = _outcome_chances(view_home, view_away, rho)
        for book, margin in margins.items():
            for market_id, chances in (("1X2", one_x_two), ("OU:2.5", over_under)):
                for place, (_, suffix) in enumerate(MARKETS[market_id]):
                    column = price_column(book, snapshot, suffix)
                    prices[column] = 1.0 / (chances[:, place] * (1.0 + margin))
    frame = pd.concat([frame, pd.DataFrame(prices)], axis=1)
    oof = pd.DataFrame(
        {
            "match_id": frame["match_id"],
            "season": season,
            "pred_home_xg": np.exp(
                np.log(lam) / compress + rng.normal(0, predict_noise, n)
            ),
            "pred_away_xg": np.exp(
                np.log(mu) / compress + rng.normal(0, predict_noise, n)
            ),
        }
    )
    return League(frame, oof, lam, mu)


@pytest.fixture(scope="module")
def calm() -> League:
    """Prices, scores and model all come from the same rates: every chance is honest."""
    return make_league(seed=1)


@pytest.fixture(scope="module")
def skewed() -> League:
    """The scores come from rates 30% above the market's: totals are mispriced."""
    return make_league(seed=5, goal_boost=1.3)


@pytest.fixture(scope="module")
def small() -> League:
    """Three short seasons, for tests of options and of bad input."""
    return make_league(seasons=(2021, 2022, 2023), per_season=80, seed=7)


@pytest.fixture(scope="module")
def noisy() -> League:
    """The model's rates carry noise the prices do not, so the two often disagree."""
    return make_league(
        seasons=(2021, 2022, 2023), per_season=150, predict_noise=0.35, seed=21
    )


def model_rates(
    league: League, *, first_season: int = 2022, minimum: int = 200
) -> pd.DataFrame:
    """The model's walk-forward goal rates for a league."""
    rates, _ = walk_forward_rates(
        league.oof,
        league.results,
        first_season=first_season,
        min_calibration_matches=minimum,
    )
    return rates[["match_id", "lam_home", "lam_away"]]


@pytest.fixture(scope="module")
def calm_anchor(calm: League) -> tuple[Anchor, float]:
    return anchor_history(calm.enriched, rho=RHO)


@pytest.fixture(scope="module")
def calm_model(calm: League) -> pd.DataFrame:
    return model_rates(calm)


@pytest.fixture(scope="module")
def calm_replay(
    calm: League, calm_anchor: tuple[Anchor, float], calm_model: pd.DataFrame
) -> Replay:
    anchor, rho = calm_anchor
    return replay_history(calm.enriched, anchor, rho, model=calm_model)


@pytest.fixture(scope="module")
def small_anchor(small: League) -> tuple[Anchor, float]:
    return anchor_history(small.enriched, rho=RHO)


@pytest.fixture(scope="module")
def small_model(small: League) -> pd.DataFrame:
    return model_rates(small, minimum=50)


@pytest.fixture(scope="module")
def calm_result(calm: League) -> Thermometer:
    return run_thermometer(calm.enriched, calm.oof, **SETTINGS)


@pytest.fixture(scope="module")
def skewed_result(skewed: League) -> Thermometer:
    return run_thermometer(skewed.enriched, skewed.oof, **SETTINGS)


@pytest.fixture(scope="module")
def market_only_result(calm: League) -> Thermometer:
    return run_thermometer(calm.enriched, None, **SETTINGS)


# --------------------------------------------------------------------------- #
# Bands and readings
# --------------------------------------------------------------------------- #
def test_band_index_puts_each_chance_in_its_tenth() -> None:
    chances = [0.0, 0.0999, 0.1, 0.3, 0.59999, 0.6, 0.7, 0.999, 1.0]
    assert band_index(chances).tolist() == [0, 0, 1, 3, 5, 6, 7, 9, 9]


def test_band_index_clips_chances_outside_zero_to_one() -> None:
    assert band_index([-0.2, 1.4]).tolist() == [0, 9]


def test_band_label_names_the_band() -> None:
    assert [band_label(i) for i in (0, 6, 9)] == ["0-10%", "60-70%", "90-100%"]


@pytest.mark.parametrize(
    ("gap", "low", "high", "reading"),
    [
        (0.03, 0.01, 0.05, UNDERRATED),
        (0.02, 0.001, 0.04, UNDERRATED),  # a gap of exactly 2 points is enough
        (0.015, 0.005, 0.025, UNCLEAR),  # excludes zero but too small to act on
        (-0.03, -0.05, -0.01, OVERRATED),
        (-0.02, -0.04, -0.001, OVERRATED),
        (-0.015, -0.025, -0.005, UNCLEAR),
        (0.0, -0.01, 0.01, ABOUT_RIGHT),
        (0.01, 0.002, 0.018, ABOUT_RIGHT),  # small, and the interval stays inside
        (0.0, -0.03, 0.01, UNCLEAR),  # the interval is too wide to call it right
        (0.0, -0.02, 0.01, UNCLEAR),  # an edge of exactly 2 points is not inside
        (0.03, -0.01, 0.07, UNCLEAR),  # the interval includes zero
        (float("nan"), -0.01, 0.01, UNCLEAR),
        (0.0, float("nan"), 0.01, UNCLEAR),
        (0.0, -0.01, float("inf"), UNCLEAR),
        (0.05, 0.03, float("nan"), UNCLEAR),  # an edge that is unknown proves nothing
        (-0.05, float("nan"), -0.03, UNCLEAR),
    ],
)
def test_a_gap_is_read_from_its_size_and_its_interval(
    gap: float, low: float, high: float, reading: str
) -> None:
    assert _reading(gap, low, high) == reading


# --------------------------------------------------------------------------- #
# Expected against actual
# --------------------------------------------------------------------------- #
def record(
    p: float,
    hits: int,
    *,
    weeks: int = 6,
    per_week: int = 10,
    push: float = 0.0,
    **extra: object,
) -> pd.DataFrame:
    """Every week ``per_week`` selections of chance ``p``, the first ``hits`` of them won."""
    rows = [
        {
            "week": friday(week),
            "p": p,
            "won": i < hits,
            "push": push,
            **extra,
        }
        for week in range(weeks)
        for i in range(per_week)
    ]
    return pd.DataFrame(rows)


def test_gap_table_reads_actual_against_expected() -> None:
    row = gap_table(record(0.8, 8), n_resamples=100).iloc[0]
    assert row["n"] == 60
    assert row["expected"] == pytest.approx(0.8)
    assert row["actual"] == pytest.approx(0.8)
    assert row["gap"] == pytest.approx(0.0, abs=1e-12)
    assert row["reading"] == ABOUT_RIGHT


def test_gap_table_calls_a_clear_miss_in_either_direction() -> None:
    kind = gap_table(record(0.6, 8), n_resamples=100).iloc[0]
    assert kind["gap"] == pytest.approx(0.2)
    assert (kind["gap_low"], kind["gap_high"]) == (
        pytest.approx(0.2),
        pytest.approx(0.2),
    )
    assert kind["reading"] == UNDERRATED
    harsh = gap_table(record(0.9, 6), n_resamples=100).iloc[0]
    assert harsh["gap"] == pytest.approx(-0.3)
    assert harsh["reading"] == OVERRATED


def test_gap_table_reads_too_few_for_a_group_smaller_than_it_is_told_to_trust() -> None:
    frame = pd.concat(
        [record(0.6, 8, kind="big"), record(0.6, 8, weeks=1, per_week=5, kind="few")],
        ignore_index=True,
    )
    table = gap_table(frame, ["kind"], min_n=20, n_resamples=100).set_index("kind")
    assert table.loc["big", "reading"] == UNDERRATED  # 60 selections: read as usual
    few = table.loc["few"]
    assert few["reading"] == TOO_FEW  # 5 selections, however clear the gap looks
    assert few["n"] == 5
    assert few["gap"] == pytest.approx(0.4)  # the numbers are there all the same
    assert few["gap_low"] > 0.0
    assert list(table.columns) == list(GAP_COLUMNS)[: len(table.columns)]


def test_gap_table_reads_a_group_of_exactly_the_smallest_size() -> None:
    frame = record(0.6, 16, weeks=1, per_week=20)  # 20 selections, 16 won
    assert gap_table(frame, min_n=20, n_resamples=50).iloc[0]["reading"] == UNDERRATED
    assert gap_table(frame, min_n=21, n_resamples=50).iloc[0]["reading"] == TOO_FEW
    assert gap_table(frame, n_resamples=50).iloc[0]["reading"] == UNDERRATED


def test_gap_table_groups_come_in_sorted_order() -> None:
    frame = pd.concat(
        [record(0.6, 8, kind="b"), record(0.9, 9, kind="a")], ignore_index=True
    )
    table = gap_table(frame, ["kind"], n_resamples=100)
    assert list(table.columns) == ["kind", *GAP_COLUMNS]
    assert table["kind"].tolist() == ["a", "b"]
    assert table["n"].tolist() == [60, 60]
    assert table["reading"].tolist() == [ABOUT_RIGHT, UNDERRATED]


def test_gap_table_can_group_by_several_columns() -> None:
    frame = pd.concat(
        [record(0.6, 6, kind=k, year=y) for k in "ba" for y in (2024, 2023)],
        ignore_index=True,
    )
    table = gap_table(frame, ["kind", "year"], n_resamples=50)
    assert table[["kind", "year"]].values.tolist() == [
        ["a", 2023],
        ["a", 2024],
        ["b", 2023],
        ["b", 2024],
    ]
    assert table["n"].tolist() == [60, 60, 60, 60]


def test_gap_table_prices_the_limit_at_the_expected_and_at_the_true_rate() -> None:
    row = gap_table(record(0.6, 8, push=0.1), margin=0.04, n_resamples=50).iloc[0]
    assert row["refund"] == pytest.approx(0.1)
    assert row["limit_now"] == pytest.approx((1 - 0.1 + 0.04) / 0.6)
    assert row["limit_true"] == pytest.approx((1 - 0.1 + 0.04) / 0.8)


def test_gap_table_has_no_true_limit_for_a_selection_that_never_won() -> None:
    row = gap_table(record(0.6, 0), margin=0.04, n_resamples=50).iloc[0]
    assert row["limit_now"] == pytest.approx(1.04 / 0.6)
    assert np.isnan(row["limit_true"])


def test_gap_table_adds_limit_columns_only_with_a_margin() -> None:
    frame = record(0.6, 3)
    assert list(gap_table(frame, n_resamples=20).columns) == list(GAP_COLUMNS)
    with_margin = gap_table(frame, margin=0.04, n_resamples=20)
    assert list(with_margin.columns) == [*GAP_COLUMNS, *LIMIT_COLUMNS]
    # without a margin the refund column is not needed
    assert len(gap_table(frame.drop(columns="push"), n_resamples=20)) == 1


def test_gap_table_of_nothing_is_an_empty_table_with_the_columns() -> None:
    empty = record(0.6, 3, kind="x").iloc[0:0]
    plain = gap_table(empty, ["kind"])
    assert plain.empty
    assert list(plain.columns) == ["kind", *GAP_COLUMNS]
    priced = gap_table(empty, margin=0.04)
    assert priced.empty
    assert list(priced.columns) == [*GAP_COLUMNS, *LIMIT_COLUMNS]


def test_gap_table_rejects_rows_it_cannot_judge() -> None:
    frame = record(0.6, 3)
    with pytest.raises(ValueError, match="missing columns"):
        gap_table(frame.drop(columns="won"))
    with pytest.raises(ValueError, match="missing columns"):
        gap_table(frame.drop(columns="push"), margin=0.04)
    with pytest.raises(ValueError, match="missing columns"):
        gap_table(frame, ["kind"])
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            gap_table(frame.assign(p=np.where(frame.index == 3, bad, 0.6)))
    with pytest.raises(ValueError, match="week"):
        gap_table(frame.assign(week=frame["week"].where(frame.index != 3)))


def weekly_coin(n_weeks: int = 40, per_week: int = 5, seed: int = 3) -> pd.DataFrame:
    """Selections with chance 0.7 that win at random, ``per_week`` in each week."""
    rng = np.random.default_rng(seed)
    n = n_weeks * per_week
    weeks = FRIDAY + pd.to_timedelta(
        np.repeat(np.arange(n_weeks), per_week) * 7, unit="D"
    )
    return pd.DataFrame(
        {"week": weeks, "p": 0.7, "won": rng.random(n) < 0.7, "push": 0.0}
    )


def test_gap_table_counts_a_week_as_one_piece_of_evidence() -> None:
    base = weekly_coin()
    repeated = base.loc[base.index.repeat(10)].reset_index(drop=True)
    once = gap_table(base, n_resamples=300, seed=2).iloc[0]
    many = gap_table(repeated, n_resamples=300, seed=2).iloc[0]
    assert many["n"] == 10 * once["n"]
    # ten copies of every selection tell no more than one: the interval is unchanged
    assert many["gap_low"] == pytest.approx(once["gap_low"])
    assert many["gap_high"] == pytest.approx(once["gap_high"])
    assert once["gap_low"] < once["gap"] < once["gap_high"]


def test_gap_table_interval_widens_when_the_misses_come_in_whole_weeks() -> None:
    weeks = FRIDAY + pd.to_timedelta(np.repeat(np.arange(20), 10) * 7, unit="D")
    spread = pd.DataFrame(
        {"week": weeks, "p": 0.5, "won": np.tile(np.arange(10) < 5, 20), "push": 0.0}
    )
    lumped = spread.assign(won=np.repeat(np.arange(20) < 10, 10))
    even = gap_table(spread, n_resamples=300).iloc[0]
    lumpy = gap_table(lumped, n_resamples=300).iloc[0]
    assert even["actual"] == lumpy["actual"] == 0.5
    assert even["gap_high"] - even["gap_low"] == pytest.approx(0.0, abs=1e-12)
    assert lumpy["gap_high"] - lumpy["gap_low"] > 0.2


def test_gap_table_is_repeatable_for_a_seed() -> None:
    frame = weekly_coin()
    first = gap_table(frame, n_resamples=100, seed=1)
    pd.testing.assert_frame_equal(first, gap_table(frame, n_resamples=100, seed=1))
    other = gap_table(frame, n_resamples=100, seed=2)
    assert other["gap_low"].iloc[0] != first["gap_low"].iloc[0]


# --------------------------------------------------------------------------- #
# Dixon-Coles rho
# --------------------------------------------------------------------------- #
def test_estimate_rho_finds_the_dependence_in_the_scores() -> None:
    league = make_league(per_season=1500, rho=-0.18, seed=1)
    rates = pd.DataFrame(
        {"lam_home": league.lam, "lam_away": league.mu},
        index=league.enriched["match_id"],
    )
    assert -0.26 < estimate_rho(rates, league.results) < -0.10


def test_estimate_rho_stays_at_the_start_value_on_a_short_history(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ids = [f"m{i}" for i in range(rel.MIN_RHO_MATCHES - 1)]
    rates = pd.DataFrame({"lam_home": 1.4, "lam_away": 1.1}, index=ids)
    results = pd.DataFrame({"match_id": ids, "home_goals": 1.0, "away_goals": 1.0})
    with caplog.at_level(logging.WARNING):
        assert estimate_rho(rates, results) == rel.START_RHO
    assert "rho stays" in caplog.text


def spy_on_fit_rho(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Replace the fit by one that returns -0.123 and notes what it was given."""
    calls: list[tuple[Any, ...]] = []

    def fitted(*arrays: Any) -> float:
        calls.append(arrays)
        return -0.123

    monkeypatch.setattr(rel, "fit_rho", fitted)
    return calls


def short_history(
    matches: int, *, unscored: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Constant rates for ``matches`` matches, the first ``unscored`` without a score."""
    ids = [f"m{i}" for i in range(matches)]
    rates = pd.DataFrame({"lam_home": 1.4, "lam_away": 1.1}, index=ids)
    home = np.ones(matches)
    home[:unscored] = np.nan
    return rates, pd.DataFrame({"match_id": ids, "home_goals": home, "away_goals": 1.0})


def test_estimate_rho_needs_exactly_the_fewest_matches_it_is_fitted_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = spy_on_fit_rho(monkeypatch)
    assert estimate_rho(*short_history(rel.MIN_RHO_MATCHES - 1)) == rel.START_RHO
    assert not calls
    assert estimate_rho(*short_history(rel.MIN_RHO_MATCHES)) == -0.123
    assert len(calls) == 1


def test_estimate_rho_counts_and_fits_only_the_matches_with_a_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = spy_on_fit_rho(monkeypatch)
    matches = rel.MIN_RHO_MATCHES + 10
    # 11 matches have no score: 199 are left, one short of what a fit needs
    assert estimate_rho(*short_history(matches, unscored=11)) == rel.START_RHO
    assert not calls
    # 10 have none: exactly the 200 a fit needs, and the fit sees only those
    assert estimate_rho(*short_history(matches, unscored=10)) == -0.123
    (arrays,) = calls
    assert [len(array) for array in arrays] == [rel.MIN_RHO_MATCHES] * 4
    assert not any(np.isnan(array).any() for array in arrays)


def test_estimate_rho_uses_only_matches_with_both_rates_and_a_score(
    calm: League,
) -> None:
    rates = pd.DataFrame(
        {"lam_home": calm.lam, "lam_away": calm.mu}, index=calm.enriched["match_id"]
    )
    full = estimate_rho(rates, calm.results)
    extra = pd.DataFrame(
        {"match_id": ["x1", "x2"], "home_goals": [0.0, 3.0], "away_goals": [0.0, 1.0]}
    )
    assert estimate_rho(rates, pd.concat([calm.results, extra])) == full
    short = calm.results.copy()
    short.loc[:9, "home_goals"] = np.nan
    assert estimate_rho(rates, short) != full


def test_estimate_rho_rejects_unusable_results(calm: League) -> None:
    rates = pd.DataFrame(
        {"lam_home": calm.lam, "lam_away": calm.mu}, index=calm.enriched["match_id"]
    )
    with pytest.raises(ValueError, match="repeats a match"):
        estimate_rho(rates, pd.concat([calm.results, calm.results.iloc[:1]]))
    with pytest.raises(ValueError, match="missing columns"):
        estimate_rho(rates, calm.results.drop(columns="away_goals"))


# --------------------------------------------------------------------------- #
# What the prices imply
# --------------------------------------------------------------------------- #
def test_anchor_history_recovers_the_rates_the_prices_were_built_from(
    small: League,
) -> None:
    anchor, rho = anchor_history(small.enriched, rho=RHO)
    assert rho == RHO
    rates = anchor.rates.loc[small.enriched["match_id"]]
    np.testing.assert_allclose(rates["lam_home"], small.lam, rtol=1e-6)
    np.testing.assert_allclose(rates["lam_away"], small.mu, rtol=1e-6)


def test_anchor_history_fits_rho_when_it_is_not_given(small: League) -> None:
    anchor, rho = anchor_history(small.enriched)
    assert -0.4 < rho < 0.15
    assert rho != rel.START_RHO
    assert len(anchor.rates) == len(small.enriched)
    assert anchor.book == "avg"


def test_anchor_history_reads_the_snapshot_it_is_asked_for() -> None:
    league = make_league(
        seasons=(2021, 2022, 2023), per_season=80, early_noise=0.3, seed=2
    )  # the close is the true view
    ids = league.enriched["match_id"]
    close, _ = anchor_history(league.enriched, snapshot="close", rho=RHO)
    np.testing.assert_allclose(close.rates.loc[ids, "lam_home"], league.lam, rtol=1e-6)
    early, _ = anchor_history(league.enriched, snapshot="early", rho=RHO)
    truth = pd.Series(league.lam, index=ids).loc[early.rates.index]
    assert (early.rates["lam_home"] / truth - 1).abs().mean() > 0.1


def test_anchor_history_reads_the_book_it_is_asked_for(small: League) -> None:
    avg, _ = anchor_history(small.enriched, rho=RHO)
    same, _ = anchor_history(
        small.enriched, book="b365", rho=RHO
    )  # another margin only
    np.testing.assert_allclose(same.rates["lam_home"], avg.rates["lam_home"], rtol=1e-9)
    odd = small.enriched.assign(b365_h=small.enriched["b365_h"] * 1.15)
    moved, _ = anchor_history(odd, book="b365", rho=RHO)
    assert len(moved.rates) > 0.9 * len(odd)
    ratio = moved.rates["lam_home"] / avg.rates["lam_home"].loc[moved.rates.index]
    assert (ratio - 1).abs().mean() > 0.02


def test_anchor_history_leaves_out_matches_without_a_complete_quote(
    small: League,
) -> None:
    broken = small.enriched.copy()
    broken.loc[0, "avg_d"] = np.nan  # a missing price
    broken.loc[1, "avg_under25"] = 0.9  # an impossible price
    anchor, _ = anchor_history(broken, rho=RHO)
    assert len(anchor.rates) == len(broken) - 2
    assert broken.loc[0, "match_id"] not in anchor.rates.index
    assert broken.loc[1, "match_id"] not in anchor.rates.index


def test_anchor_history_leaves_out_fits_that_miss_by_more_than_it_is_told(
    small: League,
) -> None:
    odd = small.enriched.assign(avg_h=small.enriched["avg_h"] * 1.05)
    default, _ = anchor_history(odd, rho=RHO)
    assert len(default.rates) == len(odd)  # a miss of a point or two is fine
    strict, _ = anchor_history(odd, rho=RHO, max_error=0.003)
    assert 0 < len(strict.rates) < len(odd) // 2
    assert any("do not fit" in note for note in strict.notes)


def test_anchor_history_rejects_unusable_input(small: League) -> None:
    enriched = small.enriched
    with pytest.raises(ValueError, match="missing columns"):
        anchor_history(enriched.drop(columns="home_goals"))
    with pytest.raises(ValueError, match="repeats a match"):
        anchor_history(pd.concat([enriched, enriched.iloc[:1]]))
    no_average = enriched.drop(columns=[c for c in enriched if c.startswith("avg_")])
    with pytest.raises(ValueError, match="no match has a complete early"):
        anchor_history(no_average)
    with pytest.raises(ValueError, match="no match has a complete close"):
        anchor_history(enriched, book="nobody", snapshot="close")
    impossible = enriched.iloc[:20].assign(
        avg_h=20.0, avg_d=1.11, avg_a=20.0, avg_over25=1.11, avg_under25=9.0
    )  # a near-certain draw that is also a near-certain over 2.5
    with pytest.raises(ValueError, match="could not be fitted for any match"):
        anchor_history(impossible, rho=RHO)


# --------------------------------------------------------------------------- #
# Replaying the sheet on past matches
# --------------------------------------------------------------------------- #
def test_the_replayed_board_is_a_proper_table_of_chances(
    calm: League, calm_replay: Replay
) -> None:
    board, catalog = calm_replay.board, calm_replay.catalog
    assert list(board.columns) == list(rel.BOARD_COLUMNS)
    assert len(catalog) == N_SELECTIONS
    assert len(board) == len(calm.enriched) * N_SELECTIONS
    assert board["p"].between(0.0, 1.0).all()
    assert (board["push"] >= 0.0).all()
    result_rows = np.flatnonzero((catalog["market_id"] == "1X2").to_numpy())
    result = board[board["sel"].isin(result_rows)]
    for season, block in result.groupby("season"):
        matches = int((calm.enriched["season"] == season).sum())
        assert block["p"].sum() == pytest.approx(matches)  # three chances add up to 1
        assert int(block["won"].sum()) == matches  # and exactly one result happened


def test_the_board_and_the_opinion_tallies_see_the_same_chances(
    calm_replay: Replay,
) -> None:
    opinions = calm_replay.opinions
    assert list(opinions.columns) == list(OPINION_COLUMNS)
    modelled = calm_replay.board[calm_replay.board["season"] >= 2022]
    squares = (modelled["p"] - modelled["won"].astype(float)) ** 2
    assert opinions["n"].sum() == len(modelled)
    assert opinions["sse_market"].sum() == pytest.approx(squares.sum())
    # at weight 0 the sheet's chance is the market's, so it differs by nothing
    np.testing.assert_allclose(opinions["d_sheet"], 0.0, atol=1e-9)


def test_the_season_table_counts_what_was_replayed(calm_replay: Replay) -> None:
    seasons = calm_replay.seasons
    assert list(seasons.columns) == [
        "season",
        "matches",
        "anchored",
        "modelled",
        "market_picks",
        "sheet_picks",
    ]
    assert seasons["season"].tolist() == [2021, 2022, 2023, 2024]
    assert seasons["matches"].tolist() == [250] * 4
    assert seasons["anchored"].tolist() == [250] * 4
    assert seasons["modelled"].tolist() == [0, 250, 250, 250]
    assert ((seasons["market_picks"] > 0) & (seasons["market_picks"] <= 750)).all()
    assert seasons["sheet_picks"].iloc[0] == 0
    assert (seasons["sheet_picks"].iloc[1:] > 0).all()
    totals = calm_replay.picks.groupby(["variant", "season"]).size()
    assert totals["market"].tolist() == seasons["market_picks"].tolist()
    assert totals["sheet"].tolist() == seasons["sheet_picks"].iloc[1:].tolist()


def test_replayed_picks_follow_the_sheets_rules(calm_replay: Replay) -> None:
    config = PickConfig()
    picks = calm_replay.picks
    assert list(picks.columns) == list(PICK_COLUMNS)
    assert (picks["probability"] >= config.min_probability).all()
    assert (picks["limit_odds"] >= config.min_odds).all()
    assert picks.groupby(["variant", "match_id"]).size().max() <= config.per_match
    assert not picks.duplicated(["variant", "match_id", "aspect"]).any()
    assert picks["pick_rank"].between(1, config.per_match).all()
    limit = (1.0 - picks["push_probability"] + config.margin) / picks["probability"]
    np.testing.assert_allclose(
        picks["limit_odds"], np.ceil(limit * 100.0 - 1e-9) / 100.0
    )
    # the model has no weight in the chance (weight 0), it only has to agree
    np.testing.assert_allclose(picks["probability"], picks["p_market"])
    sheet = picks[picks["variant"] == "sheet"]
    assert (sheet["p_model"] >= config.min_probability).all()
    assert (sheet["p_market"] >= config.min_probability).all()
    market = picks[picks["variant"] == "market"]
    assert market["p_model"].isna().all()
    assert market["model_chance"].notna().sum() == (market["season"] >= 2022).sum()


def test_replayed_picks_are_settled_by_the_final_score(
    calm: League, calm_replay: Replay
) -> None:
    scores = calm.enriched.set_index("match_id")[["home_goals", "away_goals"]]
    picks = calm_replay.picks.join(scores, on="match_id")
    result = picks[picks["market_id"] == "1X2"]
    happened = np.select(
        [
            result["home_goals"] > result["away_goals"],
            result["home_goals"] == result["away_goals"],
        ],
        ["home", "draw"],
        "away",
    )
    assert len(result) > 0
    assert (result["selection"].to_numpy() == happened).tolist() == result[
        "won"
    ].tolist()
    total = picks[picks["market_id"] == "OU:2.5"]
    went_over = (total["home_goals"] + total["away_goals"]) >= 3
    assert len(total) > 0
    assert ((total["selection"] == "over") == went_over).tolist() == total[
        "won"
    ].tolist()
    assert not picks["push"].any()


def test_replayed_picks_belong_to_the_friday_of_their_match(
    calm: League, calm_replay: Replay
) -> None:
    picks = calm_replay.picks
    dates = calm.enriched.set_index("match_id")["date"].loc[picks["match_id"]]
    expected = batch_start(dates.reset_index(drop=True))
    assert (picks["week"].reset_index(drop=True) == expected).all()
    assert (picks["week"].dt.weekday == 4).all()


def test_replayed_chances_do_not_depend_on_the_results(
    calm: League,
    calm_anchor: tuple[Anchor, float],
    calm_model: pd.DataFrame,
    calm_replay: Replay,
) -> None:
    anchor, rho = calm_anchor
    rng = np.random.default_rng(0)
    shuffled = calm.enriched.assign(
        home_goals=rng.permutation(calm.enriched["home_goals"].to_numpy()),
        away_goals=rng.permutation(calm.enriched["away_goals"].to_numpy()),
    )
    other = replay_history(shuffled, anchor, rho, model=calm_model)
    chances = [c for c in PICK_COLUMNS if c not in ("won", "push")]
    pd.testing.assert_frame_equal(other.picks[chances], calm_replay.picks[chances])
    np.testing.assert_array_equal(other.board["p"], calm_replay.board["p"])
    np.testing.assert_array_equal(other.board["push"], calm_replay.board["push"])
    # only what happened differs
    assert (other.picks["won"] != calm_replay.picks["won"]).any()
    assert (other.board["won"] != calm_replay.board["won"]).any()


def test_replayed_market_picks_are_the_live_sheets_picks(
    calm: League, calm_anchor: tuple[Anchor, float], calm_replay: Replay
) -> None:
    anchor, rho = calm_anchor
    ids = calm.enriched.loc[calm.enriched["season"] == 2023, "match_id"]
    rates = anchor.rates.loc[ids]
    fixtures = pd.DataFrame(
        {
            "match_id": ids.to_numpy(),
            "lam_home": rates["lam_home"].to_numpy(),
            "lam_away": rates["lam_away"].to_numpy(),
        }
    )
    table = selection_table(
        fixtures,
        rho,
        anchor=Anchor(anchor.book, rates, anchor.targets.loc[ids], ()),
        weight=0.0,
    )
    live = choose_picks(table, replace(PickConfig(), require_both=False))
    live_keys = set(map(tuple, live.loc[live["picked"], KEY].to_numpy().tolist()))
    picks = calm_replay.picks
    replayed = picks[(picks["variant"] == "market") & (picks["season"] == 2023)]
    assert set(map(tuple, replayed[KEY].to_numpy().tolist())) == live_keys
    assert len(live_keys) > 100


def test_replayed_sheet_picks_are_the_live_sheets_picks_where_the_model_disagrees(
    noisy: League,
) -> None:
    anchor, rho = anchor_history(noisy.enriched, rho=RHO)
    model = model_rates(noisy, minimum=100)
    picks = replay_history(noisy.enriched, anchor, rho, model=model).picks
    ids = noisy.enriched.loc[noisy.enriched["season"] == 2023, "match_id"]
    view = model.set_index("match_id").loc[ids]
    table = selection_table(
        pd.DataFrame(
            {
                "match_id": ids.to_numpy(),
                "lam_home": view["lam_home"].to_numpy(),
                "lam_away": view["lam_away"].to_numpy(),
            }
        ),
        rho,
        anchor=Anchor(anchor.book, anchor.rates.loc[ids], anchor.targets.loc[ids], ()),
        weight=0.0,
    )
    live = choose_picks(
        table, PickConfig()
    )  # the market's and the model's chance count
    expected = pd.MultiIndex.from_frame(live.loc[live["picked"], list(KEY)])
    sheet = picks[(picks["variant"] == "sheet") & (picks["season"] == 2023)]
    assert len(expected) > 50
    assert (
        pd.MultiIndex.from_frame(sheet[list(KEY)])
        .sort_values()
        .equals(expected.sort_values())
    )
    # the model did disagree: market picks it does not back never reach the sheet
    market = picks[(picks["variant"] == "market") & (picks["season"] == 2023)]
    dropped = market[~pd.MultiIndex.from_frame(market[list(KEY)]).isin(expected)]
    assert len(dropped) > 20
    assert (dropped["model_chance"] < PickConfig().min_probability).all()


def test_replayed_picks_record_the_stakes_that_were_refunded(
    small: League, small_anchor: tuple[Anchor, float], small_model: pd.DataFrame
) -> None:
    anchor, rho = small_anchor
    config = PickConfig(min_probability=0.45, only=frozenset({"DNB"}), per_match=1)
    picks = replay_history(
        small.enriched, anchor, rho, model=small_model, config=config
    ).picks
    scores = small.enriched.set_index("match_id")[["home_goals", "away_goals"]]
    picks = picks.join(scores, on="match_id")
    drawn = picks["home_goals"] == picks["away_goals"]
    assert set(picks["family"]) == {"DNB"}
    assert drawn.sum() >= 5 and (~drawn).sum() >= 5
    assert (picks["push_probability"] > 0.0).all()
    assert picks.loc[drawn, "push"].all()  # a draw refunds draw no bet
    assert not picks.loc[drawn, "won"].any()
    assert not picks.loc[~drawn, "push"].any()


def test_replay_can_start_at_a_later_season(
    small: League, small_anchor: tuple[Anchor, float], small_model: pd.DataFrame
) -> None:
    anchor, rho = small_anchor
    replay = replay_history(
        small.enriched, anchor, rho, model=small_model, first_season=2023
    )
    assert replay.seasons["season"].tolist() == [2023]
    assert set(replay.picks["season"]) == {2023}
    assert set(replay.board["season"]) == {2023}


def test_replay_without_a_model_has_market_picks_only(
    small: League, small_anchor: tuple[Anchor, float]
) -> None:
    anchor, rho = small_anchor
    replay = replay_history(small.enriched, anchor, rho)
    assert set(replay.picks["variant"]) == {"market"}
    assert replay.seasons["modelled"].sum() == 0
    assert replay.seasons["sheet_picks"].sum() == 0
    assert replay.opinions.empty
    assert replay.picks["model_chance"].isna().all()


def test_replay_gives_the_sheet_only_the_matches_the_model_viewed(
    small: League, small_anchor: tuple[Anchor, float], small_model: pd.DataFrame
) -> None:
    anchor, rho = small_anchor
    viewed = small_model.iloc[::2]
    replay = replay_history(small.enriched, anchor, rho, model=viewed)
    assert replay.seasons["modelled"].sum() == len(viewed)
    sheet = replay.picks[replay.picks["variant"] == "sheet"]
    assert len(sheet) > 0
    assert set(sheet["match_id"]) <= set(viewed["match_id"])
    market = replay.picks[replay.picks["variant"] == "market"]
    seen = market["match_id"].isin(viewed["match_id"])
    assert seen.any() and (~seen).any()
    assert market.loc[seen, "model_chance"].notna().all()
    assert market.loc[~seen, "model_chance"].isna().all()


def test_replay_skips_matches_the_book_did_not_price(small: League) -> None:
    unpriced = small.enriched.copy()
    unpriced.loc[[0, 1, 2], "avg_h"] = np.nan
    anchor, rho = anchor_history(unpriced, rho=RHO)
    replay = replay_history(unpriced, anchor, rho)
    assert replay.seasons["matches"].sum() == len(unpriced)
    assert replay.seasons["anchored"].sum() == len(unpriced) - 3
    assert len(replay.board) == (len(unpriced) - 3) * N_SELECTIONS
    assert not set(unpriced.loc[[0, 1, 2], "match_id"]) & set(replay.picks["match_id"])


def test_replay_leaves_out_a_match_without_a_date(
    small: League,
    small_anchor: tuple[Anchor, float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    anchor, rho = small_anchor
    undated = small.enriched.copy()
    undated.loc[5, "date"] = pd.NaT
    with caplog.at_level(logging.WARNING):
        replay = replay_history(undated, anchor, rho)
    assert "1 matches have no date or season and are left out" in caplog.text
    assert replay.seasons["anchored"].sum() == len(undated) - 1
    assert len(replay.board) == (len(undated) - 1) * N_SELECTIONS


def test_replay_cannot_settle_a_match_without_a_score(
    small: League, small_anchor: tuple[Anchor, float]
) -> None:
    anchor, rho = small_anchor
    unscored = small.enriched.copy()
    unscored.loc[7, "home_goals"] = np.nan
    replay = replay_history(unscored, anchor, rho)
    assert len(replay.board) == (len(unscored) - 1) * N_SELECTIONS
    assert unscored.loc[7, "match_id"] not in set(replay.picks["match_id"])


def test_replay_follows_the_rules_it_is_given(
    small: League, small_anchor: tuple[Anchor, float], small_model: pd.DataFrame
) -> None:
    anchor, rho = small_anchor
    config = PickConfig(min_probability=0.75, per_match=1)
    picks = replay_history(
        small.enriched, anchor, rho, model=small_model, config=config
    ).picks
    assert len(picks) > 0
    assert (picks["probability"] >= 0.75).all()
    assert picks.groupby(["variant", "match_id"]).size().max() == 1


def test_replay_blends_the_models_chance_into_the_sheet_by_the_weight(
    small: League, small_anchor: tuple[Anchor, float], small_model: pd.DataFrame
) -> None:
    anchor, rho = small_anchor
    for weight in (0.5, 1.0):
        picks = replay_history(
            small.enriched, anchor, rho, model=small_model, weight=weight
        ).picks
        sheet = picks[picks["variant"] == "sheet"]
        assert len(sheet) > 0
        np.testing.assert_allclose(
            sheet["probability"],
            (1.0 - weight) * sheet["p_market"] + weight * sheet["p_model"],
        )


def test_replay_rejects_unusable_input(
    small: League, small_anchor: tuple[Anchor, float]
) -> None:
    anchor, rho = small_anchor
    enriched = small.enriched
    with pytest.raises(ValueError, match="missing columns"):
        replay_history(enriched.drop(columns="date"), anchor, rho)
    with pytest.raises(ValueError, match="repeats a match"):
        replay_history(pd.concat([enriched, enriched.iloc[:1]]), anchor, rho)
    with pytest.raises(ValueError, match="no anchored match"):
        replay_history(enriched, anchor, rho, first_season=2100)
    with pytest.raises(ValueError, match="no anchored match"):
        replay_history(enriched, replace(anchor, rates=anchor.rates.iloc[0:0]), rho)


# --------------------------------------------------------------------------- #
# Real prices
# --------------------------------------------------------------------------- #
def make_picks(*rows: dict[str, object]) -> pd.DataFrame:
    """Picks with every column the price check reads; ``rows`` override the defaults."""
    defaults: dict[str, object] = {
        "match_id": "m1",
        "season": 2024,
        "week": FRIDAY,
        "variant": "market",
        "market_id": "1X2",
        "selection": "home",
        "family": "1X2",
        "aspect": "result",
        "probability": 0.7,
        "push_probability": 0.0,
        "limit_odds": 1.5,
        "pick_rank": 1,
        "p_market": 0.7,
        "p_model": np.nan,
        "model_chance": np.nan,
        "won": False,
        "push": False,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])[list(PICK_COLUMNS)]


def make_shop() -> pd.DataFrame:
    """Five matches with early Bet365 and best-price quotes (match 5 has no 1X2 quote)."""
    shop = pd.DataFrame({"match_id": [f"m{i}" for i in range(1, 6)]})
    quotes = {
        "h": [2.0, 1.5, 1.4, 1.8, np.nan],
        "d": [3.0, 3.0, 1.7, 3.0, 3.0],
        "a": [3.0, 3.0, 3.0, 3.0, 3.0],
        "over25": [1.5, 1.5, 1.5, 3.0, 1.5],
        "under25": [1.5, 1.5, 1.5, 1.5, 1.5],
    }
    for book in ("b365", "max"):
        for suffix, prices in quotes.items():
            shop[price_column(book, "early", suffix)] = prices
    shop.loc[1, "max_h"] = 1.7  # the best price is better than Bet365's for match 2
    return shop


WEEK_2, WEEK_3 = friday(1), friday(2)


def shop_picks() -> pd.DataFrame:
    return make_picks(
        {"match_id": "m1", "won": True, "probability": 0.60, "limit_odds": 1.8},
        {"match_id": "m2", "week": WEEK_2, "probability": 0.70, "limit_odds": 1.6},
        {
            "match_id": "m3",
            "week": WEEK_2,
            "selection": "draw",
            "probability": 0.65,
            "push_probability": 0.05,
            "limit_odds": 1.6,
            "push": True,
        },
        {
            "match_id": "m4",
            "week": WEEK_3,
            "market_id": "OU:2.5",
            "selection": "over",
            "probability": 0.62,
            "limit_odds": 2.5,
        },
        {"match_id": "m5", "week": WEEK_3, "selection": "away"},  # no price
        {"match_id": "m1", "market_id": "BTTS", "selection": "yes"},  # never priced
        {
            "variant": "sheet",
            "match_id": "m1",
            "won": True,
            "probability": 0.60,
            "limit_odds": 1.8,
        },
    )


def test_price_check_settles_a_unit_on_every_priced_pick() -> None:
    table = price_check(shop_picks(), make_shop(), n_resamples=50)
    assert list(table.columns) == list(PRICE_COLUMNS)
    assert table[["variant", "market_id"]].values.tolist() == [
        ["market", "1X2"],
        ["market", "OU:2.5"],
        ["sheet", "1X2"],
    ]
    one_x_two = table.iloc[0]
    assert (one_x_two["picks"], one_x_two["priced"]) == (4, 3)
    assert one_x_two["expected"] == pytest.approx((0.60 + 0.70 + 0.65) / 3)
    assert one_x_two["actual"] == pytest.approx(1 / 3)
    # a unit is worth 2.0*0.60-1, 1.5*0.70-1 and 1.7*0.65-(1-0.05) if the board is right
    assert one_x_two["mean_edge"] == pytest.approx((0.2 + 0.05 + 0.155) / 3)
    assert one_x_two["roi"] == pytest.approx(
        (1.0 - 1.0 + 0.0) / 3
    )  # won, lost, refunded
    assert one_x_two["roi_low"] <= one_x_two["roi_high"]
    # only the first and the third price reach their limit
    assert one_x_two["at_limit"] == 2
    assert one_x_two["at_limit_hit"] == pytest.approx(0.5)
    assert one_x_two["at_limit_roi"] == pytest.approx(0.5)
    totals = table.iloc[1]
    assert (totals["picks"], totals["priced"], totals["at_limit"]) == (1, 1, 1)
    assert totals["roi"] == pytest.approx(-1.0)
    assert totals["mean_edge"] == pytest.approx(3.0 * 0.62 - 1.0)
    assert table.iloc[2]["roi"] == pytest.approx(1.0)


def test_price_check_takes_the_best_price_among_the_books() -> None:
    table = price_check(shop_picks(), make_shop(), ("b365", "max"), n_resamples=50)
    one_x_two = table.iloc[0]
    # match 2 now has a price of 1.7, above its limit of 1.6
    assert one_x_two["at_limit"] == 3
    assert one_x_two["at_limit_roi"] == pytest.approx(0.0)
    assert one_x_two["mean_edge"] == pytest.approx(
        (0.2 + (1.7 * 0.7 - 1.0) + 0.155) / 3
    )
    assert one_x_two["roi"] == pytest.approx(0.0)  # a loss is a loss at any price


def test_price_check_counts_a_price_equal_to_the_limit_as_reaching_it() -> None:
    picks = make_picks({"match_id": "m2", "limit_odds": 1.5})  # Bet365 quotes 1.5
    row = price_check(picks, make_shop(), n_resamples=50).iloc[0]
    assert row["at_limit"] == 1
    assert row["at_limit_roi"] == pytest.approx(-1.0)
    below = make_picks({"match_id": "m2", "limit_odds": 1.51})
    assert price_check(below, make_shop(), n_resamples=50).iloc[0]["at_limit"] == 0


def test_price_check_has_no_hit_rate_when_no_price_reaches_the_limit() -> None:
    picks = make_picks({"match_id": "m2", "limit_odds": 2.5})
    row = price_check(picks, make_shop(), n_resamples=50).iloc[0]
    assert row["at_limit"] == 0
    assert np.isnan(row["at_limit_hit"]) and np.isnan(row["at_limit_roi"])
    assert row["roi"] == pytest.approx(-1.0)


def test_price_check_interval_collapses_when_every_pick_is_in_one_week() -> None:
    picks = make_picks(
        {"match_id": "m1", "won": True, "limit_odds": 1.8},
        {"match_id": "m2", "limit_odds": 1.6},
    )
    row = price_check(picks, make_shop(), n_resamples=50).iloc[0]
    assert row["roi"] == pytest.approx((1.0 - 1.0) / 2)
    assert row["roi_low"] == pytest.approx(row["roi"])
    assert row["roi_high"] == pytest.approx(row["roi"])


def test_price_check_reads_the_snapshot_it_is_asked_for() -> None:
    shop = make_shop()
    close = shop.rename(columns=lambda c: c.replace("b365_", "b365c_"))
    picks = shop_picks()
    assert len(price_check(picks, close, snapshot="close", n_resamples=20)) == 3
    assert price_check(picks, close, snapshot="early", n_resamples=20).empty


def test_price_check_is_empty_without_prices_or_picks() -> None:
    columns = list(PRICE_COLUMNS)
    no_book = price_check(shop_picks(), make_shop(), ("nobody",), n_resamples=20)
    assert no_book.empty and list(no_book.columns) == columns
    no_picks = price_check(shop_picks().iloc[0:0], make_shop(), n_resamples=20)
    assert no_picks.empty and list(no_picks.columns) == columns


def test_price_check_rejects_picks_without_the_columns_it_reads() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        price_check(shop_picks().drop(columns="won"), make_shop())


# --------------------------------------------------------------------------- #
# The model's second opinion
# --------------------------------------------------------------------------- #
def make_opinions(rows: Sequence[tuple[str, int, float, float]]) -> pd.DataFrame:
    """Tallies of ``(family, week number, sse of the market, d of the model)``, 10 each."""
    return pd.DataFrame(
        {
            "week": [friday(week) for _, week, _, _ in rows],
            "family": [family for family, _, _, _ in rows],
            "n": 10,
            "sse_market": [sse for _, _, sse, _ in rows],
            "d_model": [d for _, _, _, d in rows],
            "d_sheet": 0.0,
        }
    )


def test_opinion_table_compares_the_brier_scores_family_by_family() -> None:
    rows = [("A", w, 2.0, -0.5) for w in range(3)]  # the model is better every week
    rows += [("B", w, 2.0, d) for w, d in enumerate((0.4, -0.4, 0.0))]  # a wash
    rows += [("C", w, 2.0, 0.3) for w in range(3)]  # the market is better every week
    table = opinion_table(make_opinions(rows), n_resamples=100)
    assert table["family"].tolist() == ["A", "B", "C", "all"]
    assert table["n"].tolist() == [30, 30, 30, 90]
    a, b, c, overall = (table.iloc[i] for i in range(4))
    assert a["brier_market"] == pytest.approx(6.0 / 30)
    assert a["diff"] == pytest.approx(-1.5 / 30)
    assert a["brier_model"] == pytest.approx(a["brier_market"] + a["diff"])
    assert (a["diff_low"], a["diff_high"]) == (
        pytest.approx(-0.05),
        pytest.approx(-0.05),
    )
    assert (a["better"], b["better"], c["better"]) == (
        "model",
        "no clear difference",
        "market",
    )
    assert b["diff"] == pytest.approx(0.0)
    assert c["diff"] == pytest.approx(0.03)
    assert overall["brier_market"] == pytest.approx(18.0 / 90)
    assert overall["diff"] == pytest.approx((-1.5 + 0.0 + 0.9) / 90)
    assert overall["better"] == "no clear difference"


def test_opinion_table_counts_a_family_missing_in_a_week_as_a_week_without_data() -> (
    None
):
    rows = [("A", w, 2.0, -0.5) for w in range(3)] + [("B", 0, 2.0, 0.1)]
    table = opinion_table(make_opinions(rows), n_resamples=100)
    assert table["n"].tolist() == [30, 10, 40]
    assert table["diff"].iloc[1] == pytest.approx(0.01)


def test_opinion_table_resamples_the_same_weeks_for_every_family() -> None:
    weeks, d_model = (0, 2, 5, 7), (0.3, -0.2, 0.4, -0.1)
    rows = [("A", w, 2.0, -0.5) for w in range(10)]
    rows += [("B", w, 2.0, d) for w, d in zip(weeks, d_model)]
    table = opinion_table(make_opinions(rows), n_resamples=200, seed=4)
    row = table[table["family"] == "B"].iloc[0]
    # family B has no tally in 6 of the 10 weeks: those weeks are drawn all the same
    d, n = np.zeros(10), np.zeros(10)
    d[list(weeks)], n[list(weeks)] = d_model, 10.0
    expected = cluster_bootstrap(d, n, n_resamples=200, seed=4)
    assert (row["diff_low"], row["diff_high"]) == expected
    lone = n > 0  # resampling only the weeks that have data would give another answer
    assert cluster_bootstrap(d[lone], n[lone], n_resamples=200, seed=4) != expected


def test_opinion_table_of_nothing_is_empty() -> None:
    table = opinion_table(pd.DataFrame(columns=list(OPINION_COLUMNS)))
    assert table.empty
    assert list(table.columns)[:3] == ["family", "n", "brier_market"]


# --------------------------------------------------------------------------- #
# The whole audit
# --------------------------------------------------------------------------- #
#: The settings of a full run on the ``small`` league.
SMALL: dict[str, Any] = {
    **SETTINGS,
    "min_calibration_matches": 50,
    "test_from_season": 2023,
    "n_resamples": 50,
    "min_group": 10,
}


def flagged(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of a gap table whose reading says the limits are off."""
    return table[table["reading"].isin([UNDERRATED, OVERRATED])]


def test_a_calm_league_passes_the_audit(calm_result: Thermometer) -> None:
    result = calm_result
    assert (result.rho, result.weight, result.notes) == (RHO, 0.0, ())
    board = result.summary.iloc[0]
    assert str(board["scope"]).startswith("board")
    assert board["reading"] == ABOUT_RIGHT
    assert abs(board["gap"]) < 0.01
    assert (result.summary["gap"].abs() < 0.05).all()
    assert len(result.bands) == 10
    assert result.bands["label"].tolist()[:2] == ["0-10%", "10-20%"]
    assert flagged(result.bands).empty
    assert (result.selections["n"] >= SETTINGS["min_group"]).all()
    assert len(flagged(result.selections)) <= 6  # a few look off by chance alone
    assert result.seasons["anchored"].sum() == 1000


TABLES_READ_BY_SIZE = (
    "bands",
    "families",
    "pick_bands",
    "pick_families",
    "pick_seasons",
    "second_opinion",
)


def test_only_the_groups_below_the_minimum_read_too_few(
    calm_result: Thermometer,
) -> None:
    minimum = calm_result.min_group
    assert minimum == SETTINGS["min_group"]
    for name in TABLES_READ_BY_SIZE:
        table = getattr(calm_result, name)
        few = table["n"] < minimum
        assert (table.loc[few, "reading"] == TOO_FEW).all(), name
        assert (table.loc[~few, "reading"] != TOO_FEW).all(), name
    # the pick zone has kinds of market with next to no selections in it
    assert (calm_result.families["n"] < minimum).any()
    assert (calm_result.pick_families["n"] < minimum).any()
    # the summary and the single selections are read as before
    assert (calm_result.summary["reading"] != TOO_FEW).all()
    assert (calm_result.selections["reading"] != TOO_FEW).all()


def test_every_group_reads_too_few_when_none_has_enough_cases(small: League) -> None:
    result = run_thermometer(small.enriched, small.oof, **{**SMALL, "min_group": 10**9})
    for name in TABLES_READ_BY_SIZE:
        table = getattr(result, name)
        assert not table.empty, name
        assert (table["reading"] == TOO_FEW).all(), name
    assert result.selections.empty
    assert (result.summary["reading"] != TOO_FEW).all()
    text = format_thermometer(result)
    legend = "(too few: fewer than 1000000000 cases"
    assert text.count(legend) == 4  # under the bands, kinds of market, picks, model


def test_the_report_names_the_smallest_group_it_reads(
    calm_result: Thermometer,
) -> None:
    text = format_thermometer(calm_result)
    assert f"at least {SETTINGS['min_group']} selections in the pick zone" in text
    assert f"(too few: fewer than {SETTINGS['min_group']} cases" in text


@pytest.mark.parametrize("name", TABLES_READ_BY_SIZE)
def test_a_row_that_is_too_few_in_any_table_brings_the_legend(
    calm_result: Thermometer, name: str
) -> None:
    quiet = replace(
        calm_result,
        **{
            t: getattr(calm_result, t).assign(reading=ABOUT_RIGHT)
            for t in TABLES_READ_BY_SIZE
        },
    )
    assert "(too few" not in format_thermometer(quiet)
    table = getattr(quiet, name)
    one = table.assign(reading=[TOO_FEW, *[ABOUT_RIGHT] * (len(table) - 1)])
    text = format_thermometer(replace(quiet, **{name: one}))
    assert text.count("(too few") == 1


def test_the_legend_for_too_few_appears_only_when_a_row_is_too_few() -> None:
    plain = pd.DataFrame({"reading": [ABOUT_RIGHT, UNCLEAR]})
    few = pd.DataFrame({"reading": [ABOUT_RIGHT, TOO_FEW]})
    assert rel._too_few_note(100, plain, plain) == []
    (note,) = rel._too_few_note(100, plain, few)
    assert "fewer than 100 cases" in note


def test_a_skewed_league_is_caught(skewed_result: Thermometer) -> None:
    selections = skewed_result.selections.set_index(["market_id", "selection"])
    generous = selections.loc[("OU:3.5", "under")]
    assert generous["reading"] == OVERRATED
    assert generous["actual"] < generous["expected"] - 0.10
    assert generous["limit_true"] > generous["limit_now"]
    assert generous["label"] == describe_selection("OU:3.5", "under", "Home", "Away")
    strict = selections.loc[("OU:1.5", "over")]
    assert strict["reading"] == UNDERRATED
    assert strict["actual"] > strict["expected"] + 0.05
    assert strict["limit_true"] < strict["limit_now"]
    assert len(flagged(skewed_result.selections)) >= 15
    kinds = skewed_result.families.set_index("family")
    assert (
        kinds.loc["OU", "gap"] < 0
    )  # the over/under markets of the pick zone fall short


def test_the_picks_of_a_skewed_league_win_less_than_the_market_promised(
    calm_result: Thermometer, skewed_result: Thermometer
) -> None:
    def picks_gap(result: Thermometer) -> float:
        summary = result.summary.set_index("scope")
        return float(summary.loc["market picks, all seasons", "gap"])

    assert picks_gap(skewed_result) < -0.02
    assert abs(picks_gap(calm_result)) < 0.02


def test_the_model_is_a_second_opinion_worth_having_where_the_market_is_wrong(
    skewed_result: Thermometer,
) -> None:
    second = skewed_result.second_opinion.set_index("agree")
    agree, disagree = second.loc["model agrees"], second.loc["model disagrees"]
    assert agree["actual"] > disagree["actual"] + 0.05
    opinions = skewed_result.opinions
    overall = opinions[opinions["family"] == "all"].iloc[0]
    assert overall["better"] == "model" and overall["diff"] < 0
    assert (opinions["better"] == "model").sum() >= 5


def test_the_model_adds_nothing_where_the_market_is_right(
    calm_result: Thermometer,
) -> None:
    overall = calm_result.opinions[calm_result.opinions["family"] == "all"].iloc[0]
    assert overall["better"] == "no clear difference"
    assert abs(overall["diff"]) < 0.001
    assert (calm_result.opinions["better"] != "market").all()


def test_the_audit_runs_every_part_when_it_has_predictions(
    calm_result: Thermometer,
) -> None:
    assert calm_result.stretch is not None
    assert calm_result.stretch.fits["season"].tolist() == [2022, 2023, 2024]
    assert set(calm_result.picks["variant"]) == {"market", "sheet"}
    assert calm_result.seasons["modelled"].tolist() == [0, 250, 250, 250]
    assert set(calm_result.second_opinion["agree"]) == {"model agrees"}
    assert set(calm_result.pick_bands["variant"]) == {"market", "sheet"}
    assert set(calm_result.pick_seasons["season"]) == {2021, 2022, 2023, 2024}
    assert not calm_result.prices.empty


def test_the_summary_keeps_the_picks_with_a_model_view_apart(
    calm_result: Thermometer,
) -> None:
    summary = calm_result.summary.set_index("scope")
    picks = calm_result.picks
    market = picks[picks["variant"] == "market"]
    seen = market[market["model_chance"].notna()]
    assert 0 < len(seen) < len(market)  # the model has no view of the first season
    assert summary.loc["market picks, all seasons", "n"] == len(market)
    row = summary.loc["market picks, matches with a model view"]
    assert row["n"] == len(seen)
    assert row["expected"] == pytest.approx(seen["probability"].mean())
    assert row["actual"] == pytest.approx(seen["won"].mean())
    sheet = picks[picks["variant"] == "sheet"]
    assert summary.loc["sheet picks (market and model agree)", "n"] == len(sheet)


def test_without_predictions_the_model_parts_are_left_out(
    market_only_result: Thermometer,
) -> None:
    result = market_only_result
    assert result.second_opinion.empty and result.opinions.empty
    assert result.stretch is None
    assert set(result.picks["variant"]) == {"market"}
    assert result.seasons["modelled"].sum() == 0
    assert not result.bands.empty


def test_the_audit_is_repeatable_for_a_seed(small: League) -> None:
    first = run_thermometer(small.enriched, small.oof, **{**SMALL, "seed": 1})
    again = run_thermometer(small.enriched, small.oof, **{**SMALL, "seed": 1})
    pd.testing.assert_frame_equal(first.summary, again.summary)
    pd.testing.assert_frame_equal(first.bands, again.bands)
    other = run_thermometer(small.enriched, small.oof, **{**SMALL, "seed": 2})
    assert (other.summary["gap_low"] != first.summary["gap_low"]).any()
    assert (other.summary["gap"] == first.summary["gap"]).all()  # only intervals move


def test_the_audit_can_start_late_and_skip_the_stretch_test(small: League) -> None:
    result = run_thermometer(
        small.enriched, small.oof, **{**SMALL, "first_season": 2022, "stretch": False}
    )
    assert result.stretch is None
    assert result.seasons["season"].tolist() == [2022, 2023]
    assert not result.second_opinion.empty


def test_the_audit_fits_rho_from_the_history_when_it_is_not_given(
    small: League,
) -> None:
    settings = {k: v for k, v in SMALL.items() if k != "rho"}
    result = run_thermometer(small.enriched, None, **settings)
    assert -1.0 < result.rho < 1.0
    assert result.rho != RHO


def test_the_audit_says_which_fixtures_the_prices_could_not_explain(
    small: League,
) -> None:
    odd = small.enriched.copy()
    for column, value in (
        ("avg_h", 20.0),
        ("avg_d", 1.11),
        ("avg_a", 20.0),
        ("avg_over25", 1.11),
        ("avg_under25", 9.0),
    ):
        odd.loc[:4, column] = value
    result = run_thermometer(odd, None, **SMALL)
    assert any("5 fixtures do not fit the avg prices" in note for note in result.notes)
    assert result.seasons["anchored"].sum() == len(odd) - 5


def test_a_model_that_cannot_be_calibrated_is_left_out_with_a_note(
    small: League,
) -> None:
    result = run_thermometer(
        small.enriched, small.oof, **{**SMALL, "min_calibration_matches": 5000}
    )
    assert any("The model's view is left out" in note for note in result.notes)
    assert result.stretch is None and result.second_opinion.empty
    assert not result.bands.empty  # the rest of the audit still ran


def test_a_stretch_test_without_a_development_slice_is_left_out_with_a_note(
    small: League,
) -> None:
    result = run_thermometer(
        small.enriched, small.oof, **{**SMALL, "test_from_season": 2000}
    )
    assert result.stretch is None
    assert any("The stretch test is left out" in note for note in result.notes)
    assert not result.second_opinion.empty


def test_the_audit_refuses_a_book_with_no_prices(small: League) -> None:
    with pytest.raises(ValueError, match="no match has a complete early"):
        run_thermometer(small.enriched, None, book="nobody", **SMALL)


def test_every_family_of_market_has_a_name() -> None:
    families = set(market_set().catalog["family"])
    assert families == set(FAMILY_NAMES)
    assert rel._family_label("1X2") == "1X2      match result"
    assert rel._family_label("ZZ") == "ZZ"


# --------------------------------------------------------------------------- #
# Reading the record
# --------------------------------------------------------------------------- #
def gap_row(
    expected: float, actual: float, low: float, high: float, **extra: object
) -> dict[str, object]:
    gap = actual - expected
    reading = _reading(gap, low, high)
    return {
        "n": 1000,
        "expected": expected,
        "actual": actual,
        "gap": gap,
        "gap_low": low,
        "gap_high": high,
        "reading": reading,
        **extra,
    }


def fake_bands(
    off: dict[int, tuple[float, float, float, float]] | None = None,
) -> pd.DataFrame:
    """Ten bands that read about right, except those given as band: (e, a, low, high)."""
    rows = []
    for band in range(10):
        centre = band / 10 + 0.05
        expected, actual, low, high = (off or {}).get(
            band, (centre, centre, -0.005, 0.005)
        )
        rows.append(
            {"band": band, "label": band_label(band)}
            | gap_row(expected, actual, low, high)
        )
    return pd.DataFrame(rows)


def fake_selections(*rows: tuple[str, float, float, float, float]) -> pd.DataFrame:
    """Selections as ``(label, expected, actual, low, high)``."""
    columns = [
        "label",
        "market_id",
        "selection",
        "family",
        *GAP_COLUMNS,
        *LIMIT_COLUMNS,
    ]
    frame = pd.DataFrame(
        [
            {"label": label, "market_id": "X", "selection": "x", "family": "X"}
            | gap_row(e, a, low, high)
            for label, e, a, low, high in rows
        ],
        columns=columns,
    )
    return frame.assign(
        refund=0.0,
        limit_now=1.04 / frame["expected"],
        limit_true=1.04 / frame["actual"],
    )


def fake_prices(*rows: dict[str, object]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "variant": "market",
        "market_id": "1X2",
        "picks": 12,
        "priced": 12,
        "expected": 0.75,
        "actual": 0.75,
        "mean_edge": -0.05,
        "roi": 0.0,
        "roi_low": -0.1,
        "roi_high": 0.1,
        "at_limit": 0,
        "at_limit_hit": np.nan,
        "at_limit_roi": np.nan,
        "at_limit_roi_low": np.nan,
        "at_limit_roi_high": np.nan,
    }
    return pd.DataFrame(
        [{**defaults, **row} for row in rows], columns=list(PRICE_COLUMNS)
    )


def fake_second(
    agree: tuple[float, float, float, float],
    disagree: tuple[float, float, float, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"agree": "model agrees"} | gap_row(*agree),
            {"agree": "model disagrees"} | gap_row(*disagree),
        ]
    )


def fake_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            gap_row(
                0.80,
                0.80,
                -0.005,
                0.005,
                scope="board, chance 60% and up (every selection)",
            ),
            gap_row(0.76, 0.75, -0.03, 0.01, scope="market picks, all seasons"),
            gap_row(
                0.76, 0.78, -0.01, 0.05, scope="sheet picks (market and model agree)"
            ),
        ]
    )


def fake(base: Thermometer, **changes: Any) -> Thermometer:
    """The finished audit with hand-made tables, to read each line of the verdict."""
    plain: dict[str, Any] = {
        "summary": fake_summary(),
        "bands": fake_bands(),
        "selections": fake_selections(),
        "prices": fake_prices(),
        "second_opinion": pd.DataFrame(columns=["agree", *GAP_COLUMNS]),
        "opinions": pd.DataFrame(columns=["family", "better"]),
        "stretch": None,
    }
    return replace(base, **{**plain, **changes})


def test_the_verdict_opens_with_the_board_and_the_picks(
    calm_result: Thermometer,
) -> None:
    lines = verdict(fake(calm_result))
    assert lines[0].startswith(
        "The board's pick zone (60% and up): expected 80.0%, actual 80.0% over 1,000 selections"
    )
    assert lines[0].endswith("the chances come true.")
    assert lines[1].startswith(
        "The replayed picks, chosen on the market's chance: expected 76.0%"
    )
    assert lines[1].endswith("too close to call.")
    assert lines[2].startswith(
        "The picks the live sheet lists (the model must agree too)"
    )


def test_the_verdict_names_only_the_bands_from_the_pick_zone_up(
    calm_result: Thermometer,
) -> None:
    below = verdict(
        fake(calm_result, bands=fake_bands({2: (0.25, 0.15, -0.14, -0.06)}))
    )
    assert "No chance band from 60% and up is clearly off." in below
    assert not any(line.startswith("Chance bands that are off") for line in below)
    above = verdict(
        fake(
            calm_result,
            bands=fake_bands(
                {8: (0.85, 0.80, -0.07, -0.03), 9: (0.95, 0.99, 0.02, 0.04)}
            ),
        )
    )
    assert (
        "Chance bands that are off: 80-90% (expected 85.0%, actual 80.0%, overrated); "
        "90-100% (expected 95.0%, actual 99.0%, underrated)."
    ) in above


OFF = (
    ("Under 3.5 goals", 0.75, 0.57, -0.20, -0.15),
    ("Over 1.5 goals", 0.76, 0.88, 0.08, 0.15),
    ("Under 2.5 goals", 0.66, 0.50, -0.20, -0.10),
    ("Home to win", 0.70, 0.70, -0.01, 0.01),
)


def test_the_verdict_names_the_selections_whose_limits_are_off(
    calm_result: Thermometer,
) -> None:
    lines = verdict(fake(calm_result, selections=fake_selections(*OFF)))
    assert "Limits too strict for: Over 1.5 goals (expected 76%, actual 88%)." in lines
    assert (
        "Limits too generous for: Under 3.5 goals (expected 75%, actual 57%); "
        "Under 2.5 goals (expected 66%, actual 50%)."
    ) in lines
    caution = [line for line in lines if "look off by chance alone" in line]
    assert len(caution) == 1 and caution[0].startswith("About 4 selections were tested")


def test_the_verdict_lists_at_most_three_selections_of_each_kind(
    calm_result: Thermometer,
) -> None:
    many = [(f"Under {i} goals", 0.75, 0.60 - i / 100, -0.2, -0.1) for i in range(5)]
    lines = verdict(fake(calm_result, selections=fake_selections(*many)))
    generous = next(line for line in lines if line.startswith("Limits too generous"))
    assert generous.count("expected") == 3
    assert (
        "Under 4 goals" in generous and "Under 2 goals" in generous
    )  # the worst three
    assert "Under 1 goals" not in generous and "Under 0 goals" not in generous
    assert generous.index("Under 4 goals") < generous.index(
        "Under 2 goals"
    )  # worst first
    over = [(f"Over {i} goals", 0.60, 0.70 + i / 100, 0.05, 0.15) for i in range(5)]
    lines = verdict(fake(calm_result, selections=fake_selections(*over)))
    strict = next(line for line in lines if line.startswith("Limits too strict"))
    assert strict.count("expected") == 3
    assert "Over 4 goals" in strict and "Over 2 goals" in strict
    assert "Over 1 goals" not in strict and "Over 0 goals" not in strict
    assert strict.index("Over 4 goals") < strict.index(
        "Over 2 goals"
    )  # strictest first


def test_the_off_table_lists_eight_selections_of_each_kind_and_counts_the_rest() -> (
    None
):
    many = [(f"Over {i} goals", 0.60, 0.70 + i / 100, 0.05, 0.15) for i in range(11)]
    lines = rel._off_lines(fake_selections(*many))
    listed = [line for line in lines if line.strip().startswith("Over ")]
    assert len(listed) == 8
    assert (
        "Over 10 goals" in listed[0] and "Over 3 goals" in listed[-1]
    )  # strictest first
    assert "      ... and 3 more in selections.csv" in lines
    assert "      none" in lines  # no selection is too generous
    few = rel._off_lines(fake_selections(*many[:8]))
    assert not any("more in selections.csv" in line for line in few)


def test_the_verdict_says_when_no_selection_is_off(calm_result: Thermometer) -> None:
    lines = verdict(fake(calm_result))
    assert "No single selection has limits that are clearly off." in lines
    assert not any("look off by chance alone" in line for line in lines)
    assert not any("cancel" in line for line in lines)


def test_the_verdict_warns_that_bands_can_look_right_while_selections_are_off(
    calm_result: Thermometer,
) -> None:
    selections = fake_selections(*OFF)
    right = verdict(fake(calm_result, selections=selections))
    assert sum("errors in opposite directions cancel" in line for line in right) == 1
    wrong = verdict(
        fake(
            calm_result,
            selections=selections,
            bands=fake_bands({8: (0.85, 0.80, -0.07, -0.03)}),
        )
    )
    assert not any("cancel" in line for line in wrong)  # the bands already show it


def test_the_verdict_reads_real_prices(calm_result: Thermometer) -> None:
    prices = fake_prices(
        {"roi": 0.034, "roi_low": -0.294, "roi_high": 0.252},
        {
            "market_id": "OU:2.5",
            "priced": 145,
            "roi": -0.169,
            "roi_low": -0.274,
            "roi_high": -0.066,
            "at_limit": 10,
            "at_limit_hit": 0.8,
            "at_limit_roi": 0.05,
            "at_limit_roi_low": -0.2,
            "at_limit_roi_high": 0.3,
        },
        {"market_id": "BTTS", "roi": 0.2, "roi_low": 0.1, "roi_high": 0.3},
        {"variant": "sheet", "market_id": "1X2", "roi": 0.9},
    )
    lines = verdict(fake(calm_result, prices=prices))
    assert (
        "At b365 prices, none of 12 1X2 market picks reached their limit; flat stakes "
        "on all of them cannot be told apart from break-even (+3.4%, 95% -29.4 to +25.2)."
    ) in lines
    assert (
        "At b365 prices, 10 of 145 OU:2.5 market picks reached their limit; flat stakes "
        "on all of them lost money (-16.9%, 95% -27.4 to -6.6); the ones at or above "
        "the limit returned +5.0%."
    ) in lines
    assert any(
        "BTTS market picks reached" in line and "made money" in line for line in lines
    )
    assert not any("sheet picks reached" in line for line in lines)  # market picks only
    assert sum(line.startswith("Accuracy is not profit") for line in lines) == 1
    bare = verdict(fake(calm_result))
    assert not any("Accuracy is not profit" in line for line in bare)


@pytest.mark.parametrize(
    ("agree", "disagree", "reading"),
    [
        (
            (0.78, 0.80, 0.01, 0.03),
            (0.70, 0.58, -0.20, -0.05),
            "do better than the rest",
        ),
        (
            (0.78, 0.60, -0.25, -0.12),
            (0.70, 0.72, 0.00, 0.04),
            "do worse than the rest",
        ),
        ((0.78, 0.78, -0.02, 0.02), (0.70, 0.70, -0.03, 0.03), "filters nothing"),
    ],
)
def test_the_verdict_reads_whether_the_models_agreement_filters_the_picks(
    calm_result: Thermometer,
    agree: tuple[float, float, float, float],
    disagree: tuple[float, float, float, float],
    reading: str,
) -> None:
    lines = verdict(fake(calm_result, second_opinion=fake_second(agree, disagree)))
    line = next(line for line in lines if line.startswith("Where the model also says"))
    assert f"the picks won {agree[1]:.1%} (expected {agree[0]:.1%})" in line
    assert f"where it did not, {disagree[1]:.1%} (expected {disagree[0]:.1%})" in line
    assert reading in line


def test_the_verdict_needs_both_sides_of_the_second_opinion(
    calm_result: Thermometer,
) -> None:
    only_yes = fake_second((0.78, 0.80, 0.01, 0.03), (0.7, 0.7, 0.0, 0.0)).iloc[:1]
    lines = verdict(fake(calm_result, second_opinion=only_yes))
    assert not any(line.startswith("Where the model also says") for line in lines)


def test_the_verdict_counts_the_kinds_of_market_each_side_wins(
    calm_result: Thermometer,
) -> None:
    opinions = pd.DataFrame(
        {
            "family": ["A", "B", "C", "D", "all"],
            "better": ["model", "model", "market", "no clear difference", "model"],
        }
    )
    lines = verdict(fake(calm_result, opinions=opinions))
    assert (
        "Model against market, Brier score over every selection: the model is better in "
        "2 kinds of market and the market in 1; overall: model."
    ) in lines


def test_the_verdict_ends_with_the_stretch_test_when_it_ran(
    calm_result: Thermometer,
) -> None:
    ran = verdict(fake(calm_result, stretch=calm_result.stretch))
    assert any(
        line.startswith("The model's spread: the fitted stretch power") for line in ran
    )
    assert not any("stretch power" in line for line in verdict(fake(calm_result)))


# --------------------------------------------------------------------------- #
# The report and the files
# --------------------------------------------------------------------------- #
def test_the_report_has_every_section(calm_result: Thermometer) -> None:
    text = format_thermometer(calm_result)
    for title in (
        "THERMOMETER: do the chances on the pick sheet come true?",
        "1. THE BOARD",
        "2. THE PICK ZONE (chance 60% and up), BY KIND OF MARKET",
        "3. SINGLE SELECTIONS WHOSE LIMITS ARE CLEARLY OFF",
        "4. THE PICKS THE SHEET RULES CHOOSE",
        "5. REAL PRICES (b365, early;",
        "6. THE MODEL'S SECOND OPINION",
        "7. THE STRETCH TEST",
        "WHAT THIS MEANS",
    ):
        assert title in text
    assert "Replayed 1,000 matches, seasons 2021 to 2024." in text
    assert "early market average prices" in text and "Dixon-Coles rho -0.060" in text
    assert (
        "chance 60%+, limit 1.30+, margin 4%, up to 3 a match, one per aspect" in text
    )
    assert "Model weight in the sheet's chance: 0.00." in text
    assert "0-10%" in text and "90-100%" in text
    assert "limit now -> true" in text
    assert text.endswith(verdict(calm_result)[-1])


def test_the_report_names_the_selections_that_are_off(
    skewed_result: Thermometer,
) -> None:
    text = format_thermometer(skewed_result)
    assert "Reality falls short of the board (limits too generous):" in text
    assert "Reality beats the board (limits too strict):" in text
    assert "Under 3.5 goals" in text and "Over 1.5 goals" in text
    assert "Limits too generous for: " in text


def test_the_report_says_what_is_missing_without_a_model(
    market_only_result: Thermometer,
) -> None:
    text = format_thermometer(market_only_result)
    assert "No model view: run python -m src.train for the predictions." in text
    assert "Not run (needs the walk-forward predictions)." in text
    assert "model agrees" not in text


def test_the_report_lists_the_notes(calm_result: Thermometer) -> None:
    text = format_thermometer(replace(calm_result, notes=("A fixture was left out.",)))
    assert "Notes:\n  - A fixture was left out." in text
    assert "Notes:" not in format_thermometer(calm_result)


def test_the_audit_is_saved_as_a_report_and_tables(
    calm_result: Thermometer, tmp_path: Path
) -> None:
    out = tmp_path / "audit"
    paths = save_thermometer(calm_result, out)
    assert sorted(path.name for path in paths) == sorted(
        [
            "report.txt",
            "picks.parquet",
            *(
                f"{name}.csv"
                for name in (
                    "seasons",
                    "summary",
                    "bands",
                    "families",
                    "selections",
                    "pick_bands",
                    "pick_families",
                    "pick_seasons",
                    "second_opinion",
                    "opinions",
                    "prices",
                    "stretch_fits",
                    "stretch_table",
                    "stretch_spread",
                )
            ),
        ]
    )
    assert all(path.parent == out and path.exists() for path in paths)
    assert (out / "report.txt").read_text() == format_thermometer(calm_result) + "\n"
    assert len(pd.read_csv(out / "bands.csv")) == len(calm_result.bands) == 10
    picks = pd.read_parquet(out / "picks.parquet")
    assert list(picks.columns) == list(PICK_COLUMNS)
    assert len(picks) == len(calm_result.picks)
    stretch = calm_result.stretch
    assert stretch is not None
    tables = {
        "seasons": calm_result.seasons,
        "summary": calm_result.summary,
        "bands": calm_result.bands,
        "families": calm_result.families,
        "selections": calm_result.selections,
        "pick_bands": calm_result.pick_bands,
        "pick_families": calm_result.pick_families,
        "pick_seasons": calm_result.pick_seasons,
        "second_opinion": calm_result.second_opinion,
        "opinions": calm_result.opinions,
        "prices": calm_result.prices,
        "stretch_fits": stretch.fits,
        "stretch_table": stretch.table,
        "stretch_spread": stretch.spread,
    }
    for name, table in tables.items():
        saved = pd.read_csv(out / f"{name}.csv")
        assert list(saved.columns) == list(table.columns), name  # no index column
        assert len(saved) == len(table), name


def test_the_saved_files_of_a_market_only_audit_have_no_stretch_tables(
    market_only_result: Thermometer, tmp_path: Path
) -> None:
    paths = save_thermometer(market_only_result, tmp_path)
    assert not [path for path in paths if path.name.startswith("stretch")]
    assert (tmp_path / "second_opinion.csv").exists()


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #
@pytest.fixture
def inputs(calm: League, tmp_path: Path) -> tuple[Path, Path]:
    enriched, oof = tmp_path / "enriched.parquet", tmp_path / "oof.parquet"
    calm.enriched.to_parquet(enriched, index=False)
    calm.oof.to_parquet(oof, index=False)
    return enriched, oof


def command(inputs: tuple[Path, Path], out: Path, *extra: str) -> list[str]:
    enriched, oof = inputs
    return [
        "--enriched",
        str(enriched),
        "--oof",
        str(oof),
        "--output-dir",
        str(out),
        "--rho=-0.06",
        "--min-group",
        "60",
        "--resamples",
        "100",
        *extra,
    ]


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_audits_reports_and_saves(
    inputs: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    out = tmp_path / "audit"
    arguments = command(inputs, out, "--weight", "0.25", "--model-first-season", "2023")
    with caplog.at_level(logging.INFO):
        assert main(arguments) == 0
    assert "THERMOMETER" in caplog.text and "WHAT THIS MEANS" in caplog.text
    assert "Wrote" in caplog.text
    report = (out / "report.txt").read_text()
    assert "Model weight in the sheet's chance: 0.25." in report
    assert "6. THE MODEL'S SECOND OPINION" in report
    # --min-group 60 (the default is 100) reaches the audit and its report
    assert "at least 60 selections in the pick zone" in report
    assert "(too few: fewer than 60 cases" in report
    assert (out / "stretch_table.csv").exists() and (out / "picks.parquet").exists()
    seasons = pd.read_csv(out / "seasons.csv")
    assert seasons["modelled"].tolist() == [0, 0, 250, 250]


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_can_skip_the_model_and_start_late(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "market"
    assert main(command(inputs, out, "--market-only", "--first-season", "2024")) == 0
    assert pd.read_csv(out / "seasons.csv")["season"].tolist() == [2024]
    assert "No model view" in (out / "report.txt").read_text()
    assert not (out / "stretch_table.csv").exists()


@pytest.mark.usefixtures("isolated_logging")
def test_a_market_only_audit_does_not_read_the_blend_file(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    blend = tmp_path / "blend.json"
    blend.write_text('{"schema_version": 1, "model_weight": 0.35}', encoding="utf-8")
    out = tmp_path / "market_only"
    arguments = command(inputs, out, "--market-only", "--blend", str(blend))
    assert main([*arguments, "--first-season", "2024"]) == 0
    report = (out / "report.txt").read_text()
    assert "Model weight in the sheet's chance: 0.00." in report


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_can_skip_only_the_stretch_test(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "no_stretch"
    arguments = command(inputs, out, "--no-stretch", "--first-season", "2023")
    arguments += ["--weight", "0", "--model-first-season", "2023"]
    assert main(arguments) == 0
    report = (out / "report.txt").read_text()
    assert "Not run (needs the walk-forward predictions)." in report
    assert "model agrees" in report
    assert not (out / "stretch_table.csv").exists()


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_reads_the_weight_from_the_blend_file(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    blend = tmp_path / "blend.json"
    blend.write_text('{"schema_version": 1, "model_weight": 0.35}', encoding="utf-8")
    out = tmp_path / "blended"
    arguments = command(inputs, out, "--blend", str(blend), "--first-season", "2023")
    assert main([*arguments, "--model-first-season", "2023", "--no-stretch"]) == 0
    assert (
        "Model weight in the sheet's chance: 0.35." in (out / "report.txt").read_text()
    )


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_takes_the_book_the_snapshot_and_the_bookmakers(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "pinnacle"
    arguments = command(inputs, out, "--market-only", "--first-season", "2024")
    arguments += ["--book", "ps", "--snapshot", "close", "--bet-at", "max", "b365"]
    assert main(arguments) == 0
    report = (out / "report.txt").read_text()
    assert "from the close Pinnacle prices" in report
    assert "5. REAL PRICES (max or b365, close;" in report


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_takes_the_sheets_rules(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "rules"
    arguments = command(inputs, out, "--market-only", "--first-season", "2024")
    arguments += ["--min-probability", "0.7", "--min-odds", "1.2", "--margin", "0.02"]
    arguments += ["--per-match", "2"]
    assert main(arguments) == 0
    assert (
        "chance 70%+, limit 1.20+, margin 2%, up to 2 a match"
        in (out / "report.txt").read_text()
    )
    picks = pd.read_parquet(out / "picks.parquet")
    assert (picks["probability"] >= 0.7).all()
    assert picks.groupby("match_id").size().max() <= 2


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_runs_without_predictions_when_the_file_is_missing(
    inputs: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    enriched, _ = inputs
    out = tmp_path / "no_oof"
    arguments = [
        "--enriched",
        str(enriched),
        "--oof",
        str(tmp_path / "missing.parquet"),
        "--output-dir",
        str(out),
        "--rho=-0.06",
        "--first-season",
        "2024",
        "--resamples",
        "50",
    ]
    with caplog.at_level(logging.WARNING):
        assert main(arguments) == 0
    assert "the model parts are skipped" in caplog.text
    assert "No model view" in (out / "report.txt").read_text()


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_names_the_step_to_run_when_the_matches_are_missing(
    inputs: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, oof = inputs
    with caplog.at_level(logging.ERROR):
        assert (
            main(["--enriched", str(tmp_path / "no.parquet"), "--oof", str(oof)]) == 1
        )
    assert "python -m src.enrich" in caplog.text


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_fails_cleanly_on_unusable_data(
    inputs: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    enriched, _ = inputs
    pd.read_parquet(enriched).drop(columns="date").to_parquet(enriched, index=False)
    out = tmp_path / "broken"
    with caplog.at_level(logging.ERROR):
        assert main(command(inputs, out, "--market-only")) == 1
    assert "Cannot run the thermometer" in caplog.text and "date" in caplog.text
    assert not (out / "report.txt").exists()
    caplog.clear()
    wrong_book = command(inputs, tmp_path / "nobody", "--market-only", "--book", "ps")
    pd.read_parquet(enriched).assign(date="2024-01-01").drop(
        columns=[c for c in pd.read_parquet(enriched) if c.startswith("ps")]
    ).to_parquet(enriched, index=False)
    with caplog.at_level(logging.ERROR):
        assert main(wrong_book) == 1
    assert "no match has a complete early" in caplog.text


@pytest.mark.usefixtures("isolated_logging")
@pytest.mark.parametrize(
    "error", [KeyError("home_goals"), ValueError("no rates"), OSError("disk full")]
)
def test_the_command_reports_the_errors_it_knows_and_exits_with_one(
    inputs: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    def broken(*args: object, **kwargs: object) -> Thermometer:
        raise error

    monkeypatch.setattr(rel, "run_thermometer", broken)
    out = tmp_path / "broken"
    with caplog.at_level(logging.ERROR):
        assert main(command(inputs, out, "--market-only")) == 1
    assert "Cannot run the thermometer" in caplog.text
    assert not (out / "report.txt").exists()


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_takes_the_weight_it_is_given_over_the_blend_file(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    blend = tmp_path / "blend.json"
    blend.write_text('{"schema_version": 1, "model_weight": 0.35}', encoding="utf-8")
    out = tmp_path / "given"
    arguments = command(inputs, out, "--blend", str(blend), "--weight", "0.4")
    arguments += ["--first-season", "2023", "--model-first-season", "2023"]
    assert main([*arguments, "--no-stretch"]) == 0
    report = (out / "report.txt").read_text()
    assert "Model weight in the sheet's chance: 0.40." in report


def test_the_command_rejects_settings_that_cannot_work(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for arguments, complaint in (
        (["--resamples", "0"], "--resamples must be at least 1"),
        (["--min-group", "0"], "--min-group must be at least 1"),
        (["--weight", "1.5"], "--weight must be between 0 and 1"),
        (["--weight", "-0.1"], "--weight must be between 0 and 1"),
        (["--book", "max"], "invalid choice"),
        (["--snapshot", "late"], "invalid choice"),
        (["--bet-at", "nobody"], "invalid choice"),
        (["--demargin", "additive"], "invalid choice"),
    ):
        with pytest.raises(SystemExit):
            rel._parse_args(arguments)
        assert complaint in capsys.readouterr().err


def test_the_command_defaults_match_the_live_sheet() -> None:
    args = rel._parse_args([])
    live = PickConfig()
    assert (args.min_probability, args.min_odds, args.margin, args.per_match) == (
        live.min_probability,
        live.min_odds,
        live.margin,
        live.per_match,
    )
    assert (args.book, args.snapshot, args.bet_at) == ("avg", "early", ["b365"])
    assert args.weight is None and args.rho is None and not args.market_only
