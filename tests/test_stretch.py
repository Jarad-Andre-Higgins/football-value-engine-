"""Tests for the stretch test: does undoing the model's compression give it a say?

Three simulated leagues (``tests.test_reliability.make_league``) have a known answer:

* *informed*: the market's prices carry a lot of noise and the model is right, so the
  model adds information and the test must say so;
* *exact*: the market's prices are the truth and the model is noisy, so nothing can be
  added and the test must say that;
* *compressed*: the model's forecasts are the truth raised to the power 1/1.6, a
  photograph with too little contrast, and the fitted stretch must find 1.6.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import walk_forward_probabilities
from src.dixon_coles import score_matrix
from src.evaluate import MIN_RATE
from src.stretch import (
    STRETCH_BOUNDS,
    Stretch,
    StretchResult,
    _outcome_probabilities,
    _result_index,
    closing_view,
    fit_stretch,
    stretch_lines,
    stretch_report,
    stretch_verdict,
    walk_forward_rates,
)
from tests.test_reliability import League, make_league

SETTINGS = {"first_season": 2022, "min_calibration_matches": 200}
REPORT = {**SETTINGS, "test_from_season": 2024, "n_resamples": 300}
CHANCES = ["p_home", "p_draw", "p_away", "p_over", "p_under"]
TABLE_COLUMNS = [
    "market",
    "variant",
    "slice",
    "n",
    "weight",
    "market_loss",
    "model_loss",
    "blend_loss",
    "gain",
    "gain_low",
    "gain_high",
]


@pytest.fixture(scope="module")
def informed() -> League:
    """A noisy market and a model that knows the truth."""
    return make_league(per_season=500, market_noise=0.30, seed=11)


@pytest.fixture(scope="module")
def exact() -> League:
    """A market that is the truth and a noisy model."""
    return make_league(per_season=400, predict_noise=0.15, seed=13)


@pytest.fixture(scope="module")
def compressed() -> League:
    """A model whose forecasts are too close together by a power of 1.6."""
    return make_league(per_season=400, market_noise=0.15, compress=1.6, seed=12)


@pytest.fixture(scope="module")
def small() -> League:
    return make_league(seasons=(2021, 2022, 2023), per_season=80, seed=7)


@pytest.fixture(scope="module")
def informed_report(informed: League) -> StretchResult:
    return stretch_report(informed.oof, informed.enriched, **REPORT)


@pytest.fixture(scope="module")
def exact_report(exact: League) -> StretchResult:
    return stretch_report(exact.oof, exact.enriched, **REPORT)


@pytest.fixture(scope="module")
def compressed_report(compressed: League) -> StretchResult:
    return stretch_report(compressed.oof, compressed.enriched, **REPORT)


# --------------------------------------------------------------------------- #
# The power
# --------------------------------------------------------------------------- #
def simulate(
    n: int, power: float, seed: int = 0, spread: float = 0.3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forecasts that are the truth to the power 1/``power``, and the goals drawn from it."""
    rng = np.random.default_rng(seed)
    log_home = rng.normal(np.log(1.45), spread, n)
    log_away = rng.normal(np.log(1.15), spread, n)
    return (
        np.exp(log_home / power),
        np.exp(log_away / power),
        rng.poisson(np.exp(log_home)),
        rng.poisson(np.exp(log_away)),
    )


@pytest.mark.parametrize("power", [1.0, 1.5, 1.6])
def test_fit_stretch_finds_the_power_the_goals_were_drawn_with(power: float) -> None:
    fit = fit_stretch(*simulate(20_000, power))
    assert fit.se < 0.03
    assert abs(fit.value - power) < 4 * fit.se


def test_fit_stretch_ignores_the_scale_of_the_predictions() -> None:
    home, away, goals_home, goals_away = simulate(5_000, 1.4)
    plain = fit_stretch(home, away, goals_home, goals_away)
    tripled = fit_stretch(3.0 * home, 3.0 * away, goals_home, goals_away)
    assert tripled.value == pytest.approx(plain.value, abs=1e-5)
    assert tripled.se == pytest.approx(plain.se, rel=1e-5)


def test_fit_stretch_is_surer_of_itself_with_more_matches() -> None:
    few = fit_stretch(*simulate(2_000, 1.5)).se
    many = fit_stretch(*simulate(20_000, 1.5)).se
    assert many < few / 2


def test_fit_stretch_stays_within_its_bounds() -> None:
    low, high = STRETCH_BOUNDS
    rng = np.random.default_rng(1)
    n = 20_000
    log_home, log_away = rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)
    no_signal = fit_stretch(
        np.exp(log_home), np.exp(log_away), rng.poisson(1.3, n), rng.poisson(1.1, n)
    )
    assert no_signal.value == pytest.approx(low, abs=1e-3)
    far_too_flat = fit_stretch(
        np.exp(log_home),
        np.exp(log_away),
        rng.poisson(1.3 * np.exp(6 * log_home)),
        rng.poisson(1.1 * np.exp(6 * log_away)),
    )
    assert far_too_flat.value == pytest.approx(high, abs=1e-3)


def test_fit_stretch_counts_a_zero_prediction_as_the_smallest_rate() -> None:
    home, away, goals_home, goals_away = simulate(500, 1.3)
    zero = fit_stretch(np.r_[0.0, home[1:]], away, goals_home, goals_away)
    smallest = fit_stretch(np.r_[MIN_RATE, home[1:]], away, goals_home, goals_away)
    assert np.isfinite(zero.value) and np.isfinite(zero.se)
    assert zero == smallest


def test_fit_stretch_of_equal_predictions_is_one_without_an_error_bar() -> None:
    fit = fit_stretch([1.2] * 10, [1.1] * 10, [1, 0, 2, 1, 1, 0, 3, 1, 0, 2], [0] * 10)
    assert fit.value == 1.0 and np.isnan(fit.se)


def test_fit_stretch_rejects_data_it_cannot_fit() -> None:
    with pytest.raises(ValueError, match="no goals were scored"):
        fit_stretch([1.2, 1.4], [1.1, 1.0], [0, 0], [0, 0])
    with pytest.raises(ValueError, match="one prediction and one score per match"):
        fit_stretch([1.2, 1.4], [1.1, 1.0], [1, 0, 2], [0, 1])
    with pytest.raises(ValueError, match="one prediction and one score per match"):
        fit_stretch([], [], [], [])
    with pytest.raises(ValueError, match="one prediction and one score per match"):
        fit_stretch([[1.2, 1.4]], [[1.1, 1.0]], [[1, 0]], [[0, 1]])


# --------------------------------------------------------------------------- #
# The model's rates, season by season
# --------------------------------------------------------------------------- #
def test_plain_rates_are_the_backtests_calibrated_model(compressed: League) -> None:
    rates, fits = walk_forward_rates(compressed.oof, compressed.results, **SETTINGS)
    probabilities, calibrations = walk_forward_probabilities(
        compressed.oof, compressed.results, **SETTINGS
    )
    columns = ["season", "calibrated_on", "matches", "scale_home", "scale_away", "rho"]
    pd.testing.assert_frame_equal(fits[columns], calibrations[columns])
    chances = _outcome_probabilities(rates)
    theirs = probabilities.set_index(["match_id", "market_id", "selection"])[
        "probability"
    ]
    for column, market, selection in (
        ("p_home", "1X2", "home"),
        ("p_draw", "1X2", "draw"),
        ("p_away", "1X2", "away"),
        ("p_over", "OU:2.5", "over"),
        ("p_under", "OU:2.5", "under"),
    ):
        ours = theirs.xs((market, selection), level=("market_id", "selection"))
        np.testing.assert_allclose(chances.loc[ours.index, column], ours, atol=1e-12)
    assert (fits["stretch"] == 1.0).all() and fits["stretch_se"].isna().all()


def test_the_fits_name_the_seasons_and_what_each_was_calibrated_on(
    compressed: League,
) -> None:
    rates, fits = walk_forward_rates(
        compressed.oof, compressed.results, stretch=True, **SETTINGS
    )
    assert list(fits.columns) == [
        "season",
        "calibrated_on",
        "matches",
        "stretch",
        "stretch_se",
        "scale_home",
        "scale_away",
        "rho",
    ]
    assert fits["season"].tolist() == [2022, 2023, 2024]
    assert fits["calibrated_on"].tolist() == [400, 800, 1200]  # the seasons before each
    assert fits["matches"].tolist() == [400, 400, 400]
    assert list(rates.columns) == ["match_id", "season", "lam_home", "lam_away", "rho"]
    assert len(rates) == 1200
    assert rates["rho"].nunique() == 3  # one rho per season


def test_stretching_gives_a_compressed_model_back_its_spread(
    compressed: League,
) -> None:
    plain, _ = walk_forward_rates(compressed.oof, compressed.results, **SETTINGS)
    stretched, fits = walk_forward_rates(
        compressed.oof, compressed.results, stretch=True, **SETTINGS
    )
    assert fits["stretch"].between(1.3, 1.9).all()  # the truth is 1.6
    assert (fits["stretch_se"] > 0.0).all()
    # the true goal rates have a log spread of 0.30; the compressed model shows 0.30 / 1.6
    assert np.log(plain["lam_home"]).std() < 0.21
    assert abs(np.log(stretched["lam_home"]).std() - 0.30) < 0.05
    assert abs(np.log(stretched["lam_away"]).std() - 0.30) < 0.05
    # inside a season the ranking of the matches does not change, only its contrast
    assert plain["match_id"].equals(stretched["match_id"])
    for season in (2022, 2023, 2024):
        this = (plain["season"] == season).to_numpy()
        ranks = plain.loc[this, "lam_home"].rank()
        assert ranks.corr(stretched.loc[this, "lam_home"].rank()) == pytest.approx(1.0)


@pytest.mark.parametrize("stretch", [False, True])
def test_a_season_is_never_forecast_with_its_own_goals(
    compressed: League, stretch: bool
) -> None:
    base, _ = walk_forward_rates(
        compressed.oof, compressed.results, stretch=stretch, **SETTINGS
    )
    season = compressed.enriched["season"].to_numpy()
    last = compressed.results.copy()
    last.loc[season == 2024, "home_goals"] += 1.0
    after, _ = walk_forward_rates(compressed.oof, last, stretch=stretch, **SETTINGS)
    pd.testing.assert_frame_equal(after, base)  # not even its own season moved
    first = compressed.results.copy()
    first.loc[season == 2022, "home_goals"] += 1.0
    moved, _ = walk_forward_rates(compressed.oof, first, stretch=stretch, **SETTINGS)
    until = moved["season"] <= 2022
    pd.testing.assert_frame_equal(moved[until], base[until])
    assert not np.allclose(moved.loc[~until, "lam_home"], base.loc[~until, "lam_home"])


def test_rates_can_start_at_a_later_season(compressed: League) -> None:
    rates, fits = walk_forward_rates(
        compressed.oof,
        compressed.results,
        first_season=2023,
        min_calibration_matches=200,
    )
    assert set(rates["season"]) == {2023, 2024}
    assert fits["season"].tolist() == [2023, 2024]


def test_matches_without_a_score_or_a_prediction_get_no_rate(small: League) -> None:
    results = small.results.copy()
    results.loc[100, "home_goals"] = np.nan
    oof = small.oof.copy()
    oof.loc[101, "pred_away_xg"] = np.nan
    rates, _ = walk_forward_rates(
        oof, results, first_season=2022, min_calibration_matches=50
    )
    missing = {small.enriched.loc[100, "match_id"], small.enriched.loc[101, "match_id"]}
    assert not missing & set(rates["match_id"])
    assert len(rates) == 160 - len(missing)


def test_rates_reject_unusable_input(small: League) -> None:
    oof, results = small.oof, small.results
    settings = {"first_season": 2022, "min_calibration_matches": 50}
    with pytest.raises(ValueError, match="out-of-fold predictions is missing columns"):
        walk_forward_rates(oof.drop(columns="season"), results, **settings)
    with pytest.raises(ValueError, match="results is missing columns"):
        walk_forward_rates(oof, results.drop(columns="home_goals"), **settings)
    with pytest.raises(ValueError, match="predictions repeat a match"):
        walk_forward_rates(pd.concat([oof, oof.iloc[:1]]), results, **settings)
    with pytest.raises(ValueError, match="results repeats a match"):
        walk_forward_rates(oof, pd.concat([results, results.iloc[:1]]), **settings)
    with pytest.raises(
        ValueError, match="no walk-forward predictions from season 2100"
    ):
        walk_forward_rates(oof, results, first_season=2100, min_calibration_matches=50)
    with pytest.raises(ValueError, match="needs at least 5000 earlier"):
        walk_forward_rates(
            oof, results, first_season=2022, min_calibration_matches=5000
        )
    nothing_expected = oof.assign(
        pred_home_xg=np.where(oof["season"] < 2023, 0.0, oof["pred_home_xg"])
    )
    with pytest.raises(ValueError, match="add up to no expected goals"):
        walk_forward_rates(
            nothing_expected, results, first_season=2023, min_calibration_matches=50
        )


# --------------------------------------------------------------------------- #
# Chances from rates, and the closing market
# --------------------------------------------------------------------------- #
def rates_frame(**columns: object) -> pd.DataFrame:
    return pd.DataFrame({"match_id": ["a", "b"], "season": 2024, **columns})


def test_outcome_probabilities_are_read_off_the_score_board() -> None:
    rates = rates_frame(lam_home=[1.8, 0.9], lam_away=[1.1, 1.3], rho=-0.1)
    chances = _outcome_probabilities(rates)
    assert list(chances.columns) == CHANCES
    assert chances.index.tolist() == ["a", "b"]
    home, away = np.indices((11, 11))
    for match, lam, mu in (("a", 1.8, 1.1), ("b", 0.9, 1.3)):
        board = score_matrix(lam, mu, -0.1, 10)
        expected = [
            board[home > away].sum(),
            board[home == away].sum(),
            board[home < away].sum(),
            board[home + away >= 3].sum(),
            board[home + away <= 2].sum(),
        ]
        np.testing.assert_allclose(chances.loc[match], expected, atol=1e-12)
    np.testing.assert_allclose(chances[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)
    np.testing.assert_allclose(chances[["p_over", "p_under"]].sum(axis=1), 1.0)


def test_each_season_is_priced_with_its_own_rho() -> None:
    rates = pd.DataFrame(
        {
            "match_id": ["a", "b"],
            "season": [2023, 2024],
            "lam_home": 1.4,
            "lam_away": 1.1,
            "rho": [-0.2, 0.0],
        }
    )
    chances = _outcome_probabilities(rates)
    for match, rho in (("a", -0.2), ("b", 0.0)):
        board = score_matrix(1.4, 1.1, rho, 10)
        assert chances.loc[match, "p_draw"] == pytest.approx(np.trace(board), abs=1e-12)
    assert chances.loc["a", "p_draw"] > chances.loc["b", "p_draw"] + 0.01


def test_the_outcome_that_happened_is_read_from_the_score() -> None:
    home = pd.Series([2, 1, 0, 3, 1, 0])
    away = pd.Series([0, 1, 3, 3, 2, 0])
    assert _result_index("1X2", home, away).tolist() == [0, 1, 2, 1, 2, 1]
    # over 2.5 goals is three goals or more: the totals are 2, 2, 3, 6, 3 and 0
    assert _result_index("OU2.5", home, away).tolist() == [1, 1, 0, 0, 0, 1]


def test_outcome_probabilities_of_no_rates_are_an_empty_table() -> None:
    chances = _outcome_probabilities(
        rates_frame(lam_home=[1.0, 1.0], lam_away=[1.0, 1.0], rho=0.0).iloc[0:0]
    )
    assert chances.empty and list(chances.columns) == CHANCES


def test_closing_view_reads_the_sharpest_closing_book(small: League) -> None:
    enriched = small.enriched
    view = closing_view(enriched)
    assert list(view.columns) == CHANCES
    assert len(view) == len(enriched)
    # Pinnacle's prices are the ones used: change them and the chances move with them
    odd = enriched.assign(psc_h=enriched["psc_h"] * 1.2)
    raw = 1.0 / odd[["psc_h", "psc_d", "psc_a"]].to_numpy()
    expected = raw / raw.sum(axis=1, keepdims=True)
    moved = closing_view(odd)
    np.testing.assert_allclose(
        moved.loc[odd["match_id"], ["p_home", "p_draw", "p_away"]], expected
    )
    assert not np.allclose(moved["p_home"], view["p_home"])


def test_closing_view_falls_back_to_the_next_book(small: League) -> None:
    enriched = small.enriched.copy()
    enriched.loc[0, "psc_d"] = np.nan  # Pinnacle has no complete quote for match 0
    enriched.loc[0, "avgc_h"] *= 1.1  # so the average's prices decide it
    raw = 1.0 / enriched.loc[0, ["avgc_h", "avgc_d", "avgc_a"]].to_numpy(
        dtype="float64"
    )
    view = closing_view(enriched)
    np.testing.assert_allclose(
        view.loc[enriched.loc[0, "match_id"], ["p_home", "p_draw", "p_away"]],
        raw / raw.sum(),
    )


def test_closing_view_leaves_a_market_without_any_complete_quote_empty(
    small: League,
) -> None:
    enriched = small.enriched.copy()
    enriched.loc[1, ["psc_h", "avgc_h", "b365c_h"]] = np.nan
    view = closing_view(enriched)
    match = enriched.loc[1, "match_id"]
    assert view.loc[match, ["p_home", "p_draw", "p_away"]].isna().all()
    assert view.loc[match, ["p_over", "p_under"]].notna().all()
    assert view.drop(index=match).notna().all().all()


def test_closing_view_takes_the_margin_out_the_way_it_is_told(small: League) -> None:
    proportional = closing_view(small.enriched)
    power = closing_view(small.enriched, "power")
    assert not np.allclose(proportional["p_home"], power["p_home"], atol=1e-6)
    np.testing.assert_allclose(power[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)


# --------------------------------------------------------------------------- #
# The stretch test
# --------------------------------------------------------------------------- #
def test_the_report_has_a_row_for_every_market_variant_and_slice(
    informed_report: StretchResult,
) -> None:
    table = informed_report.table
    assert list(table.columns) == TABLE_COLUMNS
    assert table[["market", "variant", "slice"]].values.tolist() == [
        [market, variant, part]
        for market in ("1X2", "OU2.5")
        for variant in ("model", "stretched")
        for part in ("dev", "test")
    ]
    assert informed_report.test_from_season == 2024
    assert informed_report.fits["season"].tolist() == [2022, 2023, 2024]
    assert list(informed_report.spread.columns) == [
        "source",
        "p_home",
        "p_away",
        "p_over",
    ]
    assert informed_report.spread["source"].tolist() == ["market", "model", "stretched"]


def test_the_development_seasons_fit_the_weight_and_the_test_seasons_judge_it(
    informed_report: StretchResult,
) -> None:
    table = informed_report.table
    dev, test = table[table["slice"] == "dev"], table[table["slice"] == "test"]
    assert dev["n"].tolist() == [1000] * 4 and test["n"].tolist() == [500] * 4
    # one weight per market and variant, fitted on dev and applied unchanged to test
    assert dev["weight"].tolist() == test["weight"].tolist()
    assert table["weight"].between(0.0, 1.0).all()
    # a weight fitted on dev cannot do worse than the market on dev
    assert (dev["blend_loss"] <= dev["market_loss"] + 1e-12).all()
    np.testing.assert_allclose(
        table["gain"], table["market_loss"] - table["blend_loss"]
    )
    assert (table["gain_low"] <= table["gain"] + 1e-12).all()
    assert (table["gain"] <= table["gain_high"] + 1e-12).all()


def test_nothing_that_happens_in_the_test_seasons_reaches_the_weight(
    informed: League, informed_report: StretchResult
) -> None:
    enriched = informed.enriched.copy()
    test = enriched["season"] >= REPORT["test_from_season"]
    # the test seasons' scores are scrambled: each match gets other matches' goals
    goals = enriched.loc[test, ["home_goals", "away_goals"]].to_numpy()
    enriched.loc[test, "home_goals"] = np.roll(goals[:, 0], 1)
    enriched.loc[test, "away_goals"] = np.roll(goals[:, 1], 7)
    changed = stretch_report(informed.oof, enriched, **REPORT)
    before, after = informed_report.table, changed.table
    is_test = (before["slice"] == "test").to_numpy()
    # the development rows, the weights above all, are exactly what they were
    pd.testing.assert_frame_equal(before[~is_test], after[~is_test])
    np.testing.assert_array_equal(before["weight"], after["weight"])
    pd.testing.assert_frame_equal(informed_report.fits, changed.fits)
    # while the test rows are judged on what now happened
    assert (
        before.loc[is_test, "market_loss"] != after.loc[is_test, "market_loss"]
    ).all()


def test_a_noisy_market_is_beaten_by_a_model_that_knows_better(
    informed_report: StretchResult,
) -> None:
    table = informed_report.table
    for market in ("1X2", "OU2.5"):
        for variant in ("model", "stretched"):
            assert informed_report.adds_information(market, variant)
            row = table[
                (table["market"] == market)
                & (table["variant"] == variant)
                & (table["slice"] == "test")
            ].iloc[0]
            assert row["weight"] > 0.7
            assert row["gain_low"] > 0.0
            assert row["model_loss"] < row["market_loss"]


def test_a_market_that_is_the_truth_cannot_be_improved(
    exact_report: StretchResult,
) -> None:
    table = exact_report.table
    assert not any(
        exact_report.adds_information(market, variant)
        for market in ("1X2", "OU2.5")
        for variant in ("model", "stretched")
    )
    assert (table["weight"] < 0.15).all()
    assert (table["gain"].abs() < 0.002).all()
    assert (table["model_loss"] > table["market_loss"]).all()


def test_stretching_a_compressed_model_restores_its_spread_and_its_weight(
    compressed_report: StretchResult,
) -> None:
    assert compressed_report.fits["stretch"].between(1.3, 1.9).all()
    spread = compressed_report.spread.set_index("source")
    for column in ("p_home", "p_away", "p_over"):
        assert spread.loc["stretched", column] > 1.3 * spread.loc["model", column]
        assert abs(
            spread.loc["stretched", column] - spread.loc["market", column]
        ) < abs(spread.loc["model", column] - spread.loc["market", column])
    table = compressed_report.table
    dev = table[table["slice"] == "dev"].set_index(["market", "variant"])
    for market in ("1X2", "OU2.5"):
        assert (
            dev.loc[(market, "stretched"), "weight"]
            > dev.loc[(market, "model"), "weight"]
        )


def test_the_report_is_repeatable_for_a_seed(small: League) -> None:
    settings = {
        **REPORT,
        "first_season": 2022,
        "min_calibration_matches": 50,
        "test_from_season": 2023,
    }
    first = stretch_report(small.oof, small.enriched, seed=1, **settings)
    again = stretch_report(small.oof, small.enriched, seed=1, **settings)
    pd.testing.assert_frame_equal(first.table, again.table)
    other = stretch_report(small.oof, small.enriched, seed=2, **settings)
    assert (other.table["gain_low"] != first.table["gain_low"]).any()
    assert (other.table["gain"] == first.table["gain"]).all()  # only the intervals move


def test_only_matches_with_every_ingredient_are_counted(informed: League) -> None:
    enriched = informed.enriched.copy()
    for book in ("psc", "avgc", "b365c"):
        enriched.loc[[500, 501, 502], f"{book}_h"] = np.nan  # 3 of 2022: no 1X2 quote
        enriched.loc[[1700], f"{book}_over25"] = np.nan  # a 2024 match: no over/under
    enriched.loc[1701, "home_goals"] = np.nan  # a 2024 match without a score
    report = stretch_report(informed.oof, enriched, **REPORT)
    table = report.table
    counts = table.groupby(["market", "slice"])["n"].first()
    assert counts.loc[("1X2", "dev")] == 997 and counts.loc[("1X2", "test")] == 499
    assert counts.loc[("OU2.5", "dev")] == 1000 and counts.loc[("OU2.5", "test")] == 498


def test_a_market_without_closing_prices_is_skipped(informed: League) -> None:
    no_totals = informed.enriched.drop(
        columns=[c for c in informed.enriched if "over25" in c or "under25" in c]
    )
    table = stretch_report(informed.oof, no_totals, **REPORT).table
    assert set(table["market"]) == {"1X2"}
    assert set(table["variant"]) == {"model", "stretched"}


def test_the_margin_is_taken_out_the_way_the_report_is_told(small: League) -> None:
    settings = {
        "first_season": 2022,
        "min_calibration_matches": 50,
        "test_from_season": 2023,
        "n_resamples": 50,
    }
    proportional = stretch_report(small.oof, small.enriched, **settings).table
    power = stretch_report(small.oof, small.enriched, method="power", **settings).table
    assert not np.allclose(proportional["market_loss"], power["market_loss"], atol=1e-9)


def test_without_a_test_slice_only_the_development_seasons_are_reported(
    informed: League,
) -> None:
    report = stretch_report(
        informed.oof, informed.enriched, **{**REPORT, "test_from_season": 2100}
    )
    assert set(report.table["slice"]) == {"dev"}
    assert not report.adds_information("OU2.5", "model")
    assert stretch_verdict(report)[-1] == (
        "There is no test slice to judge by; lower --test-from-season."
    )


def test_without_a_development_slice_there_is_nothing_to_fit_a_weight_on(
    informed: League,
) -> None:
    with pytest.raises(ValueError, match="a development season"):
        stretch_report(
            informed.oof, informed.enriched, **{**REPORT, "test_from_season": 2000}
        )


def test_without_closing_prices_the_report_cannot_be_made(informed: League) -> None:
    closing = {"psc", "avgc", "b365c", "maxc"}
    no_close = informed.enriched.drop(
        columns=[c for c in informed.enriched if c.split("_")[0] in closing]
    )
    with pytest.raises(ValueError, match="no match has a closing price"):
        stretch_report(informed.oof, no_close, **REPORT)


def test_the_report_rejects_unusable_input(informed: League) -> None:
    with pytest.raises(ValueError, match="the match table is missing columns"):
        stretch_report(informed.oof, informed.enriched.drop(columns="season"), **REPORT)
    with pytest.raises(ValueError, match="out-of-fold predictions is missing columns"):
        stretch_report(
            informed.oof.drop(columns="pred_home_xg"), informed.enriched, **REPORT
        )
    with pytest.raises(ValueError, match="needs at least 5000 earlier"):
        stretch_report(
            informed.oof,
            informed.enriched,
            **{**REPORT, "min_calibration_matches": 5000},
        )


# --------------------------------------------------------------------------- #
# Reading the result
# --------------------------------------------------------------------------- #
def make_result(*rows: tuple[str, str, str, float, float, float]) -> StretchResult:
    """A result from ``(market, variant, slice, weight, gain, gain_low)`` rows."""
    table = pd.DataFrame(
        [
            {
                "market": market,
                "variant": variant,
                "slice": part,
                "n": 500,
                "weight": weight,
                "market_loss": 1.0,
                "model_loss": 1.01,
                "blend_loss": 1.0 - gain,
                "gain": gain,
                "gain_low": low,
                "gain_high": gain + 0.01,
            }
            for market, variant, part, weight, gain, low in rows
        ],
        columns=TABLE_COLUMNS,
    )
    fits = pd.DataFrame(
        {
            "season": [2023, 2024],
            "calibrated_on": [1000, 1500],
            "matches": [500, 500],
            "stretch": [1.52, 1.46],
            "stretch_se": [0.11, 0.09],
            "scale_home": 1.0,
            "scale_away": 1.0,
            "rho": -0.05,
        }
    )
    spread = pd.DataFrame(
        {
            "source": ["market", "model", "stretched"],
            "p_home": [0.15, 0.09, 0.14],
            "p_away": [0.13, 0.08, 0.12],
            "p_over": [0.14, 0.085, 0.13],
        }
    )
    return StretchResult(fits, table, spread, 2024)


def test_a_blend_adds_information_only_when_its_whole_interval_is_above_zero() -> None:
    result = make_result(
        ("1X2", "model", "test", 0.4, 0.004, 0.001),
        ("1X2", "stretched", "test", 0.4, 0.004, 0.0),
        ("OU2.5", "model", "test", 0.4, 0.004, -0.002),
        ("OU2.5", "stretched", "dev", 0.4, 0.004, 0.003),
    )
    assert result.adds_information("1X2", "model")
    assert not result.adds_information(
        "1X2", "stretched"
    )  # an edge at zero is not enough
    assert not result.adds_information("OU2.5", "model")
    assert not result.adds_information(
        "OU2.5", "stretched"
    )  # the dev slice does not count
    assert not result.adds_information("BTTS", "model")


def test_the_verdict_starts_with_the_fitted_power() -> None:
    lines = stretch_verdict(make_result(("1X2", "model", "test", 0.4, 0.001, -0.002)))
    assert lines[0] == (
        "The model's spread: the fitted stretch power is 1.52 (season 2023) to 1.46 "
        "(season 2024); 1 is the right spread and above 1 means the forecasts are too "
        "close together."
    )


def test_the_verdict_reads_each_blend_on_the_test_seasons() -> None:
    result = make_result(
        ("1X2", "model", "dev", 0.45, 0.010, 0.004),
        ("1X2", "model", "test", 0.45, 0.003, 0.001),
        ("1X2", "stretched", "test", 0.60, 0.002, -0.001),
    )
    lines = stretch_verdict(result)
    assert lines[1] == (
        "1X2, the model as it is: blend weight 0.45; on the test seasons the blend's gain "
        "over the closing market is +0.0030 log-loss (95% +0.0010 to +0.0130): it adds "
        "information."
    )
    assert lines[2].startswith("1X2, the stretched model: blend weight 0.60;")
    assert lines[2].endswith("no clear gain.")
    assert len(lines) == 4  # the two blends, then the advice (no OU2.5 rows)


def test_the_verdict_justifies_a_weight_only_when_the_stretched_model_adds_information() -> (
    None
):
    adds = stretch_verdict(
        make_result(
            ("1X2", "model", "test", 0.4, 0.001, -0.002),
            ("OU2.5", "stretched", "test", 0.7, 0.004, 0.001),
        )
    )
    assert adds[-1].startswith(
        "The stretched model adds information the closing market lacks"
    )
    assert "a weight above zero is justified" in adds[-1]
    only_plain = stretch_verdict(
        make_result(
            ("1X2", "model", "test", 0.4, 0.004, 0.001),
            ("1X2", "stretched", "test", 0.4, 0.001, -0.002),
        )
    )
    assert only_plain[-1].startswith("Even stretched, the model adds nothing clear")
    assert "keep the weight at zero" in only_plain[-1]


def test_the_verdict_on_real_leagues_matches_what_was_built(
    informed_report: StretchResult, exact_report: StretchResult
) -> None:
    assert "a weight above zero is justified" in stretch_verdict(informed_report)[-1]
    assert "keep the weight at zero" in stretch_verdict(exact_report)[-1]


def test_the_lines_list_the_fits_the_blends_and_the_spreads() -> None:
    result = make_result(
        ("1X2", "model", "dev", 0.45, 0.010, 0.004),
        ("1X2", "model", "test", 0.45, 0.003, 0.001),
    )
    text = "\n".join(stretch_lines(result))
    assert "Power fitted on the seasons before each one" in text
    assert "2023: 1.52 +/- 0.11 (from 1,000 matches)" in text
    assert "2024: 1.46 +/- 0.09 (from 1,500 matches)" in text
    assert (
        "1X2    model      dev      500   0.450   1.0000   1.0100   0.9900  +0.0100"
        in text
    )
    assert "(+0.0010, +0.0130)" in text
    assert "stretched      0.140     0.120     0.130" in text
    assert Stretch(1.5, 0.1).value == 1.5
