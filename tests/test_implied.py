"""Tests for market-anchored pricing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.demargin import remove_margin
from src.dixon_coles import score_matrix
from src.evaluate import MAX_RATE, MIN_RATE
from src.implied import (
    ANCHOR_MARKETS,
    RATE_COLUMNS,
    TARGET_COLUMNS,
    Anchor,
    anchor_to_book,
    anchored_table,
    fit_rates,
    market_targets,
)
from src.markets import fixture_markets, market_set, market_table

RHO = -0.06


def board(lam: float, mu: float) -> dict[tuple[str, str], float]:
    """Probability of every selection on the board of two goal rates."""
    table = market_table(score_matrix(lam, mu, RHO))
    return dict(
        zip(
            zip(table["market_id"], table["selection"]),
            table["probability"],
        )
    )


def targets_of(lam: float, mu: float) -> list[float]:
    chances = board(lam, mu)
    return [
        chances[("1X2", "home")],
        chances[("1X2", "draw")],
        chances[("1X2", "away")],
        chances[("OU:2.5", "over")],
    ]


def quote(
    match: str, book: str, lam: float, mu: float, margin: float = 0.05
) -> pd.DataFrame:
    """A bookmaker's 1X2 and over/under 2.5 prices with a proportional margin."""
    chances = board(lam, mu)
    rows = []
    for market_id, selections in ANCHOR_MARKETS:
        for selection in selections:
            rows.append(
                (
                    match,
                    book,
                    market_id,
                    selection,
                    1.0 / (chances[(market_id, selection)] * (1.0 + margin)),
                )
            )
    return pd.DataFrame(
        rows, columns=["match_id", "bookmaker", "market_id", "selection", "odds"]
    )


def targets_frame(cases: list[tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [targets_of(lam, mu) for lam, mu in cases],
        columns=list(TARGET_COLUMNS),
        index=pd.Index([f"M{i}" for i in range(len(cases))], name="match_id"),
    )


# --------------------------------------------------------------------------- #
# Reading a bookmaker's view
# --------------------------------------------------------------------------- #
def test_market_targets_takes_the_margin_out_of_each_market() -> None:
    odds = quote("M1", "avg", 1.8, 0.9, margin=0.07)
    result = market_targets(odds, "avg")
    expected = targets_of(1.8, 0.9)
    assert list(result.columns) == list(TARGET_COLUMNS)
    assert result.index.name == "match_id"
    assert result.loc["M1"].to_numpy() == pytest.approx(expected, abs=1e-12)
    assert result.loc["M1", ["p_home", "p_draw", "p_away"]].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["power", "shin"])
def test_market_targets_other_methods_favour_the_favourite(method: str) -> None:
    prices = {
        ("1X2", "home"): 1.5,
        ("1X2", "draw"): 4.2,
        ("1X2", "away"): 7.0,
        ("OU:2.5", "over"): 1.8,
        ("OU:2.5", "under"): 2.0,
    }
    odds = pd.DataFrame(
        [("M1", "avg", market, selection, price) for (market, selection), price in prices.items()],
        columns=["match_id", "bookmaker", "market_id", "selection", "odds"],
    )  # fmt: skip
    plain = market_targets(odds, "avg").loc["M1"]
    other = market_targets(odds, "avg", method=method).loc["M1"]
    assert other["p_home"] > plain["p_home"]
    assert other["p_away"] < plain["p_away"]
    assert other[["p_home", "p_draw", "p_away"]].sum() == pytest.approx(1.0)
    assert other["p_home"] == pytest.approx(
        remove_margin([1.5, 4.2, 7.0], method)[0], abs=1e-12
    )


def test_market_targets_needs_both_markets_complete() -> None:
    complete = quote("M1", "avg", 1.5, 1.1)
    no_totals = quote("M2", "avg", 1.5, 1.1).query("market_id == '1X2'")
    half_totals = quote("M3", "avg", 1.5, 1.1).query("selection != 'under'")
    bad_price = quote("M4", "avg", 1.5, 1.1).assign(
        odds=lambda t: t["odds"].where(t["selection"] != "draw", 1.0)
    )
    odds = pd.concat([complete, no_totals, half_totals, bad_price])  # fmt: skip
    assert list(market_targets(odds, "avg").index) == ["M1"]


def test_market_targets_reads_one_book_whatever_its_spelling() -> None:
    odds = pd.concat(
        [quote("M1", "avg", 1.8, 0.9), quote("M1", " BetPawa ", 1.0, 1.0)],
        ignore_index=True,
    )
    mine = market_targets(odds, "AVG ").loc["M1"].to_numpy()
    theirs = market_targets(odds, "betpawa").loc["M1"].to_numpy()
    assert mine == pytest.approx(targets_of(1.8, 0.9), abs=1e-12)
    assert theirs == pytest.approx(targets_of(1.0, 1.0), abs=1e-12)


def test_market_targets_keep_the_order_of_first_appearance() -> None:
    odds = pd.concat(
        [quote(match, "avg", 1.4, 1.2) for match in ("M3", "M1", "M2")],
        ignore_index=True,
    )
    assert list(market_targets(odds, "avg").index) == ["M3", "M1", "M2"]


def test_market_targets_reject_a_price_given_twice() -> None:
    odds = pd.concat([quote("M1", "avg", 1.4, 1.2)] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="more than once"):
        market_targets(odds, "avg")


def test_market_targets_validate_their_inputs() -> None:
    odds = quote("M1", "avg", 1.4, 1.2)
    with pytest.raises(ValueError, match="unknown margin-removal method"):
        market_targets(odds, "avg", method="magic")
    with pytest.raises(ValueError, match="missing columns"):
        market_targets(odds.drop(columns="odds"), "avg")


def test_market_targets_are_empty_for_a_book_that_does_not_quote() -> None:
    result = market_targets(quote("M1", "avg", 1.4, 1.2), "nobody")
    assert result.empty
    assert list(result.columns) == list(TARGET_COLUMNS)
    assert result.index.name == "match_id"


def test_market_targets_ignore_prices_that_are_not_numbers() -> None:
    odds = quote("M1", "avg", 1.4, 1.2).astype({"odds": "object"})
    odds.loc[0, "odds"] = "n/a"
    assert market_targets(odds, "avg").empty


# --------------------------------------------------------------------------- #
# Fitting the dials
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lam, mu",
    [
        (1.8, 0.9),
        (1.1, 1.3),
        (0.6, 0.5),
        (3.0, 1.2),
        (2.5, 2.5),
        (4.5, 0.4),
        (1.4, 1.4),
    ],
)
def test_fit_rates_recovers_the_rates_behind_a_board(lam: float, mu: float) -> None:
    fit = fit_rates(targets_frame([(lam, mu)]), RHO)
    assert fit.loc["M0", "lam_home"] == pytest.approx(lam, rel=1e-5)
    assert fit.loc["M0", "lam_away"] == pytest.approx(mu, rel=1e-5)
    assert fit.loc["M0", "error"] < 1e-8


def test_fit_rates_does_not_depend_on_where_the_search_starts() -> None:
    targets = targets_frame([(1.9, 1.0), (0.8, 1.6)])
    near = pd.DataFrame(
        {"lam_home": [1.9, 0.8], "lam_away": [1.0, 1.6]}, index=targets.index
    )
    far = pd.DataFrame(
        {"lam_home": [5.0, 0.1], "lam_away": [0.1, 5.0]}, index=targets.index
    )
    cold, warm, distant = (
        fit_rates(targets, RHO),
        fit_rates(targets, RHO, start=near),
        fit_rates(targets, RHO, start=far),
    )
    for other in (warm, distant):
        assert other[list(RATE_COLUMNS)].to_numpy() == pytest.approx(
            cold[list(RATE_COLUMNS)].to_numpy(), rel=1e-5
        )


def test_fit_rates_uses_start_only_where_it_is_usable() -> None:
    targets = targets_frame([(1.9, 1.0), (0.8, 1.6)])
    partial = pd.DataFrame(
        {"lam_home": [np.nan], "lam_away": [1.0]}, index=targets.index[:1]
    )
    fit = fit_rates(targets, RHO, start=partial)
    assert fit["lam_home"].to_numpy() == pytest.approx([1.9, 0.8], rel=1e-5)


def test_fit_rates_leaves_a_match_with_a_missing_target_unfitted() -> None:
    targets = targets_frame([(1.9, 1.0), (0.8, 1.6)])
    targets.loc["M1", "p_over"] = np.nan
    fit = fit_rates(targets, RHO)
    assert fit.loc["M0", "lam_home"] == pytest.approx(1.9, rel=1e-5)
    assert fit.loc["M1"].isna().all()
    assert list(fit.index) == list(targets.index)


def test_fit_rates_reports_a_market_the_board_cannot_reproduce() -> None:
    # almost every match drawn, yet almost every match with three goals or more
    odd = pd.DataFrame(
        [[0.2, 0.6, 0.2, 0.95]],
        columns=list(TARGET_COLUMNS),
        index=pd.Index(["M0"], name="match_id"),
    )
    assert fit_rates(odd, RHO).loc["M0", "error"] > 0.05


def test_fit_rates_keeps_extreme_targets_inside_the_rate_limits() -> None:
    extreme = pd.DataFrame(
        [[0.98, 0.015, 0.005, 0.999], [0.005, 0.015, 0.98, 0.001]],
        columns=list(TARGET_COLUMNS),
        index=pd.Index(["A", "B"], name="match_id"),
    )
    fit = fit_rates(extreme, RHO)
    assert fit[["lam_home", "lam_away"]].to_numpy().min() >= MIN_RATE - 1e-12
    assert fit[["lam_home", "lam_away"]].to_numpy().max() <= MAX_RATE + 1e-12
    assert fit["error"].notna().all()


def test_fit_rates_handles_no_matches_and_checks_columns() -> None:
    empty = fit_rates(targets_frame([]), RHO)
    assert empty.empty
    assert list(empty.columns) == ["lam_home", "lam_away", "error"]
    with pytest.raises(ValueError, match="missing columns"):
        fit_rates(targets_frame([(1.4, 1.2)]).drop(columns="p_over"), RHO)


# --------------------------------------------------------------------------- #
# Anchoring to a bookmaker
# --------------------------------------------------------------------------- #
def test_anchored_board_reproduces_every_market_not_just_the_two_quoted() -> None:
    """Two quoted markets pin down the dials, so the whole board follows."""
    truth = {"M1": (1.8, 0.9), "M2": (1.1, 1.3), "M3": (2.4, 1.9)}
    odds = pd.concat(
        [quote(match, "market_avg", *rates, margin=0.06) for match, rates in truth.items()],
        ignore_index=True,
    )  # fmt: skip
    anchor = anchor_to_book(odds, "market_avg", RHO)
    assert anchor.notes == ()
    assert set(anchor.rates.index) == set(truth)
    table = anchored_table(anchor, RHO).set_index(
        ["match_id", "market_id", "selection"]
    )
    expected = fixture_markets(
        pd.DataFrame(
            {
                "lam_home": [rates[0] for rates in truth.values()],
                "lam_away": [rates[1] for rates in truth.values()],
            }
        ),
        RHO,
        match_ids=list(truth),
    ).set_index(["match_id", "market_id", "selection"])
    assert len(table) == len(truth) * len(market_set().catalog)
    shared = table.join(expected[["probability", "push_probability"]])
    assert shared["p_anchor"].to_numpy() == pytest.approx(
        shared["probability"].to_numpy(), abs=1e-6
    )
    assert shared["push_anchor"].to_numpy() == pytest.approx(
        shared["push_probability"].to_numpy(), abs=1e-6
    )
    # a market nobody quoted, now priced
    both_score = shared.loc[("M1", "BTTS", "yes"), "p_anchor"]
    assert both_score == pytest.approx(board(1.8, 0.9)[("BTTS", "yes")], abs=1e-6)


def test_anchor_to_book_says_when_the_book_has_no_prices() -> None:
    anchor = anchor_to_book(quote("M1", "avg", 1.4, 1.2), "Pinnacle", RHO)
    assert anchor.rates.empty
    assert anchor.targets.empty
    assert anchor.book == "pinnacle"
    assert anchor.notes == ("Anchor bookmaker 'pinnacle' has no prices",)


def test_anchor_to_book_counts_the_fixtures_it_cannot_anchor() -> None:
    odds = pd.concat(
        [
            quote("M1", "avg", 1.4, 1.2),
            quote("M2", "avg", 1.4, 1.2).query("market_id == '1X2'"),
            quote("M9", "avg", 1.4, 1.2),
        ],
        ignore_index=True,
    )
    anchor = anchor_to_book(odds, "avg", RHO, match_ids=["M1", "M2", "M3"])
    assert list(anchor.rates.index) == ["M1"]  # M9 is not a fixture of the week
    assert anchor.notes == (
        (
            "2 of 3 fixtures have no complete 1X2 and over/under 2.5 prices from avg: "
            "priced by the model alone"
        ),
    )


def test_anchor_to_book_names_what_happens_to_the_fixtures_it_leaves_out() -> None:
    incomplete = pd.concat(
        [quote("M1", "avg", 1.4, 1.2), quote("M2", "avg", 1.4, 1.2).iloc[:3]],
        ignore_index=True,
    )
    anchor = anchor_to_book(
        incomplete, "avg", RHO, match_ids=["M1", "M2"], otherwise="judged without it"
    )
    assert anchor.notes == (
        (
            "1 of 2 fixtures have no complete 1X2 and over/under 2.5 prices from avg: "
            "judged without it"
        ),
    )
    impossible = pd.DataFrame(
        [
            ("M2", "avg", "1X2", "home", 1.0 / (0.2 * 1.05)),
            ("M2", "avg", "1X2", "draw", 1.0 / (0.6 * 1.05)),
            ("M2", "avg", "1X2", "away", 1.0 / (0.2 * 1.05)),
            ("M2", "avg", "OU:2.5", "over", 1.0 / (0.95 * 1.05)),
            ("M2", "avg", "OU:2.5", "under", 1.0 / (0.05 * 1.05)),
        ],
        columns=["match_id", "bookmaker", "market_id", "selection", "odds"],
    )
    poor = anchor_to_book(impossible, "avg", RHO, otherwise="judged without it")
    assert poor.notes == (
        "1 fixtures do not fit the avg prices (a gap above 5%): judged without it",
    )


def test_anchor_to_book_without_a_fixture_list_takes_every_match() -> None:
    odds = pd.concat(
        [quote("M1", "avg", 1.4, 1.2), quote("M9", "avg", 2.0, 0.8)], ignore_index=True
    )
    anchor = anchor_to_book(odds, "avg", RHO)
    assert sorted(anchor.rates.index) == ["M1", "M9"]
    assert anchor.notes == ()


def impossible_book(match: str = "M2") -> pd.DataFrame:
    """Prices no pair of goal rates can reproduce: nearly every game drawn, yet
    nearly every game with three goals or more."""
    return pd.DataFrame(
        [
            (match, "avg", "1X2", "home", 1.0 / (0.2 * 1.05)),
            (match, "avg", "1X2", "draw", 1.0 / (0.6 * 1.05)),
            (match, "avg", "1X2", "away", 1.0 / (0.2 * 1.05)),
            (match, "avg", "OU:2.5", "over", 1.0 / (0.95 * 1.05)),
            (match, "avg", "OU:2.5", "under", 1.0 / (0.05 * 1.05)),
        ],
        columns=["match_id", "bookmaker", "market_id", "selection", "odds"],
    )


def test_anchor_to_book_leaves_out_a_fit_that_is_too_poor() -> None:
    impossible = impossible_book()
    odds = pd.concat([quote("M1", "avg", 1.4, 1.2), impossible], ignore_index=True)
    anchor = anchor_to_book(odds, "avg", RHO)
    assert list(anchor.rates.index) == ["M1"]
    assert list(anchor.targets.index) == ["M1"]
    assert anchor.notes == (
        "1 fixtures do not fit the avg prices (a gap above 5%): priced by the model alone",
    )
    lenient = anchor_to_book(odds, "avg", RHO, max_error=0.5)
    assert sorted(lenient.rates.index) == ["M1", "M2"]


def test_a_fit_exactly_as_poor_as_the_limit_is_still_kept() -> None:
    odds = impossible_book()
    gap = float(
        anchor_to_book(odds, "avg", RHO, max_error=0.99).rates.loc["M2", "error"]
    )
    assert 0.05 < gap < 0.99
    exact = anchor_to_book(odds, "avg", RHO, max_error=gap)
    assert list(exact.rates.index) == ["M2"] and exact.notes == ()
    stricter = anchor_to_book(odds, "avg", RHO, max_error=gap * 0.999)
    assert stricter.rates.empty and len(stricter.notes) == 1


def test_anchor_to_book_validates_the_error_limit() -> None:
    odds = quote("M1", "avg", 1.4, 1.2)
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="max_error"):
            anchor_to_book(odds, "avg", RHO, max_error=bad)


def test_anchor_to_book_uses_the_method_it_is_given() -> None:
    skewed = pd.DataFrame(
        [
            ("M1", "avg", "1X2", "home", 1.5),
            ("M1", "avg", "1X2", "draw", 4.2),
            ("M1", "avg", "1X2", "away", 7.0),
            ("M1", "avg", "OU:2.5", "over", 1.8),
            ("M1", "avg", "OU:2.5", "under", 2.0),
        ],
        columns=["match_id", "bookmaker", "market_id", "selection", "odds"],
    )
    plain = anchor_to_book(skewed, "avg", RHO, max_error=0.5)
    shin = anchor_to_book(skewed, "avg", RHO, method="shin", max_error=0.5)
    assert shin.targets.loc["M1", "p_home"] > plain.targets.loc["M1", "p_home"]


def test_anchored_table_is_empty_but_well_formed_without_an_anchor() -> None:
    anchor = anchor_to_book(quote("M1", "avg", 1.4, 1.2), "nobody", RHO)
    table = anchored_table(anchor, RHO)
    assert table.empty
    assert {"match_id", "market_id", "selection", "p_anchor", "push_anchor"} <= set(
        table.columns
    )


def test_anchor_is_a_frozen_record() -> None:
    anchor = anchor_to_book(quote("M1", "avg", 1.4, 1.2), "avg", RHO)
    assert isinstance(anchor, Anchor)
    with pytest.raises(AttributeError):
        anchor.book = "other"  # type: ignore[misc]
