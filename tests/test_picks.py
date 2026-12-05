"""Tests for the pick sheet: the likeliest outcomes in every market."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import logging_config
from src.bundle import load_bundle, predict_rates
from src.coupon import (
    ODDS_COLUMNS,
    clean_odds,
    format_coupon,
    make_coupon,
    price_fixtures,
    simulated_odds,
)
from src.implied import Anchor, anchor_to_book
from src.markets import market_set
from src.picks import (
    ASPECT_OF,
    ASPECTS,
    FAMILIES,
    MATCH_COLUMNS,
    PICK_COLUMNS,
    TEMPLATE_COLUMNS,
    PickConfig,
    Sheet,
    _catalog_positions,
    aspect_of,
    build_sheet,
    calibration_bands,
    choose_picks,
    format_settlement,
    format_sheet,
    main,
    save_sheet,
    selection_table,
    settle_picks,
)
from src.value import ValueConfig

RHO = -0.05
STAMP = datetime(2026, 11, 22, 9, 0, tzinfo=UTC)  # a Sunday
N_SELECTIONS = len(market_set().catalog)  # 208 selections in 55 markets
KEY = ["match_id", "market_id", "selection"]


@pytest.fixture
def isolated_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    root = logging.getLogger()
    original_level, original_hook = root.level, sys.excepthook
    monkeypatch.setattr(logging_config, "LOG_DIR", tmp_path / "logs")
    yield
    logging_config._remove_engine_handlers(root)
    root.setLevel(original_level)
    sys.excepthook = original_hook


def fixtures_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["M1", "M2", "M3"],
            "lam_home": [1.8, 1.1, 1.4],
            "lam_away": [0.9, 1.2, 1.0],
            "home_team_id": ["manchester-city", "arsenal", "chelsea"],
            "away_team_id": ["fulham", "everton", "brighton"],
            "league": "E0",
            "date": ["2026-11-22", "2026-11-22", "2026-11-23"],
            "kickoff_time": ["15:00", "17:30", "20:00"],
        }
    )


def market_book(
    fixtures: pd.DataFrame,
    name: str = "market_avg",
    *,
    margin: float = 0.05,
    scale: tuple[float, float] = (1.15, 0.9),
) -> pd.DataFrame:
    """1X2 and over/under 2.5 prices from goal rates that differ from the model's.

    The prices are the fair odds of the scaled rates, less a margin removed
    proportionally by the default method, so anchoring recovers the scaled rates.
    """
    scaled = fixtures.assign(
        lam_home=fixtures["lam_home"] * scale[0],
        lam_away=fixtures["lam_away"] * scale[1],
    )
    priced = price_fixtures(scaled, RHO)
    quoted = priced[priced["market_id"].isin(["1X2", "OU:2.5"])]
    return pd.DataFrame(
        {
            "match_id": quoted["match_id"].to_numpy(),
            "bookmaker": name,
            "market_id": quoted["market_id"].to_numpy(),
            "selection": quoted["selection"].to_numpy(),
            "odds": quoted["fair_odds"].to_numpy() / (1.0 + margin),
        }
    )


def fitted_anchor(fixtures: pd.DataFrame, odds: pd.DataFrame | None = None) -> Anchor:
    book = market_book(fixtures) if odds is None else odds
    clean, _ = clean_odds(book, fixtures["match_id"])
    return anchor_to_book(clean, "market_avg", RHO, match_ids=fixtures["match_id"])


def priced_pick(
    odds: pd.DataFrame | None, sheet: Sheet, rank: int, book: str, change: float
) -> pd.DataFrame:
    """Prices for the ``rank``-th pick of each match: its limit price plus ``change``."""
    picks = sheet.picks[sheet.picks["pick_rank"] == rank]
    rows = pd.DataFrame(
        {
            "match_id": picks["match_id"].to_numpy(),
            "bookmaker": book,
            "market_id": picks["market_id"].to_numpy(),
            "selection": picks["selection"].to_numpy(),
            "odds": picks["limit_odds"].to_numpy() + change,
        }
    )
    return rows if odds is None else pd.concat([odds, rows], ignore_index=True)


def hand_table(*rows: tuple[object, ...]) -> pd.DataFrame:
    """A small table for ``choose_picks``: (match, market, selection, chance, refund,
    model chance, market chance), the last two ``None`` for a match without a market view.
    """
    catalog = market_set().catalog.drop_duplicates("market_id")
    family = dict(zip(catalog["market_id"], catalog["family"], strict=True))
    frame = pd.DataFrame(
        rows,
        columns=[
            "match_id",
            "market_id",
            "selection",
            "probability",
            "push_probability",
            "p_model",
            "p_market",
        ],
    )
    frame["p_market"] = frame["p_market"].astype("float64")
    frame["family"] = frame["market_id"].map(family)
    frame["anchored"] = frame["p_market"].notna()
    return frame


def picked_keys(table: pd.DataFrame) -> set[tuple[str, str, str]]:
    chosen = table[table["picked"]]
    return set(
        zip(chosen["match_id"], chosen["market_id"], chosen["selection"], strict=True)
    )


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
def test_the_defaults_describe_a_sensible_list() -> None:
    config = PickConfig()
    assert (config.min_probability, config.min_odds, config.margin) == (
        0.60,
        1.30,
        0.04,
    )
    assert config.per_match == 3 and config.one_per_aspect and config.require_both
    assert not config.only and not config.exclude


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"min_probability": 0.0}, "min_probability"),
        ({"min_probability": 1.0}, "min_probability"),
        ({"min_probability": float("nan")}, "min_probability"),
        ({"min_odds": 1.0}, "min_odds"),
        ({"min_odds": float("nan")}, "min_odds"),
        ({"margin": -0.01}, "margin"),
        ({"margin": float("nan")}, "margin"),
        ({"per_match": 0}, "per_match"),
        ({"only": frozenset({"NOPE"})}, "unknown kinds of market"),
        ({"exclude": frozenset({"1x2"})}, "unknown kinds of market"),
    ],
)
def test_rules_that_make_no_sense_are_refused(
    change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PickConfig(**change)  # type: ignore[arg-type]


def test_every_market_belongs_to_exactly_one_aspect() -> None:
    roots = [root for members in ASPECTS.values() for root in members]
    assert len(roots) == len(set(roots))  # no root listed under two aspects
    catalog_roots = {m.split(":", 1)[0] for m in market_set().catalog["market_id"]}
    assert set(roots) == catalog_roots  # nothing missing, nothing invented
    assert {aspect_of(m) for m in market_set().catalog["market_id"]} == set(ASPECTS)
    assert aspect_of("OU:2.5") == "total goals" and aspect_of("1X2") == "result"
    assert aspect_of("CS") == "exact score" and aspect_of("BTTS") == "who scores"
    assert ASPECT_OF["GB4"] == "total goals"
    with pytest.raises(KeyError):
        aspect_of("MADE_UP:1.5")


def test_the_families_are_the_kinds_of_market_in_catalog_order() -> None:
    assert FAMILIES[0] == "1X2" and "BTTS" in FAMILIES and "CS" in FAMILIES
    assert len(FAMILIES) == len(set(FAMILIES)) == 21


# --------------------------------------------------------------------------- #
# Every selection, with the market's chance and the model's
# --------------------------------------------------------------------------- #
def test_without_a_market_view_the_table_is_the_models_board() -> None:
    fixtures = fixtures_frame()
    table = selection_table(fixtures, RHO)
    assert len(table) == len(fixtures) * N_SELECTIONS
    assert not table["anchored"].any()
    assert table["p_market"].isna().all() and table["push_market"].isna().all()
    np.testing.assert_allclose(table["probability"], table["p_model"])
    np.testing.assert_allclose(table["push_probability"], table["push_model"])
    priced = price_fixtures(fixtures, RHO).set_index(KEY)
    ours = table.set_index(KEY)
    np.testing.assert_allclose(
        ours.loc[priced.index, "p_model"], priced["probability"]
    )  # exactly what the coupon prices
    live = table["probability"] > 0
    np.testing.assert_allclose(
        table.loc[live, "fair_odds"],
        (1 - table.loc[live, "push_probability"]) / table.loc[live, "probability"],
    )


def test_a_market_view_replaces_the_model_unless_the_weight_says_otherwise() -> None:
    fixtures = fixtures_frame()
    anchor = fitted_anchor(fixtures)
    market = selection_table(fixtures, RHO, anchor=anchor, weight=0.0)
    model = selection_table(fixtures, RHO, anchor=anchor, weight=1.0)
    half = selection_table(fixtures, RHO, anchor=anchor, weight=0.5)
    assert market["anchored"].all()
    np.testing.assert_allclose(market["probability"], market["p_market"])
    np.testing.assert_allclose(model["probability"], model["p_model"])
    np.testing.assert_allclose(
        half["probability"], 0.5 * half["p_market"] + 0.5 * half["p_model"]
    )
    np.testing.assert_allclose(
        half["push_probability"], 0.5 * half["push_market"] + 0.5 * half["push_model"]
    )
    assert not np.allclose(market["p_market"], market["p_model"])  # the book disagreed
    # the market board is the one the prices were made from, to the fit's accuracy
    scaled = fixtures.assign(
        lam_home=fixtures["lam_home"] * 1.15, lam_away=fixtures["lam_away"] * 0.9
    )
    truth = price_fixtures(scaled, RHO).set_index(KEY)["probability"]
    np.testing.assert_allclose(
        market.set_index(KEY)["p_market"].loc[truth.index], truth, atol=1e-6
    )


def test_a_fixture_the_market_does_not_cover_keeps_the_models_chances() -> None:
    fixtures = fixtures_frame()
    book = market_book(fixtures)
    anchor = fitted_anchor(fixtures, book[book["match_id"] != "M3"])
    table = selection_table(fixtures, RHO, anchor=anchor, weight=0.0)
    covered = table["match_id"] != "M3"
    assert (
        table.loc[covered, "anchored"].all()
        and not table.loc[~covered, "anchored"].any()
    )
    assert table.loc[~covered, "p_market"].isna().all()
    np.testing.assert_allclose(
        table.loc[~covered, "probability"], table.loc[~covered, "p_model"]
    )
    assert not np.allclose(
        table.loc[covered, "probability"], table.loc[covered, "p_model"]
    )


def test_an_anchor_that_fitted_nothing_changes_nothing() -> None:
    fixtures = fixtures_frame()
    anchor = fitted_anchor(fixtures, market_book(fixtures).iloc[0:0])
    assert anchor.rates.empty
    table = selection_table(fixtures, RHO, anchor=anchor, weight=0.0)
    assert not table["anchored"].any()
    np.testing.assert_allclose(table["probability"], table["p_model"])


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")])
def test_a_weight_outside_zero_to_one_is_refused(weight: float) -> None:
    with pytest.raises(ValueError, match="weight must be between 0 and 1"):
        selection_table(fixtures_frame(), RHO, weight=weight)


# --------------------------------------------------------------------------- #
# Choosing the picks
# --------------------------------------------------------------------------- #
def test_the_limit_price_is_fair_odds_plus_the_margin_rounded_up_to_the_cent() -> None:
    table = hand_table(
        ("M1", "OU:1.5", "over", 0.75, 0.0, 0.75, None),
        ("M1", "BTTS", "yes", 0.80, 0.0, 0.80, None),
        ("M1", "DNB", "home", 0.60, 0.20, 0.60, None),
        ("M1", "1X2", "home", 0.50, 0.0, 0.50, None),
    )
    result = choose_picks(table, PickConfig(margin=0.04, min_probability=0.4))
    limits = dict(zip(result["market_id"], result["limit_odds"], strict=True))
    assert limits["OU:1.5"] == pytest.approx(1.39)  # 1.04 / 0.75 = 1.3867
    assert limits["BTTS"] == pytest.approx(1.30)  # 1.04 / 0.80 is exactly 1.30
    assert limits["DNB"] == pytest.approx(1.40)  # (1 - 0.20 + 0.04) / 0.60
    assert limits["1X2"] == pytest.approx(2.08)
    wider = choose_picks(table, PickConfig(margin=0.10, min_probability=0.4))
    assert wider.set_index("market_id").loc["OU:1.5", "limit_odds"] == pytest.approx(
        1.47
    )


def test_a_selection_whose_stake_is_certain_to_come_back_has_no_limit_price() -> None:
    # not a real board (the chances add to more than 1): it pins the guard that a
    # limit which is not above zero is reported as missing, never as 0.00
    table = hand_table(("M1", "DNB", "home", 0.50, 1.0, 0.50, None))
    result = choose_picks(table, PickConfig(margin=0.0, min_probability=0.4))
    assert result["limit_odds"].isna().all()
    assert not result["eligible"].any() and not result["picked"].any()


def test_a_pick_needs_the_chance_and_a_limit_price_worth_taking() -> None:
    table = hand_table(
        ("M1", "OU:1.5", "over", 0.60, 0.0, 0.60, None),  # exactly the minimum chance
        ("M1", "BTTS", "yes", 0.5999, 0.0, 0.5999, None),  # a hair under
        ("M1", "1X2", "home", 0.81, 0.0, 0.81, None),  # limit 1.29: too short a price
        ("M1", "OU:3.5", "under", 0.80, 0.0, 0.80, None),  # limit exactly 1.30
        ("M1", "OU:4.5", "under", float("nan"), 0.0, 0.5, None),  # no chance, no pick
    )
    result = choose_picks(table, PickConfig(per_match=5, one_per_aspect=False))
    eligible = dict(zip(result["market_id"], result["eligible"], strict=True))
    assert eligible == {
        "OU:1.5": True,
        "BTTS": False,
        "1X2": False,
        "OU:3.5": True,
        "OU:4.5": False,
    }
    relaxed = choose_picks(
        table, PickConfig(min_odds=1.25, per_match=5, one_per_aspect=False)
    )
    assert relaxed.set_index("market_id").loc["1X2", "eligible"]


def test_both_views_must_agree_where_there_is_a_market_view() -> None:
    table = hand_table(
        ("M1", "OU:1.5", "over", 0.70, 0.0, 0.62, 0.78),  # both clear 60%
        ("M1", "BTTS", "yes", 0.65, 0.0, 0.50, 0.80),  # the model says 50%
        ("M1", "1X2", "home", 0.65, 0.0, 0.80, 0.50),  # the market says 50%
        ("M2", "OU:1.5", "over", 0.70, 0.0, 0.70, None),  # no market view: model alone
    )
    both = choose_picks(table, PickConfig(per_match=5, one_per_aspect=False))
    flags = list(both["eligible"])
    assert flags == [True, False, False, True]
    either = choose_picks(
        table, PickConfig(per_match=5, one_per_aspect=False, require_both=False)
    )
    assert list(either["eligible"]) == [True, True, True, True]


def test_a_bet_listed_under_two_names_is_picked_once() -> None:
    positions = _catalog_positions()
    shared = positions.groupby("signature")["market_id"].agg(["nunique", "size"])
    twins = positions[positions["signature"] == shared[shared["nunique"] > 1].index[0]]
    first, second = twins.iloc[0], twins.iloc[1]
    table = hand_table(
        ("M1", second["market_id"], second["selection"], 0.70, 0.0, 0.70, None),
        ("M1", first["market_id"], first["selection"], 0.70, 0.0, 0.70, None),
    )
    result = choose_picks(table, PickConfig(per_match=5, one_per_aspect=False))
    chosen = result[result["picked"]]
    assert len(chosen) == 1  # the same squares, so the same bet
    assert (
        chosen.iloc[0]["market_id"] == first["market_id"]
    )  # catalog order breaks the tie


def test_one_pick_per_aspect_unless_repeats_are_allowed() -> None:
    table = hand_table(
        ("M1", "OU:1.5", "over", 0.78, 0.0, 0.78, None),  # total goals
        ("M1", "OU:3.5", "under", 0.70, 0.0, 0.70, None),  # total goals again
        ("M1", "BTTS", "yes", 0.65, 0.0, 0.65, None),  # who scores
    )
    varied = choose_picks(table, PickConfig(per_match=5))
    assert picked_keys(varied) == {
        ("M1", "OU:1.5", "over"),
        ("M1", "BTTS", "yes"),
    }
    repeated = choose_picks(table, PickConfig(per_match=5, one_per_aspect=False))
    assert len(picked_keys(repeated)) == 3
    assert set(repeated["aspect"]) == {"total goals", "who scores"}


def test_picks_are_ranked_by_chance_and_limited_per_match() -> None:
    table = hand_table(
        ("M1", "BTTS", "yes", 0.65, 0.0, 0.65, None),
        ("M1", "OU:1.5", "over", 0.78, 0.0, 0.78, None),
        ("M1", "DC", "home_draw", 0.72, 0.0, 0.72, None),
        ("M2", "BTTS", "no", 0.61, 0.0, 0.61, None),
    )
    result = choose_picks(table, PickConfig(per_match=2))
    ranks = result.set_index(["match_id", "market_id"])["pick_rank"]
    assert ranks[("M1", "OU:1.5")] == 1 and ranks[("M1", "DC")] == 2
    assert np.isnan(ranks[("M1", "BTTS")])  # a third, over the limit of two
    assert ranks[("M2", "BTTS")] == 1
    assert result["picked"].sum() == 3
    assert list(result["match_id"]) == ["M1", "M1", "M1", "M2"]  # input order kept


def test_a_pick_can_be_limited_to_or_kept_out_of_a_kind_of_market() -> None:
    table = hand_table(
        ("M1", "OU:1.5", "over", 0.78, 0.0, 0.78, None),
        ("M1", "BTTS", "yes", 0.65, 0.0, 0.65, None),
        ("M1", "DC", "home_draw", 0.72, 0.0, 0.72, None),
    )
    only = choose_picks(table, PickConfig(only=frozenset({"BTTS", "DC"})))
    assert picked_keys(only) == {("M1", "BTTS", "yes"), ("M1", "DC", "home_draw")}
    excluded = choose_picks(table, PickConfig(exclude=frozenset({"OU", "DC"})))
    assert picked_keys(excluded) == {("M1", "BTTS", "yes")}


def test_the_picks_of_a_real_board_obey_every_rule_at_once() -> None:
    fixtures = fixtures_frame()
    table = selection_table(fixtures, RHO, anchor=fitted_anchor(fixtures), weight=0.0)
    config = PickConfig(min_probability=0.55, per_match=4)
    result = choose_picks(table, config)
    picks = result[result["picked"]]
    assert len(picks) > 0 and set(picks["match_id"]) == {"M1", "M2", "M3"}
    assert (picks["probability"] >= 0.55).all()
    assert (picks["p_model"] >= 0.55).all() and (picks["p_market"] >= 0.55).all()
    assert (picks["limit_odds"] >= 1.30).all()
    signature = _catalog_positions().set_index(["market_id", "selection"])["signature"]
    for _, mine in picks.groupby("match_id"):
        assert len(mine) <= 4
        assert mine["aspect"].is_unique
        keys = list(zip(mine["market_id"], mine["selection"], strict=True))
        assert len({signature[key] for key in keys}) == len(keys)
        ordered = mine.sort_values("pick_rank")
        assert list(ordered["pick_rank"]) == list(range(1, len(mine) + 1))
        assert ordered["probability"].is_monotonic_decreasing
    # whatever is eligible but not picked lost to a better pick: the same bet under
    # another name, the same aspect, or simply a full list of likelier picks
    twin = _catalog_positions().set_index(["market_id", "selection"])["signature"]
    for match, mine in result.groupby("match_id"):
        kept = mine[mine["picked"]]
        for _, left in mine[mine["eligible"] & ~mine["picked"]].iterrows():
            better = kept[kept["probability"] >= left["probability"]]
            same_bet = {
                twin[k]
                for k in zip(better["market_id"], better["selection"], strict=True)
            }
            beaten = (
                twin[(left["market_id"], left["selection"])] in same_bet
                or left["aspect"] in set(better["aspect"])
                or (
                    len(kept) == config.per_match
                    and left["probability"] <= kept["probability"].min()
                )
            )
            assert beaten, (match, left["market_id"], left["selection"])


def test_choosing_is_deterministic_and_leaves_the_table_alone() -> None:
    fixtures = fixtures_frame()
    table = selection_table(fixtures, RHO, anchor=fitted_anchor(fixtures))
    before = table.copy()
    first = choose_picks(table, PickConfig(min_probability=0.5))
    pd.testing.assert_frame_equal(table, before)
    pd.testing.assert_frame_equal(
        first, choose_picks(table, PickConfig(min_probability=0.5))
    )
    shuffled = table.sample(frac=1.0, random_state=4)
    assert picked_keys(
        choose_picks(shuffled, PickConfig(min_probability=0.5))
    ) == picked_keys(first)
    ranks = first.set_index(KEY)["pick_rank"].dropna()
    again = choose_picks(shuffled, PickConfig(min_probability=0.5))
    pd.testing.assert_series_equal(
        again.set_index(KEY)["pick_rank"].dropna().sort_index(), ranks.sort_index()
    )


def test_choosing_names_the_columns_a_table_is_missing() -> None:
    table = selection_table(fixtures_frame(), RHO).drop(columns=["family", "anchored"])
    with pytest.raises(ValueError, match="table is missing columns"):
        choose_picks(table)


# --------------------------------------------------------------------------- #
# Building the sheet
# --------------------------------------------------------------------------- #
LIKELY = PickConfig(min_probability=0.55)


def anchored_sheet(**changes: object) -> Sheet:
    """A sheet whose chances come from a market that disagrees with the model."""
    fixtures = fixtures_frame()
    settings: dict[str, object] = {
        "rho": RHO,
        "odds": market_book(fixtures),
        "anchor": "market_avg",
        "config": LIKELY,
        "generated_at": STAMP,
    }
    settings.update(changes)
    return build_sheet(fixtures, **settings)  # type: ignore[arg-type]


def test_a_sheet_without_prices_lists_the_models_likeliest_outcomes() -> None:
    sheet = build_sheet(fixtures_frame(), rho=RHO, config=LIKELY, generated_at=STAMP)
    assert sheet.anchor_book is None and sheet.bet_at == () and sheet.notes == ()
    assert list(sheet.picks.columns) == list(PICK_COLUMNS)
    assert list(sheet.matches.columns) == list(MATCH_COLUMNS)
    assert len(sheet.table) == 3 * N_SELECTIONS
    assert not sheet.matches["anchored"].any()
    picks = sheet.picks
    assert set(picks["match_id"]) == {"M1", "M2", "M3"}
    assert picks["p_market"].isna().all()
    assert picks["odds"].isna().all() and picks["feed_odds"].isna().all()
    assert picks["feed_book"].isna().all() and picks["meets_limit"].isna().all()
    assert (picks["bookmaker"] == "betpawa").all()
    assert list(picks["match_id"]) == sorted(picks["match_id"])  # fixtures in order
    for _, mine in picks.groupby("match_id"):
        assert list(mine["pick_rank"]) == list(range(1, len(mine) + 1))
    np.testing.assert_allclose(
        picks["refund"], picks["fair_odds"].rsub(1.0).mul(0) + picks["refund"]
    )
    live = picks["probability"].to_numpy()
    np.testing.assert_allclose(picks["fair_odds"], (1 - picks["refund"]) / live)
    assert (picks["limit_odds"] > picks["fair_odds"]).all()  # the margin is on top


def test_anchoring_to_a_book_puts_the_markets_chances_in_the_sheet() -> None:
    sheet = anchored_sheet(anchor=" Market_Avg ")
    assert sheet.anchor_book == "market_avg" and sheet.notes == ()
    assert sheet.matches["anchored"].all()
    assert sheet.picks["p_market"].notna().all()
    np.testing.assert_allclose(sheet.picks["probability"], sheet.picks["p_market"])
    first = sheet.matches.set_index("match_id").loc["M1"]
    assert first[["market_home", "market_draw", "market_away"]].sum() == pytest.approx(
        1.0
    )
    assert first[["model_home", "model_draw", "model_away"]].sum() == pytest.approx(1.0)
    assert first["market_home"] > first["model_home"]  # the book rates City higher


def test_the_names_and_kickoffs_of_the_fixtures_come_through() -> None:
    sheet = anchored_sheet()
    first = sheet.matches.set_index("match_id").loc["M1"]
    assert (first["home"], first["away"]) == ("Manchester City", "Fulham")
    assert (first["league"], first["date"]) == ("Premier League", "2026-11-22")
    assert first["kickoff"] == "15:00 UK (16:00 Douala)"
    assert anchored_sheet(local_zone=None).matches["kickoff"].iloc[0] == "15:00 UK"
    plain = fixtures_frame().drop(columns="kickoff_time")
    bare = build_sheet(plain, rho=RHO, config=LIKELY, generated_at=STAMP)
    assert (bare.matches["kickoff"] == "").all()
    row = sheet.table[
        (sheet.table["market_id"] == "1X2") & (sheet.table["selection"] == "home")
    ]
    assert (
        row.set_index("match_id").loc["M1", "description"] == "Manchester City to win"
    )


def test_a_book_with_no_prices_or_no_odds_at_all_is_reported_not_fatal() -> None:
    fixtures = fixtures_frame()
    nothing = build_sheet(fixtures, rho=RHO, anchor="market_avg", generated_at=STAMP)
    assert nothing.notes == (
        "No odds were given, so the market view of market_avg is missing",
    )
    assert not nothing.matches["anchored"].any() and len(nothing.picks) > 0
    elsewhere = anchored_sheet(odds=market_book(fixtures, "bet365"))
    assert "Anchor bookmaker 'market_avg' has no prices" in elsewhere.notes
    assert not elsewhere.matches["anchored"].any()


def test_fixtures_the_book_cannot_anchor_are_listed_by_the_model_alone() -> None:
    fixtures = fixtures_frame()
    book = market_book(fixtures)
    junk = pd.DataFrame(
        {"match_id": ["M9"], "bookmaker": ["market_avg"], "market_id": ["1X2"],
         "selection": ["home"], "odds": [2.0]}
    )  # fmt: skip
    sheet = anchored_sheet(odds=pd.concat([book[book["match_id"] != "M3"], junk]))
    assert sheet.notes == (
        "1 odds rows ignored: match is not among the fixtures",
        (
            "1 of 3 fixtures have no complete 1X2 and over/under 2.5 prices from "
            "market_avg: priced by the model alone"
        ),
    )
    anchored = sheet.matches.set_index("match_id")["anchored"]
    assert anchored.to_dict() == {"M1": True, "M2": True, "M3": False}
    third = sheet.picks[sheet.picks["match_id"] == "M3"]
    assert len(third) > 0 and third["p_market"].isna().all()
    np.testing.assert_allclose(third["probability"], third["p_model"])
    assert (
        sheet.matches.set_index("match_id").loc["M3", "market_home"]
        != sheet.matches.set_index("match_id").loc["M3", "market_home"]
    )  # NaN


def test_prices_you_can_bet_at_are_held_against_each_limit() -> None:
    fixtures = fixtures_frame()
    plain = build_sheet(fixtures, rho=RHO, config=LIKELY, generated_at=STAMP)
    odds = priced_pick(None, plain, 1, "betpawa", +0.10)
    odds = priced_pick(odds, plain, 2, "betpawa", -0.10)
    odds = priced_pick(odds, plain, 1, "bet365", +0.30)
    sheet = build_sheet(
        fixtures,
        rho=RHO,
        odds=odds,
        config=LIKELY,
        bet_at=[" BetPawa "],
        generated_at=STAMP,
    )
    assert sheet.bet_at == ("betpawa",) and sheet.notes == ()
    first = sheet.picks[sheet.picks["pick_rank"] == 1]
    assert (first["feed_book"] == "betpawa").all()
    np.testing.assert_allclose(first["feed_odds"], first["limit_odds"] + 0.10)
    assert first["meets_limit"].tolist() == [True] * len(first)
    second = sheet.picks[sheet.picks["pick_rank"] == 2]
    np.testing.assert_allclose(second["feed_odds"], second["limit_odds"] - 0.10)
    assert second["meets_limit"].tolist() == [False] * len(second)
    unpriced = sheet.picks[sheet.picks["pick_rank"] > 2]
    assert unpriced["feed_odds"].isna().all() and unpriced["meets_limit"].isna().all()
    both = build_sheet(
        fixtures,
        rho=RHO,
        odds=odds,
        config=LIKELY,
        bet_at=["betpawa", "BET365"],
        generated_at=STAMP,
    )
    assert both.bet_at == ("bet365", "betpawa")
    best = both.picks[both.picks["pick_rank"] == 1]
    assert (best["feed_book"] == "bet365").all()  # the better of the two prices
    np.testing.assert_allclose(best["feed_odds"], best["limit_odds"] + 0.30)
    missing = build_sheet(
        fixtures,
        rho=RHO,
        odds=odds,
        config=LIKELY,
        bet_at=["betpawa", "nobody"],
        generated_at=STAMP,
    )
    assert missing.notes == ("No prices from nobody",)
    unseen = build_sheet(
        fixtures, rho=RHO, odds=odds, config=LIKELY, generated_at=STAMP
    )
    assert unseen.picks["feed_odds"].isna().all()  # no bookmaker named, no price shown


def test_a_price_exactly_at_the_limit_is_enough() -> None:
    fixtures = fixtures_frame()
    plain = build_sheet(fixtures, rho=RHO, config=LIKELY, generated_at=STAMP)
    odds = priced_pick(None, plain, 1, "betpawa", 0.0)
    sheet = build_sheet(
        fixtures,
        rho=RHO,
        odds=odds,
        config=LIKELY,
        bet_at=["betpawa"],
        generated_at=STAMP,
    )
    first = sheet.picks[sheet.picks["pick_rank"] == 1]
    assert (first["feed_odds"] == first["limit_odds"]).all()
    assert first["meets_limit"].tolist() == [True] * len(first)
    text = format_sheet(sheet)
    assert "✔ pays enough" in text and "✘ too short" not in text
    cent_short = priced_pick(None, plain, 1, "betpawa", -0.01)
    short = build_sheet(
        fixtures,
        rho=RHO,
        odds=cent_short,
        config=LIKELY,
        bet_at=["betpawa"],
        generated_at=STAMP,
    )
    assert short.picks[short.picks["pick_rank"] == 1]["meets_limit"].tolist() == [
        False
    ] * len(first)


def test_the_price_template_names_its_bookmaker_in_lower_case() -> None:
    sheet = anchored_sheet(template_book=" BetKing ")
    assert (sheet.picks["bookmaker"] == "betking").all()
    assert list(sheet.picks.columns[: len(TEMPLATE_COLUMNS)]) == list(TEMPLATE_COLUMNS)


def test_fixtures_without_goal_rates_are_skipped_and_reported() -> None:
    fixtures = fixtures_frame().assign(lam_home=[1.8, np.nan, 1.4])
    sheet = build_sheet(fixtures, rho=RHO, config=LIKELY, generated_at=STAMP)
    assert sheet.notes == ("1 fixtures skipped: no usable goal rates",)
    assert set(sheet.matches["match_id"]) == {"M1", "M3"}


def test_a_goal_rate_of_zero_or_below_is_not_usable_either() -> None:
    fixtures = fixtures_frame().assign(
        lam_home=[1.8, 0.0, 1.4], lam_away=[0.9, 1.2, -0.3]
    )
    sheet = build_sheet(fixtures, rho=RHO, config=LIKELY, generated_at=STAMP)
    assert sheet.notes == ("2 fixtures skipped: no usable goal rates",)
    assert set(sheet.matches["match_id"]) == {"M1"}
    assert set(sheet.picks["match_id"]) <= {"M1"}


def test_no_fixtures_gives_an_empty_sheet_that_can_still_be_shown_and_saved(
    tmp_path: Path,
) -> None:
    sheet = build_sheet(fixtures_frame().iloc[0:0], rho=RHO, generated_at=STAMP)
    assert sheet.table.empty and sheet.picks.empty and sheet.matches.empty
    assert list(sheet.picks.columns) == list(PICK_COLUMNS)
    assert sheet.notes == ("No fixtures to list",)
    text = format_sheet(sheet)
    assert "No pick met the rules." in text and "Nothing was scanned" in text
    assert "Data notes:\n• No fixtures to list" in text
    text_path, template_path, everything_path = save_sheet(sheet, tmp_path)
    assert text_path.exists() and template_path.exists() and everything_path.exists()
    assert pd.read_csv(template_path).empty


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"fixtures": fixtures_frame().drop(columns="lam_away")},
            "fixtures is missing columns",
        ),
        ({"fixtures": pd.concat([fixtures_frame()] * 2)}, "repeated match_id"),
        ({"top": -1}, "top cannot be negative"),
        ({"weight": 1.5}, "weight must be between 0 and 1"),
        ({"anchor": "market_avg", "demargin": "nope"}, "unknown margin-removal method"),
    ],
)
def test_a_sheet_refuses_inputs_that_cannot_be_used(
    change: dict[str, object], message: str
) -> None:
    arguments: dict[str, object] = {
        "fixtures": fixtures_frame(),
        "rho": RHO,
        "odds": market_book(fixtures_frame()),
    }
    arguments.update(change)
    with pytest.raises(ValueError, match=message):
        build_sheet(**arguments)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# The text
# --------------------------------------------------------------------------- #
def best_picks_section(text: str) -> list[str]:
    heading = "BEST PICKS (one per match, likeliest first)\n"
    return text.split(heading)[1].split("\n\n")[0].splitlines()


def test_the_text_opens_with_the_rules_and_the_best_pick_of_each_match() -> None:
    sheet = anchored_sheet()
    text = format_sheet(sheet)
    lines = text.splitlines()
    assert lines[0] == "⚽ PICK SHEET · Sun 22 Nov 2026"
    assert (
        "Rules: chance at least 55% · limit price at least 1.30 · margin over fair odds 4% "
        "· up to 3 per match, one per aspect (result, total goals, who scores)"
    ) in lines
    assert (
        "Chances: the market_avg prices, margin removed, worked out for every market; "
        "a pick needs 55% from the model too"
    ) in lines
    picks = sheet.picks
    expected = float(picks["probability"].sum())
    assert (
        f"3 fixtures · {len(picks)} picks · average chance {picks['probability'].mean():.0%} "
        f"· about {expected:.1f} hits expected"
    ) in lines
    table = sheet.table
    kinds = picks["market_id"].map(lambda m: m.split(":")[0]).nunique()
    assert (
        f"Scanned {len(table):,} selections in 55 markets; {int(table['eligible'].sum()):,} "
        f"passed the rules; the picks come from {kinds} different markets"
    ) in lines
    best = picks[picks["pick_rank"] == 1].sort_values("probability", ascending=False)
    section = best_picks_section(text)
    assert len(section) == len(best) == 3
    for line, (_, pick) in zip(section, best.iterrows(), strict=True):
        assert (
            f"{pick['home']} vs {pick['away']}: {pick['description']} "
            f"{pick['probability']:.0%}, take at {pick['limit_odds']:.2f}+"
        ) in line
    assert section[0].startswith("1. ") and section[2].startswith("3. ")
    assert sorted(
        float(line.split(", take")[0].rsplit(" ", 1)[1].rstrip("%")) for line in section
    ) == [
        float(line.split(", take")[0].rsplit(" ", 1)[1].rstrip("%"))
        for line in reversed(section)
    ]  # likeliest first


def test_every_match_shows_the_market_and_the_model_side_by_side_with_its_picks() -> (
    None
):
    sheet = anchored_sheet()
    text = format_sheet(sheet)
    block = text.split("MATCH BY MATCH\n\n")[1].split("\n\n")[0].splitlines()
    assert block[0] == "1) Manchester City vs Fulham"
    assert block[1] == "   Premier League · 2026-11-22 · 15:00 UK (16:00 Douala)"
    row = sheet.matches.set_index("match_id").loc["M1"]
    assert block[2] == (
        f"   Home / draw / away: market {row['market_home']:.0%} / {row['market_draw']:.0%} "
        f"/ {row['market_away']:.0%} · model {row['model_home']:.0%} / "
        f"{row['model_draw']:.0%} / {row['model_away']:.0%}"
    )
    mine = sheet.picks[sheet.picks["match_id"] == "M1"]
    pick_lines = [line for line in block if line.startswith("   ➜ ")]
    assert len(pick_lines) == len(mine)
    for line, (_, pick) in zip(pick_lines, mine.iterrows(), strict=True):
        assert line.startswith(
            f"   ➜ {pick['description']} · {pick['probability']:.0%} · "
            f"fair {pick['fair_odds']:.2f} · take at {pick['limit_odds']:.2f} or better"
        )
    assert (
        "Chance = how often the pick should win. Limit = fair odds plus the 4% margin"
        in text
    )
    assert "Prices below 1.30 are ignored by python -m src.coupon" in text


def test_the_text_says_when_the_chances_are_the_models_alone() -> None:
    text = format_sheet(
        build_sheet(fixtures_frame(), rho=RHO, config=LIKELY, generated_at=STAMP)
    )
    assert "Chances: the model alone (no market prices to check it against)" in text
    assert "Home / draw / away: model " in text and "(no market prices)" in text
    assert "Home / draw / away: market" not in text
    anchorless = format_sheet(
        anchored_sheet(odds=market_book(fixtures_frame(), "bet365"))
    )
    assert "Chances: the model alone" in anchorless  # a book that fitted nothing


def test_a_model_weight_shows_in_the_chances_line() -> None:
    mixed = format_sheet(
        anchored_sheet(weight=0.25, weight_source="fitted, blend.json")
    )
    assert (
        "Chances: 75% the market_avg prices, 25% model (fitted, blend.json); "
        "a pick needs 55% from the model too"
    ) in mixed
    relaxed = format_sheet(
        anchored_sheet(config=PickConfig(min_probability=0.55, require_both=False))
    )
    assert "worked out for every market\n" in relaxed and "a pick needs" not in relaxed


def test_the_number_of_best_picks_listed_can_be_changed_or_switched_off() -> None:
    assert "BEST PICKS" not in format_sheet(anchored_sheet(top=0))
    assert "MATCH BY MATCH" in format_sheet(anchored_sheet(top=0))
    assert len(best_picks_section(format_sheet(anchored_sheet(top=2)))) == 2
    assert len(best_picks_section(format_sheet(anchored_sheet(top=99)))) == 3


def test_a_stake_that_comes_back_on_the_line_is_said_so() -> None:
    config = PickConfig(min_probability=0.4, only=frozenset({"DNB"}), per_match=1)
    sheet = anchored_sheet(config=config)
    refunds = sheet.picks["refund"]
    assert (refunds > 0.05).all()
    text = format_sheet(sheet)
    for refund in refunds:
        assert f"(stake back if it lands on the line, {refund:.0%})" in text
    assert "stake back" not in format_sheet(
        anchored_sheet(config=PickConfig(min_probability=0.55, only=frozenset({"OU"})))
    )


def test_the_price_a_bookmaker_pays_is_judged_against_the_limit_in_the_text() -> None:
    fixtures = fixtures_frame()
    plain = build_sheet(fixtures, rho=RHO, config=LIKELY, generated_at=STAMP)
    odds = priced_pick(None, plain, 1, "betpawa", +0.10)
    odds = priced_pick(odds, plain, 2, "betpawa", -0.10)
    text = format_sheet(
        build_sheet(
            fixtures,
            rho=RHO,
            odds=odds,
            config=LIKELY,
            bet_at=["betpawa"],
            generated_at=STAMP,
        )
    )
    first = plain.picks[plain.picks["pick_rank"] == 1].iloc[0]
    second = plain.picks[plain.picks["pick_rank"] == 2].iloc[0]
    assert (
        f"     betpawa pays {first['limit_odds'] + 0.10:.2f}: ✔ pays enough "
        f"(limit {first['limit_odds']:.2f})"
    ) in text
    assert (
        f"     betpawa pays {second['limit_odds'] - 0.10:.2f}: ✘ too short "
        f"(limit {second['limit_odds']:.2f})"
    ) in text


def test_a_sheet_with_no_pick_says_so_and_how_much_it_looked_at() -> None:
    sheet = anchored_sheet(config=PickConfig(min_probability=0.999))
    assert sheet.picks.empty and len(sheet.table) == 3 * N_SELECTIONS
    text = format_sheet(sheet)
    assert "No pick met the rules." in text
    assert "Scanned 624 selections in 55 markets; 0 passed the rules" in text
    assert "BEST PICKS" not in text and "MATCH BY MATCH" not in text


def test_data_notes_close_the_text() -> None:
    sheet = anchored_sheet(odds=market_book(fixtures_frame(), "bet365"))
    text = format_sheet(sheet)
    assert text.endswith("Data notes:\n• Anchor bookmaker 'market_avg' has no prices")


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def test_the_sheet_is_saved_as_text_template_and_every_selection(
    tmp_path: Path,
) -> None:
    sheet = anchored_sheet()
    text_path, template_path, everything_path = save_sheet(sheet, tmp_path / "picks")
    assert [p.name for p in (text_path, template_path, everything_path)] == [
        "picks_2026-11-22_0900.txt",
        "picks_2026-11-22_0900.csv",
        "picks_all_2026-11-22_0900.csv",
    ]
    assert text_path.read_text(encoding="utf-8") == format_sheet(sheet) + "\n"
    template = pd.read_csv(template_path)
    assert list(template.columns) == list(PICK_COLUMNS)
    assert template["odds"].isna().all() and (template["bookmaker"] == "betpawa").all()
    assert len(template) == len(sheet.picks)
    everything = pd.read_csv(everything_path)
    assert len(everything) == 3 * N_SELECTIONS
    assert int(everything["picked"].sum()) == len(template)
    assert {"probability", "p_model", "p_market", "eligible", "description"} <= set(
        everything.columns
    )


# --------------------------------------------------------------------------- #
# From the sheet to the coupon
# --------------------------------------------------------------------------- #
def test_a_filled_in_template_is_judged_by_the_coupon_at_exactly_the_limits(
    tmp_path: Path,
) -> None:
    fixtures = fixtures_frame()
    feed = market_book(fixtures)
    sheet = anchored_sheet()
    _, template_path, _ = save_sheet(sheet, tmp_path)
    template = pd.read_csv(template_path)
    config = ValueConfig(
        model_weight=0.0, min_probability=0.55, max_odds=3.0, max_bets_per_match=3
    )

    def coupon_for(prices: pd.DataFrame) -> pd.DataFrame:
        odds = pd.concat([feed, prices[list(ODDS_COLUMNS)]], ignore_index=True)
        return make_coupon(
            fixtures, odds, rho=RHO, config=config, anchor="market_avg",
            bet_at=["betpawa"], stake_step=0.0, generated_at=STAMP,
        ).bets  # fmt: skip

    picks = set(
        zip(
            template["match_id"],
            template["market_id"],
            template["selection"],
            strict=True,
        )
    )
    generous = coupon_for(template.assign(odds=template["limit_odds"] + 0.02))
    bets = set(
        zip(
            generous["match_id"],
            generous["market_id"],
            generous["selection"],
            strict=True,
        )
    )
    assert (
        bets == picks and len(picks) > 3
    )  # every pick is a bet, in every kind of market
    assert (generous["bookmaker"] == "betpawa").all()
    assert (generous["reference_source"] == "market-implied").all()
    assert (generous["edge"] >= 0.04).all()
    assert (generous["p_final"] >= 0.55).all()
    stingy = coupon_for(template.assign(odds=template["limit_odds"] - 0.05))
    assert stingy.empty  # a price under the limit never makes a bet
    blank = make_coupon(
        fixtures, pd.concat([feed, template[list(ODDS_COLUMNS)]], ignore_index=True),
        rho=RHO, config=config, anchor="market_avg", bet_at=["betpawa"], generated_at=STAMP,
    )  # fmt: skip
    assert blank.bets.empty
    assert any("odds rows ignored: price left blank" in note for note in blank.notes)
    assert "No value bets" in format_coupon(blank)


# --------------------------------------------------------------------------- #
# Settling a sheet
# --------------------------------------------------------------------------- #
RESULTS = pd.DataFrame(
    {"match_id": ["M1", "M2"], "home_goals": [2, 0], "away_goals": [1, 0]}
)  # M3 has not been played


def flag(
    settled: pd.DataFrame, match: str, market: str, selection: str, column: str
) -> bool:
    row = settled[
        (settled["match_id"] == match)
        & (settled["market_id"] == market)
        & (settled["selection"] == selection)
    ]
    assert len(row) == 1
    return bool(row.iloc[0][column])


def test_settling_marks_what_won_what_was_refunded_and_what_is_still_to_play() -> None:
    table = anchored_sheet().table
    settled = settle_picks(table, RESULTS)
    assert len(settled) == len(table)
    assert {"settled", "won", "push"} <= set(settled.columns)
    assert "odds" not in settled.columns and "profit" not in settled.columns
    assert flag(settled, "M1", "1X2", "home", "won")  # 2-1
    assert not flag(settled, "M1", "1X2", "draw", "won")
    assert flag(settled, "M1", "OU:2.5", "over", "won") and flag(
        settled, "M1", "BTTS", "yes", "won"
    )
    assert flag(settled, "M1", "AH:-1", "home", "push")  # won by exactly one goal
    assert not flag(settled, "M1", "AH:-1", "home", "won")
    assert flag(settled, "M2", "1X2", "draw", "won") and flag(
        settled, "M2", "OU:1.5", "under", "won"
    )
    unplayed = settled[settled["match_id"] == "M3"]
    assert not unplayed["settled"].any() and not unplayed["won"].any()
    assert settled[settled["match_id"] != "M3"]["settled"].all()


def test_settling_names_what_it_cannot_use() -> None:
    table = anchored_sheet().table
    with pytest.raises(ValueError, match="table is missing columns"):
        settle_picks(table.drop(columns="market_id"), RESULTS)
    with pytest.raises(ValueError, match="more than one row"):
        settle_picks(table, pd.concat([RESULTS, RESULTS]))
    with pytest.raises(ValueError, match="results is missing columns"):
        settle_picks(table, RESULTS.drop(columns="away_goals"))


def test_calibration_bands_set_the_chance_against_how_often_it_won() -> None:
    settled = pd.DataFrame(
        {
            "probability": [0.0, 0.05, 0.08, 0.55, 0.58, 0.95, 1.0, 0.65, 0.30],
            "push_probability": [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0.2,
                0,
            ],  # a refundable bet is left out
            "settled": [
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
            ],  # so is an unplayed one
            "won": [False, False, True, True, False, True, True, False, False],
        }
    )
    bands = calibration_bands(settled)
    assert list(bands["band"]) == ["0% to 10%", "50% to 60%", "90% to 100%"]
    assert list(bands["n"]) == [3, 2, 2]
    np.testing.assert_allclose(bands["expected"], [0.13 / 3, 0.565, 0.975])
    np.testing.assert_allclose(bands["actual"], [1 / 3, 0.5, 1.0])
    empty = calibration_bands(settled.assign(settled=False))
    assert empty.empty and list(empty.columns) == ["band", "n", "expected", "actual"]


def test_a_settled_sheet_reads_picks_first_then_totals_and_calibration() -> None:
    settled = settle_picks(anchored_sheet().table, RESULTS)
    text = format_settlement(settled, "picks_all_2026-11-22_0900.csv")
    lines = text.splitlines()
    assert lines[0] == "PICK SHEET RESULTS · picks_all_2026-11-22_0900.csv"
    assert lines[1] == "2 of 3 matches have a final score."
    picks = settled[settled["settled"] & settled["picked"]]
    won, pushed = int(picks["won"].sum()), int(picks["push"].sum())
    n, expected = len(picks), float(picks["probability"].sum())
    summary = (
        f"Picks: {n} settled · {won} won ({won / n:.0%}) · expected {expected:.1f} "
        f"({expected / n:.0%})" + (f" · {pushed} stake back" if pushed else "")
    )
    assert lines[2] == summary
    marks = [
        line.split(" ", 3)[2]
        for line in lines
        if line.startswith("  ") and " vs " in line
    ]
    assert len(marks) == n
    assert marks.count("✔") == won and marks.count("↺") == pushed
    assert marks.count("✘") == n - won - pushed
    first = picks.sort_values(["match_id", "pick_rank"]).iloc[0]
    assert (
        f"  {'✔' if first['won'] else '✘'} {first['home']} vs {first['away']} · "
        f"{first['description']} · chance {first['probability']:.0%}"
    ) in lines
    assert "Every selection of those matches, by the chance the sheet gave it:" in lines
    assert any(line.startswith("  chance") and "expected" in line for line in lines)
    whole = settled[settled["settled"] & (settled["push_probability"] < 1e-12)]
    outcome = whole["won"].to_numpy(dtype="float64")

    def brier(column: str) -> float:
        return float(np.mean((whole[column].to_numpy(dtype="float64") - outcome) ** 2))

    assert (
        "Brier score on market-anchored matches (lower is better): "
        f"model {brier('p_model'):.4f} · market {brier('p_market'):.4f} · "
        f"sheet {brier('probability'):.4f} ({len(whole):,} selections)"
    ) in lines
    assert lines[-1].startswith(
        "A few matches say little: judge the sheet over many weekends"
    )


def test_a_sheet_without_a_market_view_has_no_brier_comparison() -> None:
    sheet = build_sheet(fixtures_frame(), rho=RHO, config=LIKELY, generated_at=STAMP)
    text = format_settlement(settle_picks(sheet.table, RESULTS))
    assert "Brier" not in text and text.startswith("PICK SHEET RESULTS\n")


def test_an_unplayed_sheet_says_there_is_nothing_to_judge_yet() -> None:
    settled = settle_picks(anchored_sheet().table, RESULTS.iloc[0:0])
    text = format_settlement(settled)
    assert "0 of 3 matches have a final score." in text
    assert "No settled picks yet." in text
    assert "Every selection of those matches" not in text and "Brier" not in text


def test_a_saved_table_without_names_or_picks_is_still_settled_readably() -> None:
    settled = settle_picks(anchored_sheet().table, RESULTS)
    bare = settled.drop(columns=["home", "away", "description"])
    text = format_settlement(bare)
    first = (
        settled[settled["settled"] & settled["picked"]]
        .sort_values(["match_id", "pick_rank"])
        .iloc[0]
    )
    assert (
        f" {first['match_id']} · {first['market_id']} {first['selection']} · chance "
        in text
    )
    no_picks = format_settlement(settled.drop(columns="picked"))
    assert (
        "No settled picks yet." in no_picks
        and "Every selection of those matches" in no_picks
    )


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #
def base_args(tmp_path: Path, art: dict[str, Path]) -> list[str]:
    return [
        "--model", str(art["model"]),
        "--blend", str(tmp_path / "blend.json"),
        "--registry", str(tmp_path / "no_registry.yaml"),
        "--output-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def written_inputs(tmp_path: Path, art: dict[str, Path]) -> dict[str, Path]:
    """Upcoming fixtures, and odds for them from two made-up bookmakers."""
    upcoming = pd.read_parquet(art["features"]).tail(6).reset_index(drop=True)
    bundle = load_bundle(art["model"])
    rates = predict_rates(bundle, upcoming)
    fixtures = upcoming.assign(lam_home=rates["lam_home"], lam_away=rates["lam_away"])
    odds = simulated_odds(price_fixtures(fixtures, bundle.calibration.rho), seed=3)
    paths = {"fixtures": tmp_path / "upcoming.parquet", "odds": tmp_path / "odds.csv"}
    upcoming.to_parquet(paths["fixtures"], index=False)
    odds.to_csv(paths["odds"], index=False)
    return paths


def picks_of(tmp_path: Path) -> pd.DataFrame:
    (template,) = (tmp_path / "out").glob("picks_2*.csv")
    return pd.read_csv(template)


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_writes_the_sheet_and_prints_it(
    tmp_path: Path,
    artifacts: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    args = [
        "--fixtures", str(paths["fixtures"]), "--odds", str(paths["odds"]),
        "--anchor", "sim_sharp", "--bet-at", "sim_soft", "--weight", "0",
        "--min-probability", "0.5", *base_args(tmp_path, artifacts),
    ]  # fmt: skip
    with caplog.at_level(logging.INFO):
        assert main(args) == 0
    printed = capsys.readouterr().out
    assert "PICK SHEET" in printed
    assert (
        "Chances: the sim_sharp prices, margin removed, worked out for every market"
        in printed
    )
    assert "sim_soft pays" in printed  # the price you can bet at, beside the limit
    assert "Pick sheet:" in caplog.text
    out = tmp_path / "out"
    assert (
        len(list(out.glob("picks_2*.txt"))) == len(list(out.glob("picks_2*.csv"))) == 1
    )
    assert len(list(out.glob("picks_all_*.csv"))) == 1
    template = picks_of(tmp_path)
    assert len(template) > 0 and template["odds"].isna().all()
    assert (
        template["market_id"].map(lambda m: m.split(":")[0]).nunique() > 1
    )  # not just 1X2


@pytest.mark.usefixtures("isolated_logging")
def test_the_command_runs_on_the_model_alone_without_any_odds(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    args = [
        "--fixtures",
        str(paths["fixtures"]),
        "--min-probability",
        "0.5",
        *base_args(tmp_path, artifacts),
    ]
    assert main(args) == 0
    assert "Chances: the model alone" in capsys.readouterr().out
    assert len(picks_of(tmp_path)) > 0


@pytest.mark.usefixtures("isolated_logging")
def test_the_model_weight_comes_from_the_command_line_or_the_default(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    args = [
        "--fixtures", str(paths["fixtures"]), "--odds", str(paths["odds"]),
        "--anchor", "sim_sharp", *base_args(tmp_path, artifacts),
    ]  # fmt: skip
    assert main(args) == 0  # no blend file: the cautious default
    assert "25% model (default, not fitted)" in capsys.readouterr().out
    assert main([*args, "--weight", "0.4"]) == 0
    assert (
        "60% the sim_sharp prices, 40% model (set on the command line)"
        in capsys.readouterr().out
    )


@pytest.mark.usefixtures("isolated_logging")
def test_what_counts_as_a_pick_can_be_changed_from_the_command_line(
    tmp_path: Path, artifacts: dict[str, Path]
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    common = [
        "--fixtures", str(paths["fixtures"]), "--odds", str(paths["odds"]),
        "--anchor", "sim_sharp", "--weight", "0", "--min-probability", "0.5",
    ]  # fmt: skip

    def run(*extra: str) -> Path:
        out = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
        arguments = [
            *common,
            *extra,
            "--model", str(artifacts["model"]),
            "--blend", str(tmp_path / "blend.json"),
            "--registry", str(tmp_path / "none.yaml"),
            "--output-dir", str(out),
        ]  # fmt: skip
        assert main(arguments) == 0
        return out

    def picks(out: Path) -> pd.DataFrame:
        (template,) = out.glob("picks_2*.csv")
        return pd.read_csv(template)

    def everything(out: Path) -> pd.DataFrame:
        (saved,) = out.glob("picks_all_*.csv")
        return pd.read_csv(saved).set_index(KEY)

    default = picks(run())
    single = picks(run("--per-match", "1"))
    assert single.groupby("match_id").size().max() == 1 and len(single) < len(default)
    assert set(picks(run("--only", "btts"))["market_id"]) == {"BTTS"}  # any case
    left = set(picks(run("--exclude", "1X2", "OU"))["market_id"])
    assert left and not {"1X2", "OU:2.5", "OU:1.5"} & left
    assert picks(run("--min-odds", "1.6"))["limit_odds"].min() >= 1.6
    assert len(picks(run("--either-view"))) >= len(default)
    assert len(picks(run("--repeat-aspects", "--per-match", "8"))) > len(default)
    assert len(picks(run("--top", "0"))) == len(
        default
    )  # the text changes, not the picks
    # a bigger margin asks a higher price for every selection (the list itself changes,
    # because likelier selections now clear the minimum price)
    narrow, wide = everything(run()), everything(run("--margin", "0.15"))
    assert (wide["limit_odds"] > narrow["limit_odds"]).all()


@pytest.mark.usefixtures("isolated_logging")
def test_problems_with_the_inputs_give_exit_code_one_and_a_clear_message(
    tmp_path: Path, artifacts: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    base = base_args(tmp_path, artifacts)
    fixtures = ["--fixtures", str(paths["fixtures"])]
    (tmp_path / "broken.pkl").write_bytes(b"not a pickle")
    (tmp_path / "odds.txt").write_text("x", encoding="utf-8")
    pd.DataFrame({"match_id": ["a"]}).to_csv(tmp_path / "thin.csv", index=False)
    model = ["--model", str(artifacts["model"])]
    cases = (
        (
            [*fixtures, *base[2:], "--model", str(tmp_path / "nope.pkl")],
            "python -m src.build_model",
        ),
        (
            [*fixtures, *base[2:], "--model", str(tmp_path / "broken.pkl")],
            "Cannot load the model",
        ),
        (
            ["--fixtures", str(tmp_path / "gone.parquet"), *base],
            "Cannot build the pick sheet",
        ),
        (
            [*fixtures, "--odds", str(tmp_path / "odds.txt"), *base],
            "expected a .parquet or .csv file",
        ),
        (
            [*fixtures, "--odds", str(tmp_path / "thin.csv"), *base],
            "odds is missing columns",
        ),
        ([*fixtures, "--only", "nonsense", *base], "unknown kinds of market"),
        ([*fixtures, "--min-probability", "1.5", *base], "min_probability"),
        ([*fixtures, "--weight", "2", *base], "weight must be between 0 and 1"),
    )
    assert model == base[:2]
    with caplog.at_level(logging.ERROR):
        for arguments, message in cases:
            caplog.clear()
            assert main(arguments) == 1, message
            assert message in caplog.text, message
    assert (
        not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True
    )


def test_the_command_line_refuses_confusing_combinations(tmp_path: Path) -> None:
    for args in (
        [],  # nothing to do
        ["--fixtures", "f.parquet", "--settle", "s.csv"],  # one or the other
        ["--fixtures", "f.parquet", "--top", "-1"],
        ["--fixtures", "f.parquet", "--demargin", "nope"],
    ):
        with pytest.raises(SystemExit) as stopped:
            main(args)
        assert stopped.value.code == 2


@pytest.mark.usefixtures("isolated_logging")
def test_a_saved_sheet_can_be_scored_against_the_results_from_the_command_line(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    paths = written_inputs(tmp_path, artifacts)
    args = [
        "--fixtures", str(paths["fixtures"]), "--odds", str(paths["odds"]),
        "--anchor", "sim_sharp", "--min-probability", "0.5", *base_args(tmp_path, artifacts),
    ]  # fmt: skip
    assert main(args) == 0
    capsys.readouterr()
    (saved,) = (tmp_path / "out").glob("picks_all_*.csv")
    everything = pd.read_csv(saved)
    matches = list(dict.fromkeys(everything["match_id"]))
    results = pd.DataFrame(
        {
            "match_id": matches[:4],
            "home_goals": [2, 0, 1, 3],
            "away_goals": [1, 0, 1, 0],
        }
    )
    results.to_csv(tmp_path / "results.csv", index=False)
    assert (
        main(["--settle", str(saved), "--results", str(tmp_path / "results.csv")]) == 0
    )
    printed = capsys.readouterr().out
    assert printed.startswith(f"PICK SHEET RESULTS · {saved.name}")
    assert "4 of 6 matches have a final score." in printed
    assert "Picks:" in printed and "Brier score on market-anchored matches" in printed
    # two saved sheets are scored together, each against the same results
    again = tmp_path / "second"
    assert main([*args[:-2], "--output-dir", str(again)]) == 0
    capsys.readouterr()
    (second,) = again.glob("picks_all_*.csv")
    both = [
        "--settle",
        str(saved),
        str(second),
        "--results",
        str(tmp_path / "results.csv"),
    ]
    assert main(both) == 0
    assert (
        f"PICK SHEET RESULTS · {saved.name}, {second.name}" in capsys.readouterr().out
    )


@pytest.mark.usefixtures("isolated_logging")
def test_scoring_a_sheet_reports_unusable_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sheet = anchored_sheet()
    saved = save_sheet(sheet, tmp_path)[2]
    results = tmp_path / "results.csv"
    RESULTS.to_csv(results, index=False)
    RESULTS.drop(columns="home_goals").to_csv(tmp_path / "thin.csv", index=False)
    (tmp_path / "junk.csv").write_text('a,b\n"unclosed', encoding="utf-8")
    cases = (
        (
            ["--settle", str(tmp_path / "gone.csv"), "--results", str(results)],
            "Cannot settle the sheet",
        ),
        (
            ["--settle", str(saved), "--results", str(tmp_path / "missing.csv")],
            "Cannot settle the sheet",
        ),
        (
            ["--settle", str(saved), "--results", str(tmp_path / "thin.csv")],
            "results is missing columns",
        ),
        (
            ["--settle", str(tmp_path / "junk.csv"), "--results", str(results)],
            "Cannot settle the sheet",
        ),
        (
            ["--settle", str(results), "--results", str(results)],
            "table is missing columns",
        ),
    )
    with caplog.at_level(logging.ERROR):
        for arguments, message in cases:
            caplog.clear()
            assert main(arguments) == 1, arguments
            assert message in caplog.text, (arguments, caplog.text)
