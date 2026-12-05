"""Tests for the weekly coupon."""

from __future__ import annotations

import json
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
    BET_COLUMNS,
    COUPON_MAX_ODDS,
    COUPON_MIN_PROBABILITY,
    DEMO_BOOKS,
    MIN_QUOTED_ODDS,
    ODDS_COLUMNS,
    SUMMARY_BOOKS,
    Coupon,
    _add_names,
    _display,
    _read_odds,
    build_offers,
    clean_odds,
    format_coupon,
    held_back,
    main,
    make_coupon,
    pretty_team,
    price_fixtures,
    round_stakes,
    save_coupon,
    simulated_odds,
    split_message,
)
from src.markets import fixture_markets
from src.upcoming import BOOK_LABELS
from src.value import ValueConfig

RHO = -0.05
STAMP = datetime(2026, 11, 6, 9, 0, tzinfo=UTC)  # a Friday
TRUST_MODEL = ValueConfig(model_weight=1.0)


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
            "date": ["2026-11-07", "2026-11-08", "2026-11-07"],
        }
    )


def book(
    fixtures: pd.DataFrame, name: str = "betpawa", margin: float = 0.06
) -> pd.DataFrame:
    """A bookmaker pricing every selection at the model's fair odds, less ``margin``."""
    priced = price_fixtures(fixtures, RHO)
    odds = np.maximum(priced["fair_odds"].to_numpy() / (1.0 + margin), MIN_QUOTED_ODDS)
    return pd.DataFrame(
        {
            "match_id": priced["match_id"],
            "bookmaker": name,
            "market_id": priced["market_id"],
            "selection": priced["selection"],
            "odds": odds,
        }
    )


def generous(
    odds: pd.DataFrame, match: str, market: str, selection: str, factor: float
) -> pd.DataFrame:
    """The same prices, except one selection pays ``factor`` times as much."""
    target = (
        (odds["match_id"] == match)
        & (odds["market_id"] == market)
        & (odds["selection"] == selection)
    )
    assert target.sum() == 1
    return odds.assign(odds=np.where(target, odds["odds"] * factor, odds["odds"]))


def priced_at(
    odds: pd.DataFrame, match: str, market: str, selection: str, price: float
) -> pd.DataFrame:
    """The same prices, except one selection is offered at exactly ``price``."""
    target = (
        (odds["match_id"] == match)
        & (odds["market_id"] == market)
        & (odds["selection"] == selection)
    )
    assert target.sum() == 1
    return odds.assign(odds=np.where(target, price, odds["odds"]))


# --------------------------------------------------------------------------- #
# Odds
# --------------------------------------------------------------------------- #
def test_clean_odds_keeps_good_rows_and_reports_the_rest() -> None:
    odds = pd.DataFrame(
        {
            "match_id": ["M1", "M1", "M1", "M9", "M1", "M1", "M1", "M1"],
            "bookmaker": [" BetPawa ", "betpawa", "betpawa", "betpawa", "betpawa", "betpawa", "betpawa", "other"],
            "market_id": ["1X2", "1X2", "1X2", "1X2", "NOPE", "OU:2.5", "OU:2.5", "OU:2.5"],
            "selection": ["home", "draw", "away", "home", "x", "over", "over", "over"],
            "odds": [2.0, "abc", 0.9, 2.0, 2.0, 1.9, 2.1, 2.2],
        }
    )  # fmt: skip
    clean, notes = clean_odds(odds, ["M1", "M2"])
    assert list(clean.columns) == [
        "match_id",
        "bookmaker",
        "market_id",
        "selection",
        "odds",
    ]
    assert set(clean["bookmaker"]) == {"betpawa", "other"}  # trimmed and lower-cased
    kept = clean.set_index(["bookmaker", "market_id", "selection"])["odds"]
    assert kept.loc[("betpawa", "1X2", "home")] == 2.0
    assert kept.loc[("betpawa", "OU:2.5", "over")] == 2.1  # the later of two repeats
    assert kept.loc[("other", "OU:2.5", "over")] == 2.2
    assert len(clean) == 3
    joined = "\n".join(notes)
    assert "2 odds rows ignored: price is not a number above 1" in joined
    assert "1 odds rows ignored: match is not among the fixtures" in joined
    assert "1 odds rows ignored: unknown market or selection (e.g. NOPE/x)" in joined
    assert "1 odds rows ignored: the same price appears twice" in joined


def test_clean_odds_says_nothing_when_everything_is_fine() -> None:
    clean, notes = clean_odds(book(fixtures_frame()), ["M1", "M2", "M3"])
    assert notes == [] and len(clean) == len(book(fixtures_frame()))


def test_a_price_of_exactly_one_is_not_a_price() -> None:
    odds = pd.DataFrame(
        {
            "match_id": ["M1", "M1"],
            "bookmaker": ["betpawa", "betpawa"],
            "market_id": ["1X2", "1X2"],
            "selection": ["home", "draw"],
            "odds": [1.0, 1.01],
        }
    )
    clean, notes = clean_odds(odds, ["M1"])
    assert clean["selection"].tolist() == ["draw"]
    assert notes == ["1 odds rows ignored: price is not a number above 1"]


def test_clean_odds_requires_its_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        clean_odds(pd.DataFrame({"match_id": ["M1"], "odds": [2.0]}), ["M1"])


def test_offers_join_the_models_probabilities_to_the_prices() -> None:
    fixtures = fixtures_frame()
    odds = book(fixtures).query("market_id in ['1X2', 'OU:2.5']")
    offers = build_offers(fixtures, odds, RHO)
    assert len(offers) == len(odds) == 3 * (3 + 2)
    expected = fixture_markets(
        fixtures[["lam_home", "lam_away"]], RHO, match_ids=fixtures["match_id"]
    ).set_index(["match_id", "market_id", "selection"])["probability"]
    keyed = offers.set_index(["match_id", "market_id", "selection"])
    np.testing.assert_allclose(keyed["probability"], expected.loc[keyed.index])
    assert {"push_probability", "fair_odds", "bookmaker", "odds"} <= set(offers.columns)


def test_simulated_odds_are_reproducible_and_quotable() -> None:
    priced = price_fixtures(fixtures_frame(), RHO)
    first, again = simulated_odds(priced, seed=1), simulated_odds(priced, seed=1)
    pd.testing.assert_frame_equal(first, again)
    assert not first["odds"].equals(simulated_odds(priced, seed=2)["odds"])
    assert set(first["bookmaker"]) == set(DEMO_BOOKS)
    assert len(first) == len(DEMO_BOOKS) * len(priced)
    assert (first["odds"] >= MIN_QUOTED_ODDS).all() and np.isfinite(first["odds"]).all()
    clean, notes = clean_odds(first, ["M1", "M2", "M3"])
    assert notes == [] and len(clean) == len(first)  # every simulated price is usable


# --------------------------------------------------------------------------- #
# Making the coupon
# --------------------------------------------------------------------------- #
def test_a_fairly_priced_book_gives_an_empty_coupon() -> None:
    fixtures = fixtures_frame()
    coupon = make_coupon(
        fixtures, book(fixtures), rho=RHO, config=TRUST_MODEL, generated_at=STAMP
    )
    assert coupon.bets.empty and list(coupon.bets.columns) == list(BET_COLUMNS)
    assert len(coupon.offers) == len(book(fixtures)) and coupon.n_fixtures == 3
    assert coupon.notes == ()


def test_a_planted_value_bet_comes_out_with_names_sizes_and_words() -> None:
    fixtures = fixtures_frame()
    odds = generous(book(fixtures), "M1", "OU:2.5", "over", 1.5)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=TRUST_MODEL, generated_at=STAMP
    )
    assert len(coupon.bets) == 1
    bet = coupon.bets.iloc[0]
    assert (bet["match_id"], bet["market_id"], bet["selection"]) == (
        "M1",
        "OU:2.5",
        "over",
    )
    assert bet["description"] == "Over 2.5 goals" and bet["bookmaker"] == "betpawa"
    assert (bet["home"], bet["away"]) == ("Manchester City", "Fulham")
    assert (bet["league"], bet["date"]) == ("Premier League", "2026-11-07")
    assert bet["edge"] == pytest.approx(1.5 / 1.06 - 1.0)
    assert bet["stake"] == 20.0 and bet["stake_fraction"] == pytest.approx(
        0.02
    )  # the 2% cap
    assert bet["model_weight"] == 1.0
    assert bet["min_odds_to_bet"] <= bet["odds"]


def test_the_lowest_worthwhile_price_keeps_the_minimum_edge() -> None:
    fixtures = fixtures_frame()
    sharp, soft = book(fixtures, "sharp", 0.02), book(fixtures, "soft", 0.10)
    odds = pd.concat(
        [sharp, generous(soft, "M1", "OU:2.5", "over", 1.3)], ignore_index=True
    )
    config = ValueConfig(model_weight=0.0, min_edge=0.05, min_odds=1.05)
    coupon = make_coupon(
        fixtures,
        odds,
        rho=RHO,
        config=config,
        reference_bookmaker="Sharp",
        stake_step=0,
    )
    bet = coupon.bets.iloc[0]
    assert bet["bookmaker"] == "soft" and bet["reference_source"] == "reference book"
    assert (
        bet["p_final"] * bet["min_odds_to_bet"] - 1.0 >= 0.05 - 1e-9
    )  # still worth it
    assert (
        bet["p_final"] * (bet["min_odds_to_bet"] - 0.01) - 1.0 < 0.05
    )  # one tick lower is not


def test_the_lowest_worthwhile_price_is_never_below_the_engines_minimum_odds() -> None:
    fixtures = fixtures_frame()
    odds = generous(book(fixtures), "M1", "OU:0.5", "over", 1.5)  # a near-certain goal
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=TRUST_MODEL, generated_at=STAMP
    )
    bet = coupon.bets.iloc[0]
    assert (bet["market_id"], bet["selection"]) == ("OU:0.5", "over")
    assert bet["p_final"] > 0.9
    needed = (1.0 + TRUST_MODEL.min_edge) / bet["p_final"]
    assert (
        needed < TRUST_MODEL.min_odds
    )  # the edge alone would allow a price the engine refuses
    assert bet["min_odds_to_bet"] == TRUST_MODEL.min_odds


def test_the_lowest_worthwhile_price_never_exceeds_the_price_on_offer() -> None:
    fixtures = fixtures_frame()
    base = book(fixtures)
    probability = (
        price_fixtures(fixtures, RHO)
        .set_index(["match_id", "market_id", "selection"])
        .loc[("M1", "OU:2.5", "over"), "probability"]
    )
    # Just over the minimum edge, and not on a whole cent: rounding the break-even price up
    # to the next cent would land above the price actually offered.
    offered = (1.0 + TRUST_MODEL.min_edge) / probability + 0.0004
    coupon = make_coupon(
        fixtures,
        priced_at(base, "M1", "OU:2.5", "over", offered),
        rho=RHO,
        config=TRUST_MODEL,
        generated_at=STAMP,
    )
    bet = coupon.bets.iloc[0]
    assert bet["odds"] == pytest.approx(offered)
    assert bet["min_odds_to_bet"] == pytest.approx(offered)
    assert round(offered * 100) != offered * 100  # the price is not on a whole cent


def test_the_reference_bookmaker_is_used_or_its_absence_reported() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat(
        [book(fixtures, "sharp", 0.02), generous(book(fixtures, "soft", 0.10), "M2", "BTTS", "yes", 1.35)],
        ignore_index=True,
    )  # fmt: skip
    config = ValueConfig(model_weight=0.0)
    found = make_coupon(
        fixtures, odds, rho=RHO, config=config, reference_bookmaker="sharp"
    )
    assert found.bets["selection"].tolist() == ["yes"] and found.notes == ()
    own = make_coupon(
        fixtures, odds, rho=RHO, config=config, reference_bookmaker="nobody"
    )
    assert (
        own.bets.empty
    )  # judged by its own prices, a margin-laden book offers nothing
    assert any(
        "Reference bookmaker 'nobody' has no prices" in note for note in own.notes
    )


def three_books(fixtures: pd.DataFrame) -> pd.DataFrame:
    """A sharp book, a soft one you can use and a best-price line nobody can bet at."""
    return pd.concat(
        [
            book(fixtures, "sharp", 0.02),
            generous(book(fixtures, "soft", 0.10), "M2", "BTTS", "yes", 1.35),
            generous(book(fixtures, "best", 0.10), "M2", "BTTS", "yes", 1.6),
        ],
        ignore_index=True,
    )


def test_bet_at_recommends_only_the_books_you_use_but_judges_by_the_sharp_one() -> None:
    fixtures = fixtures_frame()
    odds = three_books(fixtures)
    config = ValueConfig(model_weight=0.0)
    anywhere = make_coupon(
        fixtures, odds, rho=RHO, config=config, reference_bookmaker="sharp"
    )
    assert anywhere.bets["bookmaker"].tolist() == ["best"]  # the best price wins
    mine = make_coupon(
        fixtures,
        odds,
        rho=RHO,
        config=config,
        reference_bookmaker="sharp",
        bet_at=[" Soft ", ""],  # names are tidied, blanks ignored
    )
    assert mine.bets["bookmaker"].tolist() == ["soft"]
    assert mine.bets["reference_source"].tolist() == ["reference book"]
    assert set(mine.offers["bookmaker"]) == {"soft"} and mine.notes == ()
    # The sharp book still sets the probability: the edge equals the one found
    # when "soft" is the only soft book around.
    alone = make_coupon(
        fixtures,
        odds[odds["bookmaker"] != "best"],
        rho=RHO,
        config=config,
        reference_bookmaker="sharp",
    )
    assert mine.bets.iloc[0]["edge"] == pytest.approx(alone.bets.iloc[0]["edge"])
    assert mine.bets.iloc[0]["p_final"] == pytest.approx(alone.bets.iloc[0]["p_final"])


def test_the_reference_book_is_not_for_sale_unless_named_in_bet_at() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat(
        [book(fixtures, "sharp", -0.08), book(fixtures, "soft", 0.10)],
        ignore_index=True,
    )  # a "sharp" book that pays more than fair: every one of its prices is value
    config = ValueConfig(model_weight=0.0)
    kwargs = {"rho": RHO, "config": config, "reference_bookmaker": "sharp"}
    open_ = make_coupon(fixtures, odds, **kwargs)
    assert len(open_.bets) == 3 and set(open_.bets["bookmaker"]) == {"sharp"}
    shut = make_coupon(fixtures, odds, bet_at=["soft"], **kwargs)
    assert shut.bets.empty and set(shut.offers["bookmaker"]) == {"soft"}
    named = make_coupon(fixtures, odds, bet_at=["soft", "SHARP"], **kwargs)
    assert set(named.bets["bookmaker"]) == {"sharp"}


def test_bet_at_without_a_reference_book_still_limits_the_offers() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat([book(fixtures, "a"), book(fixtures, "b")], ignore_index=True)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=TRUST_MODEL, bet_at=["b"], stake_step=0
    )
    assert set(coupon.offers["bookmaker"]) == {"b"} and coupon.notes == ()
    assert set(coupon.offers["reference_source"]) == {"own prices"}


def test_bet_at_with_nobody_in_the_odds_gives_an_empty_coupon_and_says_why() -> None:
    fixtures = fixtures_frame()
    coupon = make_coupon(
        fixtures,
        book(fixtures, "sharp", 0.02),
        rho=RHO,
        config=ValueConfig(model_weight=0.0),
        reference_bookmaker="sharp",
        bet_at=["nobody", "betpawa"],
    )
    assert coupon.bets.empty and coupon.offers.empty
    assert coupon.notes == ("No prices from betpawa, nobody",)


def test_bet_at_cannot_be_empty() -> None:
    fixtures = fixtures_frame()
    for names in ([], ["", "  "]):
        with pytest.raises(ValueError, match="bet_at names no bookmaker"):
            make_coupon(fixtures, book(fixtures), rho=RHO, bet_at=names)


def test_bets_come_in_match_date_order_then_best_edge_first() -> None:
    fixtures = fixtures_frame()
    odds = book(fixtures)
    for match, factor in (("M1", 1.4), ("M2", 1.6), ("M3", 1.8)):
        odds = generous(odds, match, "BTTS", "yes", factor)
    coupon = make_coupon(fixtures, odds, rho=RHO, config=TRUST_MODEL)
    assert coupon.bets["match_id"].tolist() == [
        "M3",
        "M1",
        "M2",
    ]  # 7 Nov (best edge first), then 8 Nov
    assert coupon.bets["date"].tolist() == ["2026-11-07", "2026-11-07", "2026-11-08"]


def test_stakes_are_rounded_down_to_the_step() -> None:
    fixtures = fixtures_frame()
    odds = generous(book(fixtures), "M1", "OU:2.5", "over", 1.5)
    config = ValueConfig(
        model_weight=1.0, max_stake_fraction=0.0183
    )  # 18.3 before rounding
    exact = make_coupon(fixtures, odds, rho=RHO, config=config, stake_step=0)
    stepped = make_coupon(fixtures, odds, rho=RHO, config=config, stake_step=5)
    assert exact.bets.iloc[0]["stake"] == pytest.approx(18.3)
    assert stepped.bets.iloc[0]["stake"] == 15.0
    assert stepped.bets.iloc[0]["stake_fraction"] == pytest.approx(0.015)
    too_big = make_coupon(fixtures, odds, rho=RHO, config=config, stake_step=50)
    assert too_big.bets.empty  # not worth a stake of zero
    assert "below_min_stake" in set(too_big.offers["status"])


def test_round_stakes_leaves_other_rows_alone() -> None:
    result = pd.DataFrame(
        {
            "status": ["bet", "bet", "bet", "below_min_edge"],
            "stake": [19.9, 0.4, 7.0, 0.0],
            "stake_fraction": [0.0199, 0.0004, 0.007, 0.0],
        }
    )
    rounded = round_stakes(result, bankroll=1000.0, step=5.0)
    assert rounded["stake"].tolist() == [15.0, 0.0, 5.0, 0.0]
    assert rounded["status"].tolist() == [
        "bet",
        "below_min_stake",
        "bet",
        "below_min_edge",
    ]
    assert rounded["stake_fraction"].tolist() == pytest.approx([0.015, 0.0, 0.005, 0.0])
    assert result["stake"].tolist() == [19.9, 0.4, 7.0, 0.0]  # the input is untouched
    pd.testing.assert_frame_equal(round_stakes(result, 1000.0, 0.0), result)


def test_a_week_with_nothing_to_price_gives_an_empty_coupon_not_an_error() -> None:
    fixtures = fixtures_frame()
    none_left = make_coupon(fixtures.iloc[:0], book(fixtures), rho=RHO)
    assert none_left.bets.empty and none_left.n_fixtures == 0
    assert "No fixtures to price" in none_left.notes
    no_odds = make_coupon(fixtures, book(fixtures).iloc[:0], rho=RHO)
    assert no_odds.bets.empty and no_odds.n_fixtures == 3
    assert "No usable odds for 3 of 3 fixtures" in no_odds.notes
    other_matches = book(fixtures).assign(match_id="Z9")
    unmatched = make_coupon(fixtures, other_matches, rho=RHO)
    assert unmatched.bets.empty
    assert any("match is not among the fixtures" in note for note in unmatched.notes)
    for coupon in (none_left, no_odds, unmatched):
        assert "No value bets" in format_coupon(coupon)


def test_fixtures_without_usable_rates_are_skipped_and_reported() -> None:
    fixtures = fixtures_frame()
    fixtures.loc[1, "lam_home"] = np.nan
    fixtures.loc[2, "lam_away"] = 0.0
    coupon = make_coupon(fixtures, book(fixtures_frame()), rho=RHO, config=TRUST_MODEL)
    assert coupon.n_fixtures == 1
    assert "2 fixtures skipped: no usable goal rates" in coupon.notes
    assert set(coupon.offers["match_id"]) == {"M1"}


def test_fixtures_with_missing_odds_are_counted() -> None:
    fixtures = fixtures_frame()
    odds = book(fixtures)
    coupon = make_coupon(fixtures, odds[odds["match_id"] != "M2"], rho=RHO)
    assert "No usable odds for 1 of 3 fixtures" in coupon.notes


def test_invalid_inputs_are_rejected() -> None:
    fixtures = fixtures_frame()
    with pytest.raises(ValueError, match="fixtures is missing columns"):
        make_coupon(fixtures.drop(columns="lam_away"), book(fixtures), rho=RHO)
    with pytest.raises(ValueError, match="repeated match_id"):
        make_coupon(pd.concat([fixtures, fixtures]), book(fixtures), rho=RHO)
    with pytest.raises(ValueError, match="stake_step"):
        make_coupon(fixtures, book(fixtures), rho=RHO, stake_step=-1.0)
    with pytest.raises(ValueError, match="odds is missing columns"):
        make_coupon(fixtures, book(fixtures).drop(columns="bookmaker"), rho=RHO)


def test_display_names_fall_back_gracefully() -> None:
    bare = pd.DataFrame({"match_id": ["a", "b"]})
    shown = _display(bare)
    assert shown["home"].tolist() == ["Home", "Home"] and shown["away"].tolist() == [
        "Away",
        "Away",
    ]
    assert shown["league"].tolist() == ["", ""] and shown["date"].tolist() == ["", ""]
    named = pd.DataFrame(
        {"match_id": ["a"], "home_name": ["Real Madrid"], "away_team_id": ["atletico-madrid"],
         "league": ["XX"], "date": [pd.Timestamp("2026-11-07")]}
    )  # fmt: skip
    shown = _display(named)
    assert (shown.loc[0, "home"], shown.loc[0, "away"]) == (
        "Real Madrid",
        "Atletico Madrid",
    )
    assert (shown.loc[0, "league"], shown.loc[0, "date"]) == ("XX", "2026-11-07")
    assert (
        pretty_team("manchester-city") == "Manchester City"
        and pretty_team("a_b") == "A B"
    )


def test_the_team_registry_supplies_display_names(tmp_path: Path) -> None:
    registry = tmp_path / "teams.yaml"
    registry.write_text(
        "teams:\n"
        '  - {id: manchester-city, country: England, name: "Manchester City", aliases: ["Man City"]}\n'
        '  - {id: brighton, country: England, name: "Brighton & Hove Albion", aliases: []}\n',
        encoding="utf-8",
    )
    fixtures = pd.DataFrame(
        {"match_id": ["a"], "home_team_id": ["brighton"], "away_team_id": ["new-club"]}
    )
    named = _add_names(fixtures, registry)
    assert named.loc[0, "home_name"] == "Brighton & Hove Albion"
    assert named.loc[0, "away_name"] == "New Club"  # unknown ids are prettified
    without_file = _add_names(fixtures, tmp_path / "missing.yaml")
    assert without_file.loc[0, "home_name"] == "Brighton"  # no registry: prettified ids
    assert "home_name" not in _add_names(pd.DataFrame({"match_id": ["a"]}), registry)


TWO_CLUBS_ONE_SPELLING = """\
teams:
  - {id: a, name: A, country: England, aliases: ["Foo"]}
  - {id: b, name: B, country: England, aliases: ["Foo"]}
"""


@pytest.mark.parametrize(
    "contents",
    [
        "teams: [unclosed\n  - {id: x",  # not even YAML
        "teams: 5\n",  # wrong shape
        "teams:\n  - {id: x}\n",  # an entry without its name
        "",
        TWO_CLUBS_ONE_SPELLING,
        None,  # the path is a folder, not a file
    ],
)
def test_a_broken_registry_never_costs_the_coupon(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, contents: str | None
) -> None:
    path = tmp_path / "teams.yaml"
    if contents is None:
        path.mkdir()
    else:
        path.write_text(contents, encoding="utf-8")
    fixtures = pd.DataFrame(
        {"match_id": ["a"], "home_team_id": ["brighton"], "away_team_id": ["new-club"]}
    )
    with caplog.at_level(logging.WARNING, logger="src.coupon"):
        named = _add_names(fixtures, path)
    assert (named.loc[0, "home_name"], named.loc[0, "away_name"]) == (
        "Brighton",
        "New Club",
    )
    assert "Team registry unusable" in caplog.text


# --------------------------------------------------------------------------- #
# Text and files
# --------------------------------------------------------------------------- #
def planted_coupon(weight_source: str = "default") -> Coupon:
    """A coupon with exactly one bet: Over 2.5 goals in match M1, priced 50% too high."""
    fixtures = fixtures_frame()
    odds = generous(book(fixtures), "M1", "OU:2.5", "over", 1.5)
    return make_coupon(
        fixtures,
        odds,
        rho=RHO,
        config=TRUST_MODEL,
        weight_source=weight_source,
        generated_at=STAMP,
    )


def test_the_text_tells_a_person_what_to_bet() -> None:
    text = format_coupon(planted_coupon(weight_source="fitted, blend.json"))
    lines = text.split("\n")
    assert lines[0] == "⚽ VALUE COUPON · Fri 06 Nov 2026"
    assert "1 bet · total stake 20 units (2.0% of a 1,000 bankroll)" in lines
    assert "Model weight 100% (fitted, blend.json) · 0.25× Kelly · min edge 4%" in lines
    assert "1) Manchester City vs Fulham" in lines
    assert "   Premier League · 2026-11-07" in lines
    assert any(
        line.startswith("   ➜ Over 2.5 goals @ ") and line.endswith("(betpawa)")
        for line in lines
    )
    assert any(
        "edge +41.5%" in line and "Stake 20 units (2.0%)" in line for line in lines
    )
    assert any(line.startswith("   Worth taking down to odds ") for line in lines)
    assert "DEMO" not in text and "Data notes" not in text


def test_the_text_marks_demos_and_lists_data_notes() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat(
        [
            generous(book(fixtures), "M1", "OU:2.5", "over", 1.5),
            book(fixtures).iloc[:1].assign(odds=0.5),
        ]
    )
    coupon = make_coupon(
        fixtures,
        odds,
        rho=RHO,
        config=TRUST_MODEL,
        generated_at=STAMP,
        demo=True,
        currency="XAF",
    )
    text = format_coupon(coupon)
    assert "🧪 DEMO: simulated fixtures and odds, not real bets" in text
    assert "total stake 20 XAF" in text and "Stake 20 XAF" in text
    assert "Data notes:\n• 1 odds rows ignored: price is not a number above 1" in text


def test_stakes_show_decimals_when_the_step_is_fractional() -> None:
    fixtures = fixtures_frame()
    odds = generous(book(fixtures), "M1", "OU:2.5", "over", 1.5)
    config = ValueConfig(model_weight=1.0, max_stake_fraction=0.0183)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=config, stake_step=0.5, generated_at=STAMP
    )
    assert "Stake 18.00 units" in format_coupon(coupon)


def test_several_bets_are_numbered_and_pluralised() -> None:
    fixtures = fixtures_frame()
    odds = generous(
        generous(book(fixtures), "M1", "BTTS", "yes", 1.4), "M2", "BTTS", "yes", 1.4
    )
    text = format_coupon(
        make_coupon(fixtures, odds, rho=RHO, config=TRUST_MODEL, generated_at=STAMP)
    )
    assert "2 bets · total stake 40 units" in text
    assert "1) Manchester City vs Fulham" in text and "2) Arsenal vs Everton" in text


def test_a_message_that_fits_is_not_split() -> None:
    assert split_message("a short message") == ["a short message"]
    assert split_message("") == []


def test_a_message_exactly_at_the_limit_still_fits() -> None:
    assert split_message("a" * 10, limit=10) == ["a" * 10]
    assert split_message("aaaa\n\nbbbb", limit=10) == [
        "aaaa\n\nbbbb"
    ]  # both blocks, 10 characters
    assert split_message("aaaa\n\nbbbbb", limit=10) == [
        "aaaa",
        "bbbbb",
    ]  # one over: cut between blocks


def test_messages_are_cut_between_bets() -> None:
    blocks = [f"{i}) bet\n   line one\n   line two" for i in range(1, 11)]
    text = "\n\n".join(blocks)
    parts = split_message(text, limit=100)
    assert len(parts) > 1 and all(len(part) <= 100 for part in parts)
    assert "\n\n".join(parts) == text  # nothing lost, and cuts fell on block boundaries
    assert all(
        part.split("\n")[0].endswith("bet") for part in parts
    )  # no bet torn in half


def test_an_oversized_block_is_cut_at_line_breaks_then_by_characters() -> None:
    lines = [f"line {i:02d} " + "x" * 20 for i in range(12)]
    parts = split_message("\n".join(lines), limit=70)
    assert all(len(part) <= 70 for part in parts)
    assert "\n".join(parts).split("\n") == lines
    long_line = "y" * 250
    cut = split_message(long_line, limit=100)
    assert [len(part) for part in cut] == [100, 100, 50] and "".join(cut) == long_line


def test_a_full_coupon_survives_the_telegram_limit() -> None:
    fixtures = fixtures_frame()
    odds = book(fixtures)
    for match in ("M1", "M2", "M3"):
        odds = generous(odds, match, "BTTS", "yes", 1.4)
    text = format_coupon(
        make_coupon(fixtures, odds, rho=RHO, config=TRUST_MODEL, generated_at=STAMP)
    )
    parts = split_message(text, limit=300)
    assert len(parts) > 1 and all(len(part) <= 300 for part in parts)
    assert "\n\n".join(parts) == text


def test_split_message_rejects_a_silly_limit() -> None:
    with pytest.raises(ValueError, match="limit"):
        split_message("text", limit=0)


def test_saving_writes_the_text_and_a_csv_record(tmp_path: Path) -> None:
    coupon = planted_coupon()
    text_path, csv_path = save_coupon(coupon, tmp_path)
    assert text_path == tmp_path / "coupon_2026-11-06_0900.txt"
    assert csv_path == tmp_path / "bets_2026-11-06_0900.csv"
    assert text_path.read_text(encoding="utf-8").rstrip("\n") == format_coupon(coupon)
    record = pd.read_csv(csv_path)
    assert list(record.columns) == ["generated_at", "demo", *BET_COLUMNS]
    assert (
        len(record) == 1
        and record.loc[0, "generated_at"] == "2026-11-06T09:00:00+00:00"
    )
    assert not record.loc[0, "demo"] and record.loc[0, "market_id"] == "OU:2.5"


def test_demo_coupons_are_kept_apart_and_empty_ones_still_leave_a_record(
    tmp_path: Path,
) -> None:
    fixtures = fixtures_frame()
    empty = make_coupon(
        fixtures,
        book(fixtures),
        rho=RHO,
        config=TRUST_MODEL,
        generated_at=STAMP,
        demo=True,
    )
    text_path, csv_path = save_coupon(empty, tmp_path)
    assert text_path.parent == tmp_path / "demo" == csv_path.parent
    record = pd.read_csv(csv_path)
    assert record.empty and list(record.columns) == [
        "generated_at",
        "demo",
        *BET_COLUMNS,
    ]


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #
def common(tmp_path: Path, art: dict[str, Path]) -> list[str]:
    return [
        "--model", str(art["model"]),
        "--blend", str(tmp_path / "blend.json"),
        "--registry", str(tmp_path / "no_registry.yaml"),
        "--output-dir", str(tmp_path / "out"),
    ]  # fmt: skip


def real_inputs(tmp_path: Path, art: dict[str, Path]) -> list[str]:
    """Upcoming fixtures and a CSV of bookmaker odds for them."""
    upcoming = pd.read_parquet(art["features"]).tail(6).reset_index(drop=True)
    bundle = load_bundle(art["model"])
    rates = predict_rates(bundle, upcoming)
    fixtures = upcoming.assign(lam_home=rates["lam_home"], lam_away=rates["lam_away"])
    odds = simulated_odds(price_fixtures(fixtures, bundle.calibration.rho), seed=3)
    upcoming.to_parquet(tmp_path / "upcoming.parquet", index=False)
    odds.to_csv(tmp_path / "odds.csv", index=False)
    return [
        "--fixtures",
        str(tmp_path / "upcoming.parquet"),
        "--odds",
        str(tmp_path / "odds.csv"),
    ]


@pytest.mark.usefixtures("isolated_logging")
def test_the_demo_runs_end_to_end(
    tmp_path: Path,
    artifacts: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    args = [
        "--demo",
        "--features",
        str(artifacts["features"]),
        "--demo-matches",
        "6",
        *common(tmp_path, artifacts),
    ]
    with caplog.at_level(logging.WARNING):
        assert main(args) == 0
    printed = capsys.readouterr().out
    assert "VALUE COUPON" in printed and "DEMO" in printed
    assert "Model weight 25% (default, not fitted)" in printed
    assert "No fitted model weight" in caplog.text  # the missing blend file is flagged
    folder = tmp_path / "out" / "demo"
    assert len(list(folder.glob("coupon_*.txt"))) == 1
    record = pd.read_csv(next(folder.glob("bets_*.csv")))
    assert (
        len(record) >= 1
    )  # 6 matches against a noisy soft book always leave something
    assert record["demo"].all() and record["bookmaker"].isin(list(DEMO_BOOKS)).all()
    assert (record["stake"] % 1 == 0).all()  # whole-unit stakes by default
    assert record["stake_fraction"].sum() <= 0.10 + 1e-9  # the exposure cap holds
    assert record["match_id"].is_unique  # one bet per match


@pytest.mark.usefixtures("isolated_logging")
def test_a_real_run_uses_the_fitted_weight_and_the_chosen_currency(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "blend.json").write_text(
        json.dumps({"schema_version": 1, "model_weight": 0.3}), encoding="utf-8"
    )
    args = [
        *real_inputs(tmp_path, artifacts), *common(tmp_path, artifacts),
        "--reference-bookmaker", "sim_sharp", "--currency", "XAF", "--bankroll", "100000", "--stake-step", "100",
    ]  # fmt: skip
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "Model weight 30% (fitted, blend.json)" in printed and "DEMO" not in printed
    folder = tmp_path / "out"
    assert (
        len(list(folder.glob("coupon_*.txt"))) == 1 and not (folder / "demo").exists()
    )
    record = pd.read_csv(next(folder.glob("bets_*.csv")))
    assert len(record) >= 1
    assert not record["demo"].any() and (record["model_weight"] == 0.3).all()
    assert (record["stake"] % 100 == 0).all() and (record["stake"] >= 100).all()
    assert (record["stake"] <= 0.02 * 100_000 + 1e-6).all()
    assert "Stake" in printed and " XAF " in printed


@pytest.mark.usefixtures("isolated_logging")
def test_bet_at_on_the_command_line_limits_the_coupon_to_those_books(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        *real_inputs(tmp_path, artifacts), *common(tmp_path, artifacts),
        "--reference-bookmaker", "sim_sharp", "--weight", "0", "--bet-at", "SIM_SOFT",
    ]  # fmt: skip
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "(sim_sharp)" not in printed  # the reference book is never recommended
    record = pd.read_csv(next((tmp_path / "out").glob("bets_*.csv")))
    assert record["bookmaker"].isin(["sim_soft"]).all()
    if len(record):
        assert (record["reference_source"] == "reference book").all()
    again = [*args[:-1], "betpawa"]  # a book that is not in the odds file
    assert main(again) == 0
    assert "No prices from betpawa" in capsys.readouterr().out


@pytest.mark.usefixtures("isolated_logging")
def test_an_unusable_blend_file_falls_back_to_the_default_with_a_warning(
    tmp_path: Path,
    artifacts: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    (tmp_path / "blend.json").write_text("not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert (
            main([*real_inputs(tmp_path, artifacts), *common(tmp_path, artifacts)]) == 0
        )
    assert "Unusable model weight file" in caplog.text
    assert "default, not fitted" in capsys.readouterr().out


@pytest.mark.usefixtures("isolated_logging")
def test_the_weight_flag_overrides_the_file(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "blend.json").write_text(
        json.dumps({"schema_version": 1, "model_weight": 0.3}), encoding="utf-8"
    )
    assert (
        main(
            [
                *real_inputs(tmp_path, artifacts),
                *common(tmp_path, artifacts),
                "--weight",
                "0.6",
            ]
        )
        == 0
    )
    assert "Model weight 60% (set on the command line)" in capsys.readouterr().out


@pytest.mark.usefixtures("isolated_logging")
def test_problems_with_inputs_give_exit_code_one_and_a_clear_message(
    tmp_path: Path, artifacts: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    inputs = real_inputs(tmp_path, artifacts)
    base = common(tmp_path, artifacts)
    missing_model = [*inputs, *base, "--model", str(tmp_path / "nope.pkl")]
    (tmp_path / "broken.pkl").write_bytes(b"not a pickle")
    broken_model = [*inputs, *base, "--model", str(tmp_path / "broken.pkl")]
    no_odds = [inputs[0], inputs[1], "--odds", str(tmp_path / "gone.csv"), *base]
    wrong_type = [inputs[0], inputs[1], "--odds", str(tmp_path / "odds.txt"), *base]
    (tmp_path / "odds.txt").write_text("x", encoding="utf-8")
    bad_rule = [*inputs, *base, "--kelly-fraction", "2"]
    missing_columns = [
        inputs[0],
        inputs[1],
        "--odds",
        str(tmp_path / "thin.csv"),
        *base,
    ]
    pd.DataFrame({"match_id": ["a"]}).to_csv(tmp_path / "thin.csv", index=False)
    with caplog.at_level(logging.ERROR):
        for args, message in (
            (missing_model, "python -m src.build_model"),
            (broken_model, "Cannot load the model"),
            (no_odds, "Cannot build the coupon"),
            (wrong_type, "expected a .parquet or .csv file"),
            (bad_rule, "kelly_fraction"),
            (missing_columns, "odds is missing columns"),
        ):
            caplog.clear()
            assert main(args) == 1, message
            assert message in caplog.text
    assert not (tmp_path / "out").exists()  # nothing half-written


def test_the_command_line_refuses_confusing_combinations(
    tmp_path: Path, artifacts: dict[str, Path]
) -> None:
    base = common(tmp_path, artifacts)
    for args in (
        ["--demo", "--odds", "x.csv", *base],  # never mix simulated and real inputs
        ["--fixtures", "f.parquet", *base],  # odds are needed too
        base,  # nothing to work on
        ["--demo", "--demo-matches", "0", *base],
    ):
        with pytest.raises(SystemExit) as stopped:
            main(args)
        assert stopped.value.code == 2


# --------------------------------------------------------------------------- #
# Blank prices, and several files of them
# --------------------------------------------------------------------------- #
def test_blank_prices_are_reported_apart_from_prices_that_are_wrong() -> None:
    odds = pd.DataFrame(
        {
            "match_id": ["M1"] * 6,
            "bookmaker": ["betpawa"] * 6,
            "market_id": ["1X2", "1X2", "1X2", "OU:2.5", "OU:2.5", "BTTS"],
            "selection": ["home", "draw", "away", "over", "under", "yes"],
            "odds": [None, "", "  ", "abc", 0.9, 2.0],
        }
    )
    clean, notes = clean_odds(odds, ["M1"])
    assert clean["selection"].tolist() == ["yes"]
    assert notes == [
        "3 odds rows ignored: price left blank",
        "2 odds rows ignored: price is not a number above 1",
    ]


def test_a_template_nobody_filled_in_is_all_blank_prices(tmp_path: Path) -> None:
    template = tmp_path / "picks.csv"
    template.write_text(
        "match_id,bookmaker,market_id,selection,odds\n"
        "M1,betpawa,BTTS,yes,\nM1,betpawa,OU:1.5,over,\n",
        encoding="utf-8",
    )
    clean, notes = clean_odds(pd.read_csv(template), ["M1"])
    assert clean.empty and notes == ["2 odds rows ignored: price left blank"]


def test_odds_files_are_stacked_keeping_only_the_odds_columns(tmp_path: Path) -> None:
    row = {
        "match_id": ["M1"],
        "bookmaker": ["x"],
        "market_id": ["1X2"],
        "selection": ["home"],
    }
    pd.DataFrame({**row, "odds": [2.0], "extra": [1]}).to_csv(
        tmp_path / "a.csv", index=False
    )
    pd.DataFrame({**row, "odds": [np.nan]}).to_csv(tmp_path / "b.csv", index=False)
    joined = _read_odds([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert list(joined.columns) == list(ODDS_COLUMNS) and len(joined) == 2
    assert joined["odds"].isna().tolist() == [False, True]
    pd.DataFrame(columns=list(ODDS_COLUMNS)).to_csv(tmp_path / "empty.csv", index=False)
    both = _read_odds([tmp_path / "empty.csv", tmp_path / "a.csv"])
    assert len(both) == 1 and both["odds"].tolist() == [2.0]
    assert (
        len(_read_odds([tmp_path / "empty.csv"])) == 0
    )  # nothing at all is still a table
    pd.DataFrame({"match_id": ["M1"]}).to_csv(tmp_path / "thin.csv", index=False)
    with pytest.raises(ValueError, match=r"odds is missing columns.*\(in thin.csv\)"):
        _read_odds([tmp_path / "a.csv", tmp_path / "thin.csv"])
    with pytest.raises(ValueError, match="no odds file given"):
        _read_odds([])


# --------------------------------------------------------------------------- #
# Every market judged against an anchored view of the market
# --------------------------------------------------------------------------- #
KEY = ["match_id", "market_id", "selection"]


def consensus_board(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Every selection priced from goal rates that differ from the model's."""
    scaled = fixtures.assign(
        lam_home=fixtures["lam_home"] * 1.15, lam_away=fixtures["lam_away"] * 0.9
    )
    return price_fixtures(scaled, RHO)


def priced_from(board: pd.DataFrame, name: str, margin: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": board["match_id"].to_numpy(),
            "bookmaker": name,
            "market_id": board["market_id"].to_numpy(),
            "selection": board["selection"].to_numpy(),
            "odds": np.maximum(
                board["fair_odds"].to_numpy() / (1.0 + margin), MIN_QUOTED_ODDS
            ),
        }
    )


def consensus(fixtures: pd.DataFrame, name: str = "market_avg") -> pd.DataFrame:
    """What a feed quotes: 1X2 and over/under 2.5 only."""
    board = consensus_board(fixtures)
    return priced_from(board[board["market_id"].isin(["1X2", "OU:2.5"])], name, 0.04)


def soft(fixtures: pd.DataFrame, name: str = "betpawa") -> pd.DataFrame:
    """A bookmaker that prices all 55 markets, 5% under the consensus."""
    return priced_from(consensus_board(fixtures), name, 0.05)


def both_books(fixtures: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([consensus(fixtures), soft(fixtures)], ignore_index=True)


def test_a_price_in_a_market_nobody_quotes_in_bulk_is_judged_against_the_anchored_market() -> (
    None
):
    fixtures = fixtures_frame()
    odds = pd.concat(
        [consensus(fixtures), generous(soft(fixtures), "M2", "DC", "home_draw", 1.5)],
        ignore_index=True,
    )
    config = ValueConfig(model_weight=0.0, min_probability=0.05)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=config, anchor="market_avg",
        bet_at=["betpawa"], generated_at=STAMP,
    )  # fmt: skip
    assert coupon.anchor_book == "market_avg" and coupon.n_anchored == 3
    assert coupon.bets[KEY].values.tolist() == [["M2", "DC", "home_draw"]]
    bet = coupon.bets.iloc[0]
    assert bet["reference_source"] == "market-implied"
    truth = consensus_board(fixtures).set_index(KEY)["probability"]
    assert bet["p_final"] == pytest.approx(truth[("M2", "DC", "home_draw")], abs=1e-6)
    assert (
        abs(bet["probability"] - bet["p_final"]) > 0.01
    )  # the model saw it differently
    assert "market_avg" not in set(
        coupon.offers["bookmaker"]
    )  # the anchor is not for sale
    assert len(coupon.offers) == len(
        consensus_board(fixtures)
    )  # every selection priced


def test_the_reference_book_keeps_its_own_view_where_it_quotes_and_the_board_fills_the_rest() -> (
    None
):
    fixtures = fixtures_frame()
    coupon = make_coupon(
        fixtures, both_books(fixtures), rho=RHO, config=ValueConfig(model_weight=0.0),
        reference_bookmaker="market_avg", anchor="market_avg", bet_at=["betpawa"],
        generated_at=STAMP,
    )  # fmt: skip
    sources = coupon.offers.groupby("market_id")["reference_source"].agg(set)
    assert sources["1X2"] == {"reference book"} and sources["OU:2.5"] == {
        "reference book"
    }
    assert sources["BTTS"] == {"market-implied"} and sources["DC"] == {"market-implied"}
    assert sources["CS"] == {"market-implied"}  # even an exact score has a market view


def test_the_reference_books_own_probability_wins_over_the_anchored_boards() -> None:
    fixtures = fixtures_frame()
    own = price_fixtures(
        fixtures, RHO
    )  # the reference book quotes the model's own view
    quoted_by_sharp = own[own["market_id"].isin(["1X2", "OU:2.5"])]
    odds = pd.concat(
        [
            consensus(fixtures),
            priced_from(quoted_by_sharp, "sharp", 0.02),
            soft(fixtures),
        ],
        ignore_index=True,
    )
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=ValueConfig(model_weight=0.0),
        reference_bookmaker="sharp", anchor="market_avg", bet_at=["betpawa"],
        generated_at=STAMP,
    )  # fmt: skip
    offers = coupon.offers.set_index(KEY)
    assert offers.index.is_unique
    board = consensus_board(fixtures).set_index(KEY)["probability"]
    reference = own.set_index(KEY)["probability"]
    quoted = offers[offers["reference_source"] == "reference book"]
    assert set(quoted.index.get_level_values("market_id")) == {"1X2", "OU:2.5"}
    np.testing.assert_allclose(
        quoted["p_reference"], reference.loc[quoted.index], atol=1e-9
    )
    assert (quoted["p_reference"] - board.loc[quoted.index]).abs().max() > 0.01
    rest = offers[offers["reference_source"] == "market-implied"]
    assert len(rest) + len(quoted) == len(offers)
    np.testing.assert_allclose(rest["p_reference"], board.loc[rest.index], atol=1e-5)


def test_a_fixture_the_anchor_cannot_fit_is_judged_by_the_bookmakers_own_prices() -> (
    None
):
    fixtures = fixtures_frame()
    avg = consensus(fixtures)
    odds = pd.concat([avg[avg["match_id"] != "M3"], soft(fixtures)], ignore_index=True)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=ValueConfig(model_weight=0.0),
        anchor="market_avg", bet_at=["betpawa"], generated_at=STAMP,
    )  # fmt: skip
    assert coupon.n_anchored == 2
    assert (
        "1 of 3 fixtures have no complete 1X2 and over/under 2.5 prices from market_avg: "
        "judged by the bookmakers' own prices instead"
    ) in coupon.notes
    sources = coupon.offers.groupby("match_id")["reference_source"].agg(set)
    assert sources["M1"] == sources["M2"] == {"market-implied"}
    assert sources["M3"] <= {"own prices", "assumed margin"}


def test_an_anchor_with_no_prices_is_reported_and_the_coupon_still_builds() -> None:
    fixtures = fixtures_frame()
    coupon = make_coupon(
        fixtures, soft(fixtures), rho=RHO, config=ValueConfig(model_weight=0.0),
        anchor="market_avg", generated_at=STAMP,
    )  # fmt: skip
    assert "Anchor bookmaker 'market_avg' has no prices" in coupon.notes
    assert coupon.anchor_book == "market_avg" and coupon.n_anchored == 0
    assert len(coupon.offers) > 0 and "market-implied" not in set(
        coupon.offers["reference_source"]
    )


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_a_refunded_stake_is_priced_on_the_same_blend_as_the_win(weight: float) -> None:
    fixtures = fixtures_frame()
    coupon = make_coupon(
        fixtures, both_books(fixtures), rho=RHO, config=ValueConfig(model_weight=weight),
        anchor="market_avg", bet_at=["betpawa"], generated_at=STAMP,
    )  # fmt: skip
    offers = coupon.offers.set_index(KEY)
    board = consensus_board(fixtures).set_index(KEY)["push_probability"]
    model = price_fixtures(fixtures, RHO).set_index(KEY)["push_probability"]
    key = ("M1", "DNB", "home")
    assert board[key] > 0.05  # a draw refunds draw-no-bet
    expected = (1.0 - weight) * board[key] + weight * model[key]
    assert offers.loc[key, "push_probability"] == pytest.approx(expected, abs=1e-6)
    other = ("M1", "1X2", "home")  # quoted directly or not, it has no refund
    assert offers.loc[other, "push_probability"] == pytest.approx(0.0)


def test_without_an_anchor_the_offers_carry_nothing_extra() -> None:
    fixtures = fixtures_frame()
    coupon = make_coupon(fixtures, book(fixtures), rho=RHO, config=TRUST_MODEL)
    assert coupon.anchor_book is None and coupon.n_anchored == 0
    assert not {"p_anchor", "push_anchor", "reference_kind"} & set(
        coupon.offers.columns
    )


def test_an_anchor_needs_a_name_and_a_known_way_of_removing_the_margin() -> None:
    fixtures = fixtures_frame()
    with pytest.raises(ValueError, match="anchor names no bookmaker"):
        make_coupon(fixtures, book(fixtures), rho=RHO, anchor="  ")
    with pytest.raises(ValueError, match="unknown margin-removal method"):
        make_coupon(fixtures, book(fixtures), rho=RHO, demargin="nope")


def test_the_method_that_removes_the_margin_reaches_the_anchor() -> None:
    fixtures = fixtures_frame()
    odds = both_books(fixtures)
    config = ValueConfig(model_weight=0.0)
    kwargs = {
        "rho": RHO,
        "config": config,
        "anchor": "market_avg",
        "bet_at": ["betpawa"],
    }
    proportional = make_coupon(fixtures, odds, **kwargs, demargin="proportional").offers
    power = make_coupon(fixtures, odds, **kwargs, demargin="power").offers
    assert not np.allclose(proportional["p_reference"], power["p_reference"], atol=1e-6)


def test_summaries_of_several_bookmakers_are_not_offered_as_places_to_bet() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat(
        [consensus(fixtures), consensus(fixtures, "market_best")], ignore_index=True
    )
    free = make_coupon(fixtures, odds, rho=RHO, config=TRUST_MODEL)
    assert (
        "market_avg, market_best summarise several bookmakers, so nobody offers "
        "those prices: use --bet-at to choose where you bet"
    ) in free.notes
    named = make_coupon(
        fixtures, odds, rho=RHO, config=TRUST_MODEL, bet_at=["market_best"]
    )
    assert not any("summarise" in note for note in named.notes)
    plain = make_coupon(fixtures, book(fixtures), rho=RHO, config=TRUST_MODEL)
    assert not any("summarise" in note for note in plain.notes)
    assert set(SUMMARY_BOOKS) <= set(
        BOOK_LABELS.values()
    )  # the names the feed really uses


def test_a_missing_reference_book_lists_the_books_there_are() -> None:
    fixtures = fixtures_frame()
    odds = pd.concat(
        [book(fixtures, "sharp"), book(fixtures, "soft")], ignore_index=True
    )
    coupon = make_coupon(fixtures, odds, rho=RHO, reference_bookmaker="Pinnacle")
    assert (
        "Reference bookmaker 'pinnacle' has no prices (the odds have: sharp, soft): "
        "each bookmaker is judged by its own prices"
    ) in coupon.notes


# --------------------------------------------------------------------------- #
# Limits on chance and odds, and what they hold back
# --------------------------------------------------------------------------- #
def chance(fixtures: pd.DataFrame, match: str, market: str, selection: str) -> float:
    table = price_fixtures(fixtures, RHO).set_index(KEY)["probability"]
    return float(table[(match, market, selection)])


def with_edge(
    fixtures: pd.DataFrame,
    odds: pd.DataFrame,
    match: str,
    market: str,
    selection: str,
    edge: float,
) -> pd.DataFrame:
    """Prices the selection so that a model that is right earns ``edge`` per unit."""
    price = round((1.0 + edge) / chance(fixtures, match, market, selection), 2)
    return priced_at(odds, match, market, selection, price)


def test_prices_held_back_by_the_limits_are_counted_and_named() -> None:
    fixtures = fixtures_frame()
    odds = with_edge(fixtures, book(fixtures), "M1", "OU:3.5", "over", 0.30)
    odds = with_edge(fixtures, odds, "M1", "OU:4.5", "under", 0.30)
    config = ValueConfig(model_weight=1.0, min_probability=0.35, min_odds=1.60)
    assert chance(fixtures, "M1", "OU:3.5", "over") < 0.35  # too unlikely
    assert 1.0 / chance(fixtures, "M1", "OU:4.5", "under") < 1.60  # too short a price
    coupon = make_coupon(fixtures, odds, rho=RHO, config=config, generated_at=STAMP)
    assert coupon.bets.empty
    assert held_back(coupon.offers, config) == (1, 1)
    text = format_coupon(coupon)
    assert "No value bets" in text
    assert (
        "Held back by your limits (edge of at least 4%): 1 with a win chance below 35%, "
        "1 priced outside 1.60 to 8.00."
    ) in text.split("\n")
    assert "Win chance at least 35% · odds 1.60 to 8.00" in text


def test_the_held_back_line_follows_the_bets() -> None:
    fixtures = fixtures_frame()
    odds = with_edge(fixtures, book(fixtures), "M1", "OU:3.5", "over", 0.30)
    odds = with_edge(fixtures, odds, "M2", "BTTS", "yes", 0.30)
    config = ValueConfig(model_weight=1.0, min_probability=0.35)
    lines = format_coupon(
        make_coupon(fixtures, odds, rho=RHO, config=config, generated_at=STAMP)
    ).split("\n")
    held = (
        "Held back by your limits (edge of at least 4%): 1 with a win chance below 35%."
    )
    assert held in lines
    first_bet = next(i for i, line in enumerate(lines) if line.startswith("1) "))
    footer = next(
        i for i, line in enumerate(lines) if line.startswith("Edge is the expected")
    )
    assert first_bet < lines.index(held) < footer


def test_nothing_is_said_about_limits_that_held_nothing_back() -> None:
    assert "Held back" not in format_coupon(planted_coupon())


def test_held_back_counts_only_what_clears_the_minimum_edge() -> None:
    config = ValueConfig(min_edge=0.04)
    offers = pd.DataFrame(
        {
            "status": ["low_probability", "odds_out_of_range", "below_min_edge", "bet",
                       "low_probability", "odds_out_of_range", "invalid_odds"],
            "edge": [0.10, 0.10, 0.01, 0.20, 0.03, 0.04, float("nan")],
        }
    )  # fmt: skip
    assert held_back(offers, config) == (1, 2)  # an edge of exactly 4% counts
    assert held_back(offers, ValueConfig(min_edge=0.0)) == (2, 2)
    assert held_back(pd.DataFrame(), config) == (0, 0)
    assert held_back(offers.drop(columns="status"), config) == (0, 0)
    assert held_back(offers.assign(edge=[-0.1] * 7), ValueConfig(min_edge=0.0)) == (
        0,
        0,
    )


def test_the_text_states_the_limits_and_the_market_view() -> None:
    fixtures = fixtures_frame()
    config = ValueConfig(
        model_weight=0.0, min_probability=0.55, max_odds=3.0, min_edge=0.025
    )
    text = format_coupon(
        make_coupon(
            fixtures,
            both_books(fixtures),
            rho=RHO,
            config=config,
            anchor="market_avg",
            bet_at=["betpawa"],
            generated_at=STAMP,
        )
    )
    assert "No value bets" in text  # the book is fairly priced against the market
    assert "Model weight 0% (default) · 0.25× Kelly · min edge 2.5%" in text
    assert "Win chance at least 55% · odds 1.30 to 3.00" in text
    assert (
        "Market view: market_avg prices of 1X2 and over/under 2.5, fitted for 3 of 3 fixtures"
    ) in text
    plain = format_coupon(planted_coupon())
    assert "Market view" not in plain
    assert "Win chance at least 5% · odds 1.30 to 8.00" in plain


def test_the_text_says_for_how_many_fixtures_the_market_view_was_fitted() -> None:
    fixtures = fixtures_frame()
    avg = consensus(fixtures)
    odds = pd.concat([avg[avg["match_id"] != "M3"], soft(fixtures)], ignore_index=True)
    coupon = make_coupon(
        fixtures, odds, rho=RHO, config=ValueConfig(model_weight=0.0),
        anchor="market_avg", bet_at=["betpawa"], generated_at=STAMP,
    )  # fmt: skip
    assert (coupon.n_anchored, coupon.n_fixtures) == (2, 3)
    assert "fitted for 2 of 3 fixtures" in format_coupon(coupon)


# --------------------------------------------------------------------------- #
# The new command-line flags
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("isolated_logging")
def test_the_command_asks_for_likely_outcomes_at_short_prices_unless_told_otherwise(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert (COUPON_MIN_PROBABILITY, COUPON_MAX_ODDS) == (0.5, 3.0)
    args = [
        *real_inputs(tmp_path, artifacts),
        *common(tmp_path, artifacts),
        "--weight",
        "0",
    ]
    assert main(args) == 0
    assert "Win chance at least 50% · odds 1.30 to 3.00" in capsys.readouterr().out
    record = pd.read_csv(next((tmp_path / "out").glob("bets_*.csv")))
    assert (record["p_final"] >= 0.5 - 1e-9).all() and (
        record["odds"] <= 3.0 + 1e-9
    ).all()
    wide = [*args, "--min-probability", "0.1", "--max-odds", "8", "--min-odds", "1.5",
            "--bets-per-match", "2"]  # fmt: skip
    assert main(wide) == 0
    assert "Win chance at least 10% · odds 1.50 to 8.00" in capsys.readouterr().out
    assert main(args[:-2] + ["--weight", "0", "--min-probability", "0.9"]) == 0
    assert "No value bets" in capsys.readouterr().out


@pytest.mark.usefixtures("isolated_logging")
def test_several_odds_files_are_joined_and_an_anchor_can_be_named(
    tmp_path: Path, artifacts: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = real_inputs(tmp_path, artifacts)
    odds = pd.read_csv(tmp_path / "odds.csv")
    odds.iloc[: len(odds) // 2].to_csv(tmp_path / "first.csv", index=False)
    odds.iloc[len(odds) // 2 :].to_csv(tmp_path / "second.csv", index=False)
    rest = [*common(tmp_path, artifacts), "--anchor", "sim_sharp", "--bet-at", "sim_soft",
            "--weight", "0", "--min-probability", "0.2", "--max-odds", "8"]  # fmt: skip
    assert main([*inputs, *rest]) == 0
    whole = capsys.readouterr().out
    split = [
        "--fixtures",
        inputs[1],
        "--odds",
        str(tmp_path / "first.csv"),
        str(tmp_path / "second.csv"),
    ]
    assert main([*split, *rest]) == 0
    joined = capsys.readouterr().out
    assert whole == joined
    assert (
        "Market view: sim_sharp prices of 1X2 and over/under 2.5, fitted for 6 of 6 fixtures"
        in whole
    )
    record = pd.read_csv(next((tmp_path / "out").glob("bets_*.csv")))
    assert record["bookmaker"].isin(["sim_soft"]).all()
    assert set(record["reference_source"]) <= {"market-implied"}


@pytest.mark.usefixtures("isolated_logging")
def test_limits_that_make_no_sense_are_refused_with_exit_code_one(
    tmp_path: Path, artifacts: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    args = [*real_inputs(tmp_path, artifacts), *common(tmp_path, artifacts)]
    cases = (
        (["--min-probability", "1.5"], "min_probability must be in [0, 1)"),
        (["--max-odds", "1.1"], "need 1 < min_odds < max_odds"),
        (["--min-odds", "0.9"], "need 1 < min_odds < max_odds"),
        (["--bets-per-match", "0"], "max_bets_per_match must be at least 1"),
    )
    with caplog.at_level(logging.ERROR):
        for flags, message in cases:
            caplog.clear()
            assert main([*args, *flags]) == 1, flags
            assert message in caplog.text, (flags, caplog.text)


@pytest.mark.usefixtures("isolated_logging")
def test_a_second_odds_file_without_the_odds_columns_is_named(
    tmp_path: Path, artifacts: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    inputs = real_inputs(tmp_path, artifacts)
    pd.DataFrame({"match_id": ["a"]}).to_csv(tmp_path / "thin.csv", index=False)
    args = [*inputs, str(tmp_path / "thin.csv"), *common(tmp_path, artifacts)]
    with caplog.at_level(logging.ERROR):
        assert main(args) == 1
    assert "odds is missing columns" in caplog.text and "thin.csv" in caplog.text


def test_the_margin_removal_method_is_checked_by_the_command_line() -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--demo", "--demargin", "nope"])
    assert stopped.value.code == 2
