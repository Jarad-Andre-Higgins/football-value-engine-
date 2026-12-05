"""The pick sheet: the likeliest outcomes in every market, with a limit price.

The value coupon (:mod:`src.coupon`) answers "which prices are too generous?",
and the bookmaker feed only prices two markets (1X2 and over/under 2.5). The pick
sheet answers the other question: "what is most likely to happen, in any of the
fifty-odd markets, and what is the lowest price at which backing it still pays?"

It is a shopping list with a maximum price next to every item. For each match the
sheet lists the selections with the highest chance, such as "Arsenal or draw" or
"over 1.5 goals", and for each the **limit price**: take it only if the bookmaker
pays at least this. A pick is not a bet until a price reaches its limit. Where the
feed has a real price (1X2, over/under 2.5, or prices you typed in) the sheet shows
it beside the limit.

Where the chances come from::

    chance = (1 - w) * market view + w * model view

* The **market view** is the score matrix fitted to a bookmaker's 1X2 and
  over/under 2.5 prices (:mod:`src.implied`), the best calibrated source there is.
* The **model view** is the matrix of the xG model.
* ``w`` is the model weight fitted by ``python -m src.blend`` (zero until the model
  proves it adds something to the market).

To keep the list honest the sheet asks for agreement: by default a selection is
only listed when *both* views give it at least the minimum chance. Picking the
likeliest of two hundred selections from noisy estimates overstates their chances
(the winner's curse); the lower of two independent estimates does not.

Several selections are one bet under different names (``AH +0.5`` and "home or
draw" win on exactly the same scores); only the first is kept. By default a match
gets at most one pick per *aspect* of the game (the result, the total goals, who
scores), so it shows a variety rather than five versions of "over".

Prices matter as much as chances. A pick whose limit price is below 1.30 is not
listed: the coupon ignores such prices by default, and at 85% or more the
bookmaker's margin leaves no room anyway.

Usage::

    python -m src.picks --fixtures data/processed/upcoming.parquet \\
        --odds data/processed/upcoming_odds.csv --anchor market_avg --bet-at bet365

    # next day, once the results are in the match table
    python -m src.picks --settle data/processed/picks/picks_all_2026-11-22_1904.csv

Fill the ``odds`` column of the ``picks_*.csv`` it writes with the prices your
bookmaker shows, and feed that file to ``python -m src.coupon --odds`` to get
stakes.
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.blend import BLEND_PATH
from src.bundle import DEFAULT_MODEL_PATH, ModelBundle, load_bundle, predict_rates
from src.config import PROCESSED_DIR
from src.coupon import (
    _add_names,
    _display,
    _echo,
    _model_weight,
    _read_odds,
    _read_table,
    clean_odds,
)
from src.demargin import DEFAULT_METHOD, METHOD_NAMES, METHODS
from src.dixon_coles import DEFAULT_MAX_GOALS
from src.enrich import ENRICHED_OUTPUT
from src.entities import DEFAULT_REGISTRY_PATH
from src.implied import Anchor, anchor_to_book, anchored_table
from src.labels import describe_selection
from src.logging_config import setup_logging
from src.markets import fixture_markets, market_set
from src.odds_history import settle
from src.upcoming import DEFAULT_LOCAL_ZONE, kickoff_label

logger = logging.getLogger("src.picks")

PICKS_DIR: Final[Path] = PROCESSED_DIR / "picks"
KEY: Final[list[str]] = ["match_id", "market_id", "selection"]
#: Every kind of market, in catalog order (what ``--only`` and ``--exclude`` accept).
FAMILIES: Final[tuple[str, ...]] = tuple(dict.fromkeys(market_set().catalog["family"]))
#: The aspects of a match a pick can be about, by the root of the market id.
#: One pick per aspect keeps the list of a match varied.
ASPECTS: Final[dict[str, tuple[str, ...]]] = {
    "result": ("1X2", "DC", "DNB", "EH", "AH", "WM"),
    "total goals": ("OU", "TG", "GB4", "GB3", "OE"),
    "who scores": (
        "BTTS",
        "TT_HOME",
        "TT_AWAY",
        "TG_HOME",
        "TG_AWAY",
        "TS_HOME",
        "TS_AWAY",
        "WTN_HOME",
        "WTN_AWAY",
    ),
    "combination": ("1X2_BTTS", "1X2_OU", "DC_OU", "DC_BTTS", "BTTS_OU"),
    "exact score": ("CS",),
}
ASPECT_OF: Final[dict[str, str]] = {
    root: aspect for aspect, roots in ASPECTS.items() for root in roots
}
DEFAULT_TOP: Final[int] = 8
DEFAULT_TEMPLATE_BOOK: Final[str] = "betpawa"
#: Edges of the chance bands in the settlement report.
BAND_EDGES: Final[tuple[float, ...]] = tuple(round(x / 10, 1) for x in range(11))
TEMPLATE_COLUMNS: Final[tuple[str, ...]] = (
    "match_id",
    "bookmaker",
    "market_id",
    "selection",
    "odds",
)
PICK_COLUMNS: Final[tuple[str, ...]] = (
    *TEMPLATE_COLUMNS,
    "league",
    "date",
    "kickoff",
    "home",
    "away",
    "description",
    "aspect",
    "probability",
    "p_model",
    "p_market",
    "refund",
    "fair_odds",
    "limit_odds",
    "pick_rank",
    "feed_book",
    "feed_odds",
    "meets_limit",
)
MATCH_COLUMNS: Final[tuple[str, ...]] = (
    "match_id",
    "league",
    "date",
    "kickoff",
    "home",
    "away",
    "anchored",
    "market_home",
    "market_draw",
    "market_away",
    "model_home",
    "model_draw",
    "model_away",
)


@dataclass(frozen=True)
class PickConfig:
    """What counts as a pick.

    Attributes:
        min_probability: Lowest chance a pick may have.
        min_odds: Lowest limit price a pick may have. Above a chance of about 80%
            the limit falls under 1.30, which the coupon ignores by default and
            where the bookmaker's margin leaves no room anyway.
        margin: How far above fair odds a price must be before it is worth taking.
            The limit price is ``(1 - refund + margin) / chance``.
        per_match: Most picks listed for one match.
        one_per_aspect: List at most one pick per aspect of the game (the result,
            the total goals, who scores, ...) for a match.
        require_both: Where there is a market view, the market's and the model's
            chance must each reach ``min_probability``.
        only: List only these kinds of market (empty means all).
        exclude: Never list these kinds of market.
    """

    min_probability: float = 0.60
    min_odds: float = 1.30
    margin: float = 0.04
    per_match: int = 3
    one_per_aspect: bool = True
    require_both: bool = True
    only: frozenset[str] = frozenset()
    exclude: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Reject settings that cannot describe a sensible list."""
        if not 0.0 < self.min_probability < 1.0:
            raise ValueError(
                f"min_probability must be in (0, 1), got {self.min_probability}"
            )
        if not self.min_odds > 1.0:
            raise ValueError(f"min_odds must be above 1, got {self.min_odds}")
        if not self.margin >= 0.0:
            raise ValueError(f"margin cannot be negative, got {self.margin}")
        if self.per_match < 1:
            raise ValueError(f"per_match must be at least 1, got {self.per_match}")
        unknown = (self.only | self.exclude) - set(FAMILIES)
        if unknown:
            raise ValueError(
                f"unknown kinds of market {sorted(unknown)}; choose from {list(FAMILIES)}"
            )


@dataclass(frozen=True)
class Sheet:
    """A finished pick sheet.

    Attributes:
        table: Every selection of every fixture with its chances and flags.
        picks: The listed picks (``PICK_COLUMNS``), match by match.
        matches: One row per fixture (``MATCH_COLUMNS``).
        config: The rules that were used.
        weight: Model weight in the chances.
        weight_source: Where the weight came from, in words.
        anchor_book: The bookmaker whose prices anchor the market view, if any.
        bet_at: Bookmakers whose prices are shown beside the limits.
        generated_at: UTC time of the run.
        notes: Data problems found on the way, in words.
        top: How many of the best picks the text singles out.
    """

    table: pd.DataFrame
    picks: pd.DataFrame
    matches: pd.DataFrame
    config: PickConfig
    weight: float
    weight_source: str
    anchor_book: str | None
    bet_at: tuple[str, ...]
    generated_at: datetime
    notes: tuple[str, ...] = ()
    top: int = DEFAULT_TOP


# --------------------------------------------------------------------------- #
# Every selection, with the market's chance and the model's
# --------------------------------------------------------------------------- #
def selection_table(
    fixtures: pd.DataFrame,
    rho: float,
    *,
    anchor: Anchor | None = None,
    weight: float = 0.0,
    max_goals: int = DEFAULT_MAX_GOALS,
) -> pd.DataFrame:
    """The chance of every selection of every fixture, from the model and the market.

    Args:
        fixtures: ``match_id``, ``lam_home`` and ``lam_away`` per fixture (the
            model's goal rates).
        rho: Dixon-Coles dependence parameter.
        anchor: The market view (see :func:`src.implied.anchor_to_book`). A
            fixture it does not cover is priced by the model alone.
        weight: Share of the final chance taken from the model; the rest comes
            from the market view. Fixtures without a market view use the model
            whatever the weight.
        max_goals: Size of the score grid.

    Returns:
        One row per fixture and selection: the market catalog columns,
        ``p_model``, ``push_model``, ``p_market`` and ``push_market`` (NaN without
        a market view), ``anchored``, the final ``probability`` and
        ``push_probability`` (the chance the stake is refunded) and ``fair_odds``.

    Raises:
        ValueError: If ``weight`` is outside 0 to 1.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be between 0 and 1, got {weight}")
    table = fixture_markets(
        fixtures[["lam_home", "lam_away"]],
        rho,
        match_ids=fixtures["match_id"],
        max_goals=max_goals,
    ).rename(columns={"probability": "p_model", "push_probability": "push_model"})
    table = table.drop(columns="fair_odds")
    if anchor is not None and not anchor.rates.empty:
        view = anchored_table(anchor, rho, max_goals)[[*KEY, "p_anchor", "push_anchor"]]
        table = table.merge(view, on=KEY, how="left", validate="one_to_one")
    else:
        table = table.assign(p_anchor=np.nan, push_anchor=np.nan)
    table = table.rename(columns={"p_anchor": "p_market", "push_anchor": "push_market"})
    anchored = table["p_market"].notna().to_numpy()
    probability = np.where(
        anchored,
        (1.0 - weight) * table["p_market"].to_numpy() + weight * table["p_model"].to_numpy(),
        table["p_model"].to_numpy(),
    )  # fmt: skip
    refund = np.where(
        anchored,
        (1.0 - weight) * table["push_market"].to_numpy()
        + weight * table["push_model"].to_numpy(),
        table["push_model"].to_numpy(),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        fair = np.where(probability > 0.0, (1.0 - refund) / probability, np.inf)
    return table.assign(
        anchored=anchored,
        probability=probability,
        push_probability=refund,
        fair_odds=fair,
    )


def aspect_of(market_id: str) -> str:
    """The aspect of the game a market is about (``result``, ``total goals``, ...).

    Raises:
        KeyError: For a market no aspect lists, so a new market cannot slip in
            unclassified.
    """
    return ASPECT_OF[market_id.split(":", 1)[0]]


@cache
def _catalog_positions() -> pd.DataFrame:
    """Each catalog selection's place and a signature shared by identical bets.

    Two selections with the same winning and refunded squares are the same bet
    under two names (``AH +0.5`` and "home or draw"), so they get one signature.
    """
    markets = market_set()
    squares = np.concatenate([markets.win, markets.push], axis=1)
    _, signature = np.unique(squares, axis=0, return_inverse=True)
    frame = markets.catalog[["market_id", "selection"]].copy()
    frame["position"] = np.arange(len(frame))
    frame["signature"] = np.asarray(signature).reshape(-1)
    return frame


def choose_picks(table: pd.DataFrame, config: PickConfig | None = None) -> pd.DataFrame:
    """Flag the picks among the selections of a :func:`selection_table`.

    A selection is *eligible* when its chance reaches the configured minimum (and,
    with ``require_both`` and a market view, so do both the market's and the
    model's chance), its limit price reaches the minimum price, and its kind of
    market is allowed. Per match the eligible selections are ranked by chance, a
    bet listed under two names counts once, and, by default, only the best of each
    aspect of the game stays; the first ``per_match`` are the picks.

    Args:
        table: From :func:`selection_table`.
        config: The rules; defaults to :class:`PickConfig`.

    Returns:
        A copy of ``table`` with ``aspect``, ``limit_odds`` (the lowest price worth
        taking, rounded up to the cent), ``eligible``, ``pick_rank`` (1 is the
        likeliest; NaN for selections that are not picks) and ``picked``.
    """
    config = config or PickConfig()
    columns = (
        *KEY,
        "family",
        "probability",
        "push_probability",
        "p_model",
        "p_market",
        "anchored",
    )
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"table is missing columns: {missing}")
    work = table.reset_index(drop=True).merge(
        _catalog_positions(), on=["market_id", "selection"], how="left"
    )
    chance = work["probability"].to_numpy(dtype="float64")
    refund = work["push_probability"].to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        limit = (1.0 - refund + config.margin) / chance
    limit_odds = np.where(
        np.isfinite(limit) & (limit > 0.0),
        np.ceil(limit * 100.0 - 1e-9) / 100.0,
        np.nan,
    )
    work["limit_odds"] = limit_odds
    work["aspect"] = [aspect_of(market) for market in work["market_id"]]
    with np.errstate(invalid="ignore"):
        eligible = (chance >= config.min_probability) & (limit_odds >= config.min_odds)
        if config.require_both:
            floor = config.min_probability
            agree = (work["p_model"].to_numpy(dtype="float64") >= floor) & (
                work["p_market"].to_numpy(dtype="float64") >= floor
            )
            eligible &= np.where(work["anchored"].to_numpy(dtype=bool), agree, True)
    if config.only:
        eligible &= work["family"].isin(config.only).to_numpy()
    if config.exclude:
        eligible &= ~work["family"].isin(config.exclude).to_numpy()
    work["eligible"] = eligible

    place = {match: order for order, match in enumerate(pd.unique(work["match_id"]))}
    pool = work[work["eligible"]].assign(_match=lambda t: t["match_id"].map(place))
    pool = pool.sort_values(
        ["_match", "probability", "position"],
        ascending=[True, False, True],
        kind="stable",
    )
    pool = pool.drop_duplicates(["match_id", "signature"])
    if config.one_per_aspect:
        pool = pool.drop_duplicates(["match_id", "aspect"])
    rank = pool.groupby("match_id", sort=False).cumcount() + 1
    chosen = pool.index[(rank <= config.per_match).to_numpy()]
    work["pick_rank"] = np.nan
    work.loc[chosen, "pick_rank"] = rank[chosen].astype("float64")
    work["picked"] = work["pick_rank"].notna()
    return work.drop(columns=["position", "signature"])


# --------------------------------------------------------------------------- #
# Building the sheet
# --------------------------------------------------------------------------- #
def _best_prices(odds: pd.DataFrame, books: Iterable[str]) -> pd.DataFrame:
    """The best price of each selection among ``books``: ``feed_book`` and ``feed_odds``."""
    wanted = set(books)
    priced = odds[odds["bookmaker"].isin(wanted)]
    best = priced.sort_values("odds", ascending=False, kind="stable").drop_duplicates(
        KEY
    )
    return best[[*KEY, "bookmaker", "odds"]].rename(
        columns={"bookmaker": "feed_book", "odds": "feed_odds"}
    )


def _market_views(table: pd.DataFrame, anchor: Anchor | None) -> pd.DataFrame:
    """Per fixture, the model's 1X2 and (where anchored) the market's, side by side."""
    result = table[(table["market_id"] == "1X2")].pivot(
        index="match_id", columns="selection", values="p_model"
    )
    views = pd.DataFrame(
        {
            f"model_{name}": result.get(name, pd.Series(np.nan, index=result.index))
            for name in ("home", "draw", "away")
        }
    )
    if anchor is not None and not anchor.targets.empty:
        market = anchor.targets.rename(
            columns={
                "p_home": "market_home",
                "p_draw": "market_draw",
                "p_away": "market_away",
            }
        )[["market_home", "market_draw", "market_away"]]
        views = views.join(market, how="left")
    for name in ("market_home", "market_draw", "market_away"):
        if name not in views.columns:
            views[name] = np.nan
    return views


def _fixture_frame(fixtures: pd.DataFrame, local_zone: str | None) -> pd.DataFrame:
    """Names, league, date and kick-off of each fixture."""
    frame = _display(fixtures)
    if "kickoff_time" in fixtures.columns and "date" in fixtures.columns:
        days = pd.to_datetime(fixtures["date"], errors="coerce")
        labels = [
            kickoff_label(day, clock, local_zone) if pd.notna(day) else ""
            for day, clock in zip(days, fixtures["kickoff_time"])
        ]
        frame["kickoff"] = [
            "" if label == "time not given" else label for label in labels
        ]
    else:
        frame["kickoff"] = ""
    return frame


def build_sheet(
    fixtures: pd.DataFrame,
    *,
    rho: float,
    odds: pd.DataFrame | None = None,
    anchor: str | None = None,
    demargin: str = DEFAULT_METHOD,
    weight: float = 0.0,
    weight_source: str = "default",
    config: PickConfig | None = None,
    bet_at: Iterable[str] | None = None,
    template_book: str = DEFAULT_TEMPLATE_BOOK,
    top: int = DEFAULT_TOP,
    local_zone: str | None = DEFAULT_LOCAL_ZONE,
    generated_at: datetime | None = None,
) -> Sheet:
    """Turn goal rates (and, if there are any, prices) into a pick sheet.

    Args:
        fixtures: One row per fixture with ``match_id``, ``lam_home`` and
            ``lam_away``; optionally the display columns the coupon uses
            (``home_name``/``away_name``, ``league``, ``date``) and
            ``kickoff_time``.
        rho: Dixon-Coles dependence parameter of the model.
        odds: Bookmaker prices (the coupon's odds layout), used to anchor the
            market view and to show prices beside the limits.
        anchor: The bookmaker whose 1X2 and over/under 2.5 prices give the market
            view (an averaged or sharp book). Without it the sheet is the model's
            alone.
        demargin: How the margin is taken out of the anchor's prices.
        weight: Model weight in the chances.
        weight_source: Words saying where ``weight`` came from.
        config: What counts as a pick.
        bet_at: Bookmakers whose price is shown next to each limit.
        template_book: Bookmaker name written into the price template.
        top: How many of the best picks the text singles out (0 for none).
        local_zone: Time zone shown beside UK kick-off times.
        generated_at: Time of the run (UTC); defaults to now.

    Returns:
        The :class:`Sheet`. No usable fixture gives an empty sheet with notes, not
        an error.

    Raises:
        ValueError: If columns are missing, a match id repeats, ``top`` is
            negative or ``weight`` is outside 0 to 1.
    """
    config = config or PickConfig()
    if top < 0:
        raise ValueError(f"top cannot be negative, got {top}")
    missing = [
        c for c in ("match_id", "lam_home", "lam_away") if c not in fixtures.columns
    ]
    if missing:
        raise ValueError(f"fixtures is missing columns: {missing}")
    if fixtures["match_id"].duplicated().any():
        raise ValueError("fixtures has repeated match_id values")
    stamp = generated_at or datetime.now(UTC)
    allowed = tuple(
        sorted({name.strip().lower() for name in (bet_at or ()) if name.strip()})
    )
    anchor_book = anchor.strip().lower() if anchor and anchor.strip() else None
    notes: list[str] = []

    rates = fixtures[["lam_home", "lam_away"]].to_numpy(dtype="float64")
    usable = np.isfinite(rates).all(axis=1) & (rates > 0.0).all(axis=1)
    if not usable.all():
        notes.append(f"{int((~usable).sum())} fixtures skipped: no usable goal rates")
    fixtures = fixtures.loc[usable].reset_index(drop=True)

    def finish(
        table: pd.DataFrame, picks: pd.DataFrame, matches: pd.DataFrame
    ) -> Sheet:
        return Sheet(
            table=table,
            picks=picks,
            matches=matches,
            config=config,
            weight=weight,
            weight_source=weight_source,
            anchor_book=anchor_book,
            bet_at=allowed,
            generated_at=stamp,
            notes=tuple(notes),
            top=top,
        )

    if fixtures.empty:
        notes.append("No fixtures to list")
        return finish(
            pd.DataFrame(), pd.DataFrame(columns=list(PICK_COLUMNS)),
            pd.DataFrame(columns=list(MATCH_COLUMNS)),
        )  # fmt: skip

    clean = None
    if odds is not None:
        clean, odds_notes = clean_odds(odds, fixtures["match_id"])
        notes.extend(odds_notes)
    fitted: Anchor | None = None
    if anchor_book is not None:
        if clean is None:
            notes.append(
                f"No odds were given, so the market view of {anchor_book} is missing"
            )
        else:
            fitted = anchor_to_book(
                clean,
                anchor_book,
                rho,
                match_ids=fixtures["match_id"],
                method=demargin,
                start=fixtures.set_index("match_id")[["lam_home", "lam_away"]],
            )
            notes.extend(fitted.notes)
    if clean is not None and allowed:
        absent = sorted(set(allowed) - set(clean["bookmaker"]))
        if absent:
            notes.append(f"No prices from {', '.join(absent)}")

    table = choose_picks(
        selection_table(fixtures, rho, anchor=fitted, weight=weight), config
    )
    names = _fixture_frame(fixtures, local_zone)
    table = table.merge(names, on="match_id", how="left")
    table["description"] = [
        describe_selection(market, selection, home, away)
        for market, selection, home, away in zip(
            table["market_id"], table["selection"], table["home"], table["away"]
        )
    ]
    picks = table[table["picked"]].copy()
    picks["refund"] = picks["push_probability"]
    picks["bookmaker"] = template_book.strip().lower()
    picks["odds"] = np.nan
    if clean is not None and allowed:
        picks = picks.merge(_best_prices(clean, allowed), on=KEY, how="left")
    else:
        picks["feed_book"] = None
        picks["feed_odds"] = np.nan
    picks["meets_limit"] = np.where(
        picks["feed_odds"].notna(), picks["feed_odds"] >= picks["limit_odds"], None
    )
    place = {match: order for order, match in enumerate(fixtures["match_id"])}
    picks["_match"] = picks["match_id"].map(place)
    picks = (
        picks.sort_values(["_match", "pick_rank"], kind="stable")
        .loc[:, list(PICK_COLUMNS)]
        .reset_index(drop=True)
    )
    matches = names.merge(
        _market_views(table, fitted), left_on="match_id", right_index=True, how="left"
    )
    matches["anchored"] = matches["match_id"].isin(
        set() if fitted is None else set(fitted.rates.index)
    )
    return finish(table, picks, matches.loc[:, list(MATCH_COLUMNS)])


# --------------------------------------------------------------------------- #
# Text and files
# --------------------------------------------------------------------------- #
def _percent_triplet(row: pd.Series, prefix: str) -> str:
    values = [row[f"{prefix}_{name}"] for name in ("home", "draw", "away")]
    if any(pd.isna(value) for value in values):
        return ""
    return " / ".join(f"{value:.0%}" for value in values)


def _pick_lines(pick: pd.Series) -> list[str]:
    parts = [
        f"{pick['description']}",
        f"{pick['probability']:.0%}",
        f"fair {pick['fair_odds']:.2f}",
        f"take at {pick['limit_odds']:.2f} or better",
    ]
    lines = [f"   ➜ {' · '.join(parts)}"]
    if pick["refund"] >= 0.005:
        lines[0] += f" (stake back if it lands on the line, {pick['refund']:.0%})"
    if pd.notna(pick["feed_odds"]):
        verdict = "✔ pays enough" if bool(pick["meets_limit"]) else "✘ too short"
        lines.append(
            f"     {pick['feed_book']} pays {pick['feed_odds']:.2f}: {verdict} "
            f"(limit {pick['limit_odds']:.2f})"
        )
    return lines


def _scan_line(sheet: Sheet) -> str:
    """How much was looked at: selections, markets, and how many passed the rules."""
    table = sheet.table
    if table.empty:
        return "Nothing was scanned"
    kinds = int(sheet.picks["market_id"].map(lambda m: m.split(":", 1)[0]).nunique())
    line = (
        f"Scanned {len(table):,} selections in {table['market_id'].nunique()} markets; "
        f"{int(table['eligible'].sum()):,} passed the rules"
    )
    if kinds:
        line += f"; the picks come from {kinds} different markets"
    return line


def _rules_line(config: PickConfig) -> str:
    rule = (
        f"chance at least {config.min_probability:.0%}"
        f" · limit price at least {config.min_odds:.2f}"
        f" · margin over fair odds {config.margin:.0%}"
        f" · up to {config.per_match} per match"
    )
    if config.one_per_aspect:
        rule += ", one per aspect (result, total goals, who scores)"
    return rule


def _views_line(sheet: Sheet) -> str:
    config = sheet.config
    if sheet.anchor_book is None or not bool(sheet.matches["anchored"].any()):
        return "Chances: the model alone (no market prices to check it against)"
    source = f"the {sheet.anchor_book} prices"
    if sheet.weight <= 0.0:
        mix = f"Chances: {source}, margin removed, worked out for every market"
    else:
        mix = (
            f"Chances: {1 - sheet.weight:.0%} {source}, {sheet.weight:.0%} model "
            f"({sheet.weight_source})"
        )
    if config.require_both:
        mix += f"; a pick needs {config.min_probability:.0%} from the model too"
    return mix


def format_sheet(sheet: Sheet) -> str:
    """The pick sheet as plain text, ready for Telegram (no markup to escape)."""
    picks, matches = sheet.picks, sheet.matches
    lines = [f"⚽ PICK SHEET · {sheet.generated_at:%a %d %b %Y}"]
    lines.append(
        "The likeliest outcomes in every market, each with the lowest price worth "
        "taking. A pick is a bet only when a bookmaker pays its limit or better."
    )
    lines.append(f"Rules: {_rules_line(sheet.config)}")
    lines.append(_views_line(sheet))
    if picks.empty:
        lines += ["", "No pick met the rules."]
        lines.append(_scan_line(sheet))
    else:
        expected = float(picks["probability"].sum())
        lines.append(
            f"{len(matches)} fixtures · {len(picks)} picks · average chance "
            f"{picks['probability'].mean():.0%} · about {expected:.1f} hits expected"
        )
        lines.append(_scan_line(sheet))
        if sheet.top > 0:
            best = picks[picks["pick_rank"] == 1].sort_values(
                "probability", ascending=False, kind="stable"
            )
            best = best.head(sheet.top)
            lines += ["", "BEST PICKS (one per match, likeliest first)"]
            for number, pick in enumerate(best.itertuples(index=False), start=1):
                lines.append(
                    f"{number}. {pick.home} vs {pick.away}: {pick.description} "
                    f"{pick.probability:.0%}, take at {pick.limit_odds:.2f}+"
                )
        lines += ["", "MATCH BY MATCH"]
        for number, match in enumerate(matches.itertuples(index=False), start=1):
            mine = picks[picks["match_id"] == match.match_id]
            if mine.empty:
                continue
            row = pd.Series(match._asdict())
            when = " · ".join(
                part for part in (match.league, match.date, match.kickoff) if part
            )
            lines += ["", f"{number}) {match.home} vs {match.away}"]
            if when:
                lines.append(f"   {when}")
            market, model = (
                _percent_triplet(row, "market"),
                _percent_triplet(row, "model"),
            )
            if market and model:
                lines.append(f"   Home / draw / away: market {market} · model {model}")
            elif model:
                lines.append(f"   Home / draw / away: model {model} (no market prices)")
            for _, pick in mine.iterrows():
                lines.extend(_pick_lines(pick))
        lines += [
            "",
            (
                "Chance = how often the pick should win. Limit = fair odds plus the "
                f"{sheet.config.margin:.0%} margin; below it the bookmaker keeps the edge."
            ),
            (
                "Prices below 1.30 are ignored by python -m src.coupon unless you "
                "lower its --min-odds."
            ),
        ]
    if sheet.notes:
        lines += ["", "Data notes:", *[f"• {note}" for note in sheet.notes]]
    return "\n".join(lines)


def save_sheet(sheet: Sheet, directory: Path = PICKS_DIR) -> tuple[Path, Path, Path]:
    """Write the text, the price template and the every-selection table.

    Returns:
        ``(text, template, everything)`` paths. The template lists the picks in
        the odds layout of :mod:`src.coupon` with an empty ``odds`` column to fill
        in; the last file holds every selection of every fixture, the input of
        ``--settle``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    stamp = sheet.generated_at.strftime("%Y-%m-%d_%H%M")
    text_path = directory / f"picks_{stamp}.txt"
    template_path = directory / f"picks_{stamp}.csv"
    everything_path = directory / f"picks_all_{stamp}.csv"
    text_path.write_text(format_sheet(sheet) + "\n", encoding="utf-8")
    sheet.picks.to_csv(template_path, index=False)
    sheet.table.to_csv(everything_path, index=False)
    return text_path, template_path, everything_path


# --------------------------------------------------------------------------- #
# Settling a sheet
# --------------------------------------------------------------------------- #
def settle_picks(table: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Add ``settled``, ``won`` and ``push`` (stake refunded) to a saved sheet table.

    Args:
        table: The every-selection table of a sheet (``match_id``, ``market_id``,
            ``selection``).
        results: One row per match with ``match_id``, ``home_goals`` and
            ``away_goals``; matches without a usable score stay unsettled.

    Raises:
        ValueError: If columns are missing or a match has several results.
    """
    missing = [column for column in KEY if column not in table.columns]
    if missing:
        raise ValueError(f"table is missing columns: {missing}")
    settled = settle(table.assign(odds=2.0), results)
    return settled.drop(columns=["odds", "profit"])


def calibration_bands(settled: pd.DataFrame) -> pd.DataFrame:
    """Expected against actual hit rate, by band of chance, for whole-stake selections.

    Returns:
        ``band``, ``n``, ``expected`` (mean chance) and ``actual`` (share that won).
    """
    rows = settled[settled["settled"] & (settled["push_probability"] < 1e-12)]
    if rows.empty:
        return pd.DataFrame(columns=["band", "n", "expected", "actual"])
    place = pd.cut(
        rows["probability"], bins=list(BAND_EDGES), labels=False, include_lowest=True
    )
    grouped = (
        rows.assign(band=place, hit=rows["won"].astype("float64"))
        .groupby("band", sort=True)
        .agg(
            n=("hit", "size"), expected=("probability", "mean"), actual=("hit", "mean")
        )
        .reset_index()
    )
    grouped["band"] = [
        f"{BAND_EDGES[int(index)]:.0%} to {BAND_EDGES[int(index) + 1]:.0%}"
        for index in grouped["band"]
    ]
    return grouped


def _text(value: object) -> str:
    """A cell as text; a missing value is an empty string."""
    return "" if value is None or pd.isna(value) else str(value)


def _brier(chance: NDArray[np.float64], won: NDArray[np.float64]) -> float:
    return float(np.mean((chance - won) ** 2))


def format_settlement(settled: pd.DataFrame, label: str = "") -> str:
    """How a settled sheet did: the picks one by one, the totals, the calibration."""
    played = settled[settled["settled"]]
    n_matches = played["match_id"].nunique()
    title = "PICK SHEET RESULTS" + (f" · {label}" if label else "")
    lines = [title]
    picks = (
        played[played["picked"].astype(bool)]
        if "picked" in played.columns
        else played.iloc[0:0]
    )
    lines.append(
        f"{n_matches} of {settled['match_id'].nunique()} matches have a final score."
    )
    if picks.empty:
        lines.append("No settled picks yet.")
    else:
        hits = int(picks["won"].sum())
        refunded = int(picks["push"].sum())
        expected = float(picks["probability"].sum())
        lines.append(
            f"Picks: {len(picks)} settled · {hits} won ({hits / len(picks):.0%}) · "
            f"expected {expected:.1f} ({expected / len(picks):.0%})"
            + (f" · {refunded} stake back" if refunded else "")
        )
        for pick in picks.sort_values(
            ["match_id", "pick_rank"], kind="stable"
        ).itertuples(index=False):
            mark = "✔" if pick.won else ("↺" if pick.push else "✘")
            home = _text(getattr(pick, "home", ""))
            away = _text(getattr(pick, "away", ""))
            match = f"{home} vs {away}" if home or away else str(pick.match_id)
            what = _text(getattr(pick, "description", "")) or (
                f"{pick.market_id} {pick.selection}"
            )
            lines.append(f"  {mark} {match} · {what} · chance {pick.probability:.0%}")
    bands = calibration_bands(settled)
    if not bands.empty:
        lines += [
            "",
            "Every selection of those matches, by the chance the sheet gave it:",
        ]
        lines.append(f"  {'chance':<12}{'n':>7}{'expected':>10}{'actual':>9}")
        for band in bands.itertuples(index=False):
            lines.append(
                f"  {band.band:<12}{band.n:>7,}{band.expected:>10.1%}{band.actual:>9.1%}"
            )
    whole = played[played["push_probability"] < 1e-12]
    both = (
        whole[whole["anchored"].astype(bool)]
        if "anchored" in whole.columns
        else whole.iloc[0:0]
    )
    if len(both) > 0 and both["p_market"].notna().all():
        won = both["won"].to_numpy(dtype="float64")
        lines += [
            "",
            (
                "Brier score on market-anchored matches (lower is better): "
                f"model {_brier(both['p_model'].to_numpy(dtype='float64'), won):.4f} · "
                f"market {_brier(both['p_market'].to_numpy(dtype='float64'), won):.4f} · "
                f"sheet {_brier(both['probability'].to_numpy(dtype='float64'), won):.4f} "
                f"({len(both):,} selections)"
            ),
        ]
    lines.append(
        "A few matches say little: judge the sheet over many weekends, and "
        "remember that the picks of one match share its goals."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _family(text: str) -> str:
    return text.strip().upper()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="The likeliest outcomes in every market, with limit prices."
    )
    inputs = parser.add_argument_group("inputs")
    inputs.add_argument(
        "--fixtures", type=Path, help="features of the upcoming matches"
    )
    inputs.add_argument(
        "--odds",
        type=Path,
        nargs="+",
        help="bookmaker odds file(s): they anchor the chances and show prices",
    )
    inputs.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    inputs.add_argument("--blend", type=Path, default=BLEND_PATH)
    inputs.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    chances = parser.add_argument_group("chances")
    chances.add_argument(
        "--anchor",
        metavar="BOOKMAKER",
        help="take the market view from this bookmaker's 1X2 and over/under 2.5 "
        "prices (market_avg is a good choice)",
    )
    chances.add_argument(
        "--demargin",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help="how the margin is removed (" + ", ".join(METHOD_NAMES.values()) + ")",
    )
    chances.add_argument(
        "--weight", type=float, help="model weight 0-1 (default: fitted)"
    )
    rules = parser.add_argument_group("what counts as a pick")
    rules.add_argument(
        "--min-probability", type=float, default=PickConfig.min_probability
    )
    rules.add_argument(
        "--min-odds",
        type=float,
        default=PickConfig.min_odds,
        help="lowest limit price to list; the coupon's own floor is 1.30 "
        "(default: %(default)s)",
    )
    rules.add_argument(
        "--margin",
        type=float,
        default=PickConfig.margin,
        help="how far above fair odds a price must be (default: %(default)s)",
    )
    rules.add_argument("--per-match", type=int, default=PickConfig.per_match)
    rules.add_argument(
        "--repeat-aspects",
        action="store_true",
        help="allow several picks about the same aspect (say two goal lines) "
        "in one match",
    )
    rules.add_argument(
        "--either-view",
        action="store_true",
        help="do not require the model to agree with the market",
    )
    rules.add_argument("--only", nargs="+", type=_family, metavar="FAMILY")
    rules.add_argument("--exclude", nargs="+", type=_family, metavar="FAMILY")
    output = parser.add_argument_group("output")
    output.add_argument(
        "--bet-at",
        nargs="+",
        metavar="BOOKMAKER",
        help="show these bookmakers' prices beside the limits",
    )
    output.add_argument(
        "--top", type=int, default=DEFAULT_TOP, help="best picks to list"
    )
    output.add_argument("--template-book", default=DEFAULT_TEMPLATE_BOOK)
    output.add_argument("--local-zone", default=DEFAULT_LOCAL_ZONE)
    output.add_argument("--output-dir", type=Path, default=PICKS_DIR)
    settling = parser.add_argument_group("settling a sheet")
    settling.add_argument(
        "--settle",
        type=Path,
        nargs="+",
        metavar="PICKS_ALL_CSV",
        help="score saved picks_all_*.csv files against the final scores",
    )
    settling.add_argument("--results", type=Path, default=ENRICHED_OUTPUT)
    args = parser.parse_args(argv)
    if args.settle is None and args.fixtures is None:
        parser.error("give --fixtures to make a sheet, or --settle to score one")
    if args.settle is not None and args.fixtures is not None:
        parser.error("--settle cannot be combined with --fixtures")
    if args.top < 0:
        parser.error("--top cannot be negative")
    return args


def _load_model(path: Path, log: logging.Logger) -> ModelBundle | None:
    try:
        return load_bundle(path)
    except FileNotFoundError:
        log.error("Model not found: %s; run python -m src.build_model first", path)
    except (
        TypeError,
        ValueError,
        EOFError,
        AttributeError,
        ImportError,
        pickle.UnpicklingError,
    ) as exc:
        log.error("Cannot load the model %s: %s", path, exc)
    return None


def _settle_main(args: argparse.Namespace, log: logging.Logger) -> int:
    try:
        results = _read_table(args.results)
        frames = []
        for path in args.settle:
            frame = pd.read_csv(path)
            frames.append(frame.assign(sheet=path.name))
        table = pd.concat(frames, ignore_index=True)
        pieces = [
            settle_picks(part.drop(columns="sheet"), results).assign(sheet=name)
            for name, part in table.groupby("sheet", sort=True)
        ]
        settled = pd.concat(pieces, ignore_index=True)
    except (OSError, KeyError, ValueError, pd.errors.ParserError) as exc:
        log.error("Cannot settle the sheet: %s", exc)
        return 1
    label = ", ".join(path.name for path in args.settle)
    _echo(format_settlement(settled, label))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Build, print and save the pick sheet (or settle a saved one).

    Returns ``0`` when a sheet was produced (even one without picks) and ``1`` when
    an input is missing or unusable.
    """
    args = _parse_args(argv)
    log = setup_logging("picks")
    if args.settle is not None:
        return _settle_main(args, log)
    bundle = _load_model(args.model, log)
    if bundle is None:
        return 1
    weight, weight_source = _model_weight(args.weight, args.blend, log)
    try:
        config = PickConfig(
            min_probability=args.min_probability,
            min_odds=args.min_odds,
            margin=args.margin,
            per_match=args.per_match,
            one_per_aspect=not args.repeat_aspects,
            require_both=not args.either_view,
            only=frozenset(args.only or ()),
            exclude=frozenset(args.exclude or ()),
        )
        fixtures = _read_table(args.fixtures).reset_index(drop=True)
        rates = predict_rates(bundle, fixtures)
        fixtures = _add_names(
            fixtures.assign(lam_home=rates["lam_home"], lam_away=rates["lam_away"]),
            args.registry,
        )
        odds = _read_odds(args.odds) if args.odds else None
        sheet = build_sheet(
            fixtures,
            rho=bundle.calibration.rho,
            odds=odds,
            anchor=args.anchor,
            demargin=args.demargin,
            weight=weight,
            weight_source=weight_source,
            config=config,
            bet_at=args.bet_at,
            template_book=args.template_book,
            top=args.top,
            local_zone=args.local_zone or None,
        )
    except (OSError, KeyError, ValueError) as exc:
        log.error("Cannot build the pick sheet: %s", exc)
        return 1
    text_path, template_path, everything_path = save_sheet(sheet, args.output_dir)
    _echo(format_sheet(sheet))
    log.info(
        "Pick sheet: %d picks from %d fixtures; saved %s, %s and %s",
        len(sheet.picks),
        len(sheet.matches),
        text_path,
        template_path,
        everything_path,
    )
    for note in sheet.notes:
        log.warning("Data note: %s", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
