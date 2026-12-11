"""The thermometer: do the chances on the pick sheet come true?

A weather forecaster who says "80% chance of rain" is honest if it rains on about
eight of every ten such days. If it rains on nine, the forecaster is too cautious;
if on six, too confident. The pick sheet is a forecaster too: every pick carries a
chance, and the limit price next to it is built from that chance. This audit keeps
the forecaster's record. It replays the sheet on every past match, settles the
picks from the final scores and counts how often "80%" really won.

What is replayed
----------------
For every match with complete prices from one bookmaker (by default the market
average's *early* prices, the ones a Friday sheet sees) the audit does what
``python -m src.picks --anchor market_avg`` does for a fixture:

1. turn the book's 1X2 and over/under 2.5 prices into margin-free probabilities,
   fit the score board to them (:mod:`src.implied`) and read the 208 selections of
   the 55 markets off that board;
2. choose the picks with the live sheet's own code (:func:`src.picks.choose_picks`):
   a chance of at least 60%, a limit price of at least 1.30, at most three picks a
   match, one per aspect of the game;
3. settle every selection and every pick from the final score.

No chance looks at the result of its own match. The one number fitted on the whole
history is the Dixon-Coles ``rho`` (one number from thousands of matches; the live
sheet also uses a single fixed ``rho``).

What it reports
---------------
* **The board**: every selection of every match, by the chance it was given. Do the
  70-80% selections win 70-80% of the time? By family of market, and for each
  single selection (if "under 4.5" really wins 86% where the board says 80%, the
  limits for it are too strict; if only 74%, too generous).
* **The picks**: the same record for what the sheet would have listed.
* **Real prices**: for 1X2 and over/under 2.5, the only markets with historical
  prices, how often the bookmaker's price reached the limit and what flat stakes on
  those picks returned.
* **The second opinion**: whether the model's own board is any better than the
  market's, family by family, and whether picks the model also likes win more.
* **The stretch test**: the model's forecasts look like a photograph with too little
  contrast, favourites not strong enough and underdogs not weak enough. The test
  stretches the contrast by one number fitted on past seasons only, and asks
  whether the stretched model then adds anything to the closing market. If yes, the
  blend weight in ``models/blend.json`` should not be zero.

Limits worth knowing:

* Only 1X2 and over/under 2.5 have prices in the history. Every other market is
  priced from the same board, so the audit tests whether that board's chances come
  true, not whether a bookmaker's price for them was generous.
* Selections of one match share its goals, and matches of one week share news and
  weather, so every interval resamples whole weeks.
* An audit of past seasons says what the board did, not what it will do.

Usage::

    python -m src.reliability
    python -m src.reliability --book avg --snapshot early --bet-at b365
    python -m src.reliability --market-only          # skip the model parts
    python -m src.reliability --book ps --output-dir data/processed/reliability_ps
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.backtest import (
    DEFAULT_RESAMPLES,
    ENRICHED_REQUIRED,
    FIRST_SEASON,
    MIN_CALIBRATION_MATCHES,
    batch_start,
    cluster_bootstrap,
)
from src.blend import BLEND_PATH
from src.config import PROCESSED_DIR
from src.coupon import _model_weight
from src.demargin import DEFAULT_METHOD, METHODS
from src.dixon_coles import DEFAULT_MAX_GOALS
from src.enrich import ENRICHED_OUTPUT
from src.evaluate import fit_rho
from src.implied import DEFAULT_MAX_ERROR, Anchor, anchor_to_book
from src.labels import describe_selection
from src.logging_config import setup_logging
from src.markets import market_set
from src.odds_history import (
    BOOKS,
    FAIR_BOOKS,
    KEY,
    MARKETS,
    SNAPSHOTS,
    odds_long,
    settle,
)
from src.picks import PickConfig, choose_picks, selection_table
from src.stretch import (
    DEFAULT_TEST_FROM_SEASON,
    StretchResult,
    stretch_lines,
    stretch_report,
    stretch_verdict,
    walk_forward_rates,
)
from src.train import OOF_OUTPUT

logger = logging.getLogger("src.reliability")

RELIABILITY_DIR: Final[Path] = PROCESSED_DIR / "reliability"
#: The market average's early prices are what ``--anchor market_avg`` reads live.
DEFAULT_BOOK: Final[str] = "avg"
DEFAULT_SNAPSHOT: Final[str] = "early"
DEFAULT_BET_AT: Final[tuple[str, ...]] = ("b365",)
#: Where the first anchoring pass starts when ``rho`` is fitted from the data.
START_RHO: Final[float] = -0.05
#: Fewest matches a fitted ``rho`` may rest on.
MIN_RHO_MATCHES: Final[int] = 200
N_BANDS: Final[int] = 10
#: A gap smaller than this (in probability) is not worth a change of limits.
MATERIAL_GAP: Final[float] = 0.02
#: Fewest selections in a group for it to be listed on its own.
MIN_GROUP: Final[int] = 100
#: Rows listed on each side of the "selections that are off" table.
SHOWN: Final[int] = 8

UNDERRATED: Final[str] = "underrated"
OVERRATED: Final[str] = "overrated"
ABOUT_RIGHT: Final[str] = "about right"
UNCLEAR: Final[str] = "unclear"
TOO_FEW: Final[str] = "too few"

GAP_COLUMNS: Final[tuple[str, ...]] = (
    "n",
    "expected",
    "actual",
    "gap",
    "gap_low",
    "gap_high",
    "reading",
)
LIMIT_COLUMNS: Final[tuple[str, ...]] = ("refund", "limit_now", "limit_true")
BOARD_COLUMNS: Final[tuple[str, ...]] = ("season", "week", "sel", "p", "push", "won")
PICK_COLUMNS: Final[tuple[str, ...]] = (
    "match_id",
    "season",
    "week",
    "variant",
    "market_id",
    "selection",
    "family",
    "aspect",
    "probability",
    "push_probability",
    "limit_odds",
    "pick_rank",
    "p_market",
    "p_model",
    "model_chance",
    "won",
    "push",
)
OPINION_COLUMNS: Final[tuple[str, ...]] = (
    "week",
    "family",
    "n",
    "sse_market",
    "d_model",
    "d_sheet",
)
PRICE_COLUMNS: Final[tuple[str, ...]] = (
    "variant",
    "market_id",
    "picks",
    "priced",
    "expected",
    "actual",
    "mean_edge",
    "roi",
    "roi_low",
    "roi_high",
    "at_limit",
    "at_limit_hit",
    "at_limit_roi",
    "at_limit_roi_low",
    "at_limit_roi_high",
)


def _require(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


# --------------------------------------------------------------------------- #
# Expected against actual
# --------------------------------------------------------------------------- #
def band_index(chance: ArrayLike) -> NDArray[np.intp]:
    """Band 0 to 9 of each chance: ``[0, 10%)``, ``[10%, 20%)`` ... ``[90%, 100%]``."""
    values = np.asarray(chance, dtype="float64")
    return np.clip(np.floor(values * N_BANDS), 0, N_BANDS - 1).astype(np.intp)


def band_label(index: int) -> str:
    """Name of a band, for example ``"60-70%"`` for band 6."""
    low = index * 100 // N_BANDS
    return f"{low}-{low + 100 // N_BANDS}%"


def _reading(gap: float, low: float, high: float) -> str:
    """Plain word for a gap between the actual and the expected hit rate.

    ``underrated`` means reality beats the board (its limits are too strict) and
    ``overrated`` that reality falls short (its limits are too generous); both
    need an interval that excludes zero and a gap worth acting on. ``about right``
    needs an interval inside the material gap, and anything else is ``unclear``.
    """
    if not (np.isfinite(gap) and np.isfinite(low) and np.isfinite(high)):
        return UNCLEAR
    if low > 0.0 and gap >= MATERIAL_GAP:
        return UNDERRATED
    if high < 0.0 and gap <= -MATERIAL_GAP:
        return OVERRATED
    if low > -MATERIAL_GAP and high < MATERIAL_GAP:
        return ABOUT_RIGHT
    return UNCLEAR


def gap_table(
    frame: pd.DataFrame,
    by: Sequence[str] = (),
    *,
    margin: float | None = None,
    min_n: int = 0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> pd.DataFrame:
    """Expected against actual hit rate of groups of selections, with an interval.

    Every group is judged on the gap ``actual - expected``, the share of its
    selections that won minus the mean chance they were given. The interval
    resamples whole weeks (:func:`src.backtest.cluster_bootstrap`), so selections
    that share a match or a weekend count as one piece of evidence, not many.

    Args:
        frame: One row per selection with ``p`` (its chance), ``won`` and ``week``
            (the week it belongs to), the ``by`` columns, and ``push`` when
            ``margin`` is given.
        by: Columns that define the groups; none gives a single row.
        margin: When given, add the limit price the sheet would set at the group's
            average chance (``limit_now``) and at the hit rate actually seen
            (``limit_true``), both ``(1 - refund + margin) / chance``.
        min_n: Groups with fewer selections than this read :data:`TOO_FEW`: an
            interval from a handful of cases says nothing, whatever it looks like.
            The numbers are still given.
        n_resamples: Bootstrap resamples.
        seed: Seed of the resampling.

    Returns:
        The ``by`` columns, then ``n``, ``expected``, ``actual``, ``gap``,
        ``gap_low``, ``gap_high`` (95% interval of the gap) and ``reading``
        (:data:`UNDERRATED`, :data:`OVERRATED`, :data:`ABOUT_RIGHT`,
        :data:`UNCLEAR` or :data:`TOO_FEW`), plus ``refund``, ``limit_now`` and
        ``limit_true`` with a ``margin``. Groups appear in sorted key order; an
        empty frame gives an empty table with the same columns.

    Raises:
        ValueError: For missing columns, a chance that is not a finite number, or a
            row without a week.
    """
    needed = ["p", "won", "week", *by, *(["push"] if margin is not None else [])]
    _require(frame, needed, "the table")
    columns = [*by, *GAP_COLUMNS, *(LIMIT_COLUMNS if margin is not None else ())]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    chance = frame["p"].to_numpy(dtype="float64")
    if not np.isfinite(chance).all():
        raise ValueError("every chance must be a finite number")
    if frame["week"].isna().any():
        raise ValueError("every row needs a week")
    won = frame["won"].to_numpy(dtype="float64")
    refund = (
        frame["push"].to_numpy(dtype="float64") if margin is not None else chance * 0.0
    )
    week, weeks = pd.factorize(frame["week"], sort=True)
    if by:
        ids = frame.groupby(list(by), sort=True, dropna=False).ngroup().to_numpy()
        first = (
            frame.assign(_group=ids)
            .drop_duplicates("_group")
            .sort_values("_group")[list(by)]
        )
        keys = first.to_dict("records")
    else:
        ids = np.zeros(len(frame), dtype=np.intp)
        keys = [{}]
    order = np.argsort(ids, kind="stable")
    starts = np.searchsorted(ids[order], np.arange(len(keys) + 1))
    rows = []
    for position, key in enumerate(keys):
        index = order[starts[position] : starts[position + 1]]
        expected = float(chance[index].mean())
        actual = float(won[index].mean())
        above = np.bincount(
            week[index], weights=won[index] - chance[index], minlength=len(weeks)
        )
        below = np.bincount(week[index], minlength=len(weeks)).astype("float64")
        low, high = cluster_bootstrap(above, below, n_resamples=n_resamples, seed=seed)
        gap = actual - expected
        row: dict[str, object] = {
            **key,
            "n": len(index),
            "expected": expected,
            "actual": actual,
            "gap": gap,
            "gap_low": low,
            "gap_high": high,
            "reading": TOO_FEW if len(index) < min_n else _reading(gap, low, high),
        }
        if margin is not None:
            mean_refund = float(refund[index].mean())
            base = 1.0 - mean_refund + margin
            row["refund"] = mean_refund
            row["limit_now"] = base / expected if expected > 0.0 else float("nan")
            row["limit_true"] = base / actual if actual > 0.0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------- #
# The board the market implies, match by match
# --------------------------------------------------------------------------- #
def estimate_rho(rates: pd.DataFrame, results: pd.DataFrame) -> float:
    """Dixon-Coles ``rho`` that best explains the scores, given each match's rates.

    Args:
        rates: ``lam_home`` and ``lam_away`` indexed by ``match_id``.
        results: ``match_id``, ``home_goals`` and ``away_goals``, one row a match.

    Returns:
        The maximum-likelihood ``rho`` (:func:`src.evaluate.fit_rho`), or
        :data:`START_RHO` when fewer than :data:`MIN_RHO_MATCHES` matches have both
        rates and a score.

    Raises:
        ValueError: If ``results`` repeats a match.
    """
    _require(results, ("match_id", "home_goals", "away_goals"), "results")
    if results["match_id"].duplicated().any():
        raise ValueError("results repeats a match")
    goals = results.set_index("match_id")[["home_goals", "away_goals"]]
    joined = rates[["lam_home", "lam_away"]].join(goals, how="inner").dropna()
    if len(joined) < MIN_RHO_MATCHES:
        logger.warning(
            "Only %d matches have rates and a score: rho stays at %.2f",
            len(joined),
            START_RHO,
        )
        return START_RHO
    return fit_rho(
        joined["home_goals"].to_numpy(dtype="float64"),
        joined["away_goals"].to_numpy(dtype="float64"),
        joined["lam_home"].to_numpy(dtype="float64"),
        joined["lam_away"].to_numpy(dtype="float64"),
    )


def anchor_history(
    enriched: pd.DataFrame,
    *,
    book: str = DEFAULT_BOOK,
    snapshot: str = DEFAULT_SNAPSHOT,
    method: str = DEFAULT_METHOD,
    rho: float | None = None,
    max_error: float = DEFAULT_MAX_ERROR,
    max_goals: int = DEFAULT_MAX_GOALS,
) -> tuple[Anchor, float]:
    """The goal rates one bookmaker's historical prices imply, for every match.

    Args:
        enriched: The match table with ``match_id``, the scores and the wide odds
            columns.
        book: Whose prices to read, one of :data:`src.odds_history.BOOKS`.
        snapshot: ``"early"`` or ``"close"``.
        method: How the margin is taken out.
        rho: The Dixon-Coles ``rho`` to keep fixed. ``None`` fits it: the first pass
            anchors at :data:`START_RHO`, ``rho`` is then fitted to the scores
            those rates leave, and the matches are anchored again.
        max_error: Largest probability gap a fit may leave (see
            :func:`src.implied.anchor_to_book`).
        max_goals: Size of the score grid.

    Returns:
        ``(anchor, rho)``: the anchored rates and the ``rho`` they were fitted with.

    Raises:
        ValueError: If columns are missing, a match is repeated, the book has no
            complete 1X2 and over/under 2.5 quote at that snapshot, or no match
            can be fitted.
    """
    _require(enriched, ENRICHED_REQUIRED, "the match table")
    if enriched["match_id"].duplicated().any():
        raise ValueError("the match table repeats a match")
    odds = odds_long(enriched, snapshot, (book,))
    if odds.empty:
        raise ValueError(
            f"no match has a complete {snapshot} 1X2 and over/under 2.5 quote from "
            f"{book!r}; try another --book or --snapshot"
        )
    settings: dict[str, Any] = {
        "method": method,
        "max_error": max_error,
        "max_goals": max_goals,
        "otherwise": "left out of the audit",
    }
    start = None
    fixed = rho
    if fixed is None:
        first = anchor_to_book(odds, book, START_RHO, **settings)
        fixed = estimate_rho(
            first.rates, enriched[["match_id", "home_goals", "away_goals"]]
        )
        start = first.rates
    anchor = anchor_to_book(odds, book, fixed, start=start, **settings)
    if anchor.rates.empty:
        raise ValueError(
            f"the {book!r} prices could not be fitted for any match; "
            "check the odds with python -m src.odds_history"
        )
    return anchor, float(fixed)


# --------------------------------------------------------------------------- #
# Replaying the sheet on past matches
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Replay:
    """The sheet's record over past matches.

    Attributes:
        board: One row per settled selection of every replayed match: ``season``,
            ``week`` (the Friday of its weekly coupon), ``sel`` (position in
            ``catalog``), ``p`` (its chance on the market-anchored board), ``push``
            (the chance its stake is refunded) and ``won``.
        picks: The picks the sheet's rules choose, settled (:data:`PICK_COLUMNS`).
            ``variant`` is ``"market"`` (the market's chance alone must reach the
            minimum) or ``"sheet"`` (the model's must as well, the live default);
            ``model_chance`` is the model's chance where there is a model view.
        opinions: Squared errors of the market's, the model's and the sheet's chances
            summed per week and family (:data:`OPINION_COLUMNS`); the model and
            sheet columns are differences from the market's.
        seasons: Per season: ``matches`` in the table, ``anchored`` (priced from the
            book), ``modelled`` (also with a model view), and the picks of each
            variant.
        catalog: Every selection of the market catalog, ``sel`` being its row.
    """

    board: pd.DataFrame
    picks: pd.DataFrame
    opinions: pd.DataFrame
    seasons: pd.DataFrame
    catalog: pd.DataFrame


def _outcomes(
    table: pd.DataFrame, results: pd.DataFrame
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """``settled``, ``won`` and ``push`` of each row, by the rules that priced it."""
    done = settle(
        table[["match_id", "market_id", "selection"]].assign(odds=2.0), results
    )
    return (
        done["settled"].to_numpy(dtype=bool),
        done["won"].to_numpy(dtype=bool),
        done["push"].to_numpy(dtype=bool),
    )


def _pick_rows(
    chosen: pd.DataFrame,
    results: pd.DataFrame,
    *,
    variant: str,
    season: int,
    week_of: pd.Series,
    model_view: pd.DataFrame | None,
) -> pd.DataFrame:
    """The settled picks among the flagged rows of :func:`src.picks.choose_picks`."""
    picked = chosen[chosen["picked"]]
    rows = picked[
        [
            "match_id",
            "market_id",
            "selection",
            "family",
            "aspect",
            "probability",
            "push_probability",
            "limit_odds",
            "pick_rank",
            "p_market",
        ]
    ].copy()
    if variant == "sheet":
        rows["p_model"] = picked["p_model"].to_numpy(dtype="float64")
        rows["model_chance"] = rows["p_model"]
    else:
        rows["p_model"] = np.nan
        rows["model_chance"] = np.nan
        if model_view is not None:
            rows["model_chance"] = (
                rows[["match_id", "market_id", "selection"]]
                .merge(model_view, on=KEY, how="left")["p_model"]
                .to_numpy(dtype="float64")
            )
    rows["season"] = season
    rows["week"] = rows["match_id"].map(week_of)
    rows["variant"] = variant
    settled, won, push = _outcomes(rows, results)
    rows["won"] = won
    rows["push"] = push
    return rows.loc[settled, list(PICK_COLUMNS)].reset_index(drop=True)


def _opinion_rows(
    table: pd.DataFrame, results: pd.DataFrame, week_of: pd.Series
) -> pd.DataFrame:
    """Squared errors of the three views, summed per week and family."""
    settled, won, _ = _outcomes(table, results)
    hit = won.astype("float64")
    market = table["p_market"].to_numpy(dtype="float64")
    model = table["p_model"].to_numpy(dtype="float64")
    sheet = table["probability"].to_numpy(dtype="float64")
    keep = settled & np.isfinite(market) & np.isfinite(model)
    base = (market - hit) ** 2
    frame = pd.DataFrame(
        {
            "week": table["match_id"].map(week_of).to_numpy(),
            "family": table["family"].to_numpy(),
            "sse_market": base,
            "d_model": (model - hit) ** 2 - base,
            "d_sheet": (sheet - hit) ** 2 - base,
        }
    )[keep]
    return (
        frame.groupby(["week", "family"], sort=True)
        .agg(
            n=("sse_market", "size"),
            sse_market=("sse_market", "sum"),
            d_model=("d_model", "sum"),
            d_sheet=("d_sheet", "sum"),
        )
        .reset_index()[list(OPINION_COLUMNS)]
    )


def _replay_season(
    season: int,
    block: pd.DataFrame,
    anchor: Anchor,
    rho: float,
    results: pd.DataFrame,
    position: pd.MultiIndex,
    model: pd.DataFrame | None,
    weight: float,
    config: PickConfig,
    max_goals: int,
) -> tuple[pd.DataFrame, list[pd.DataFrame], pd.DataFrame, dict[str, object]]:
    """Replay one season: its board, its picks, its opinions and a summary row."""
    ids = block["match_id"].to_numpy()
    week_of = pd.Series(block["week"].to_numpy(), index=ids)
    rates = anchor.rates.loc[ids]
    table = selection_table(
        pd.DataFrame(
            {
                "match_id": ids,
                "lam_home": rates["lam_home"].to_numpy(),
                "lam_away": rates["lam_away"].to_numpy(),
            }
        ),
        rho,
        anchor=Anchor(anchor.book, rates, anchor.targets.loc[ids], ()),
        weight=0.0,
        max_goals=max_goals,
    )
    settled, won, _ = _outcomes(table, results)
    sel = position.get_indexer(
        pd.MultiIndex.from_frame(table[["market_id", "selection"]])
    )
    if (sel < 0).any():
        raise ValueError("a selection of the table is not in the market catalog")
    board = pd.DataFrame(
        {
            "season": np.full(int(settled.sum()), season, dtype="int16"),
            "week": table["match_id"].map(week_of).to_numpy()[settled],
            "sel": sel[settled].astype("int16"),
            "p": table["probability"].to_numpy(dtype="float64")[settled],
            "push": table["push_probability"].to_numpy(dtype="float64")[settled],
            "won": won[settled],
        }
    )[list(BOARD_COLUMNS)]

    modelled = (
        np.isin(ids, model.index)
        if model is not None
        else np.zeros(len(ids), dtype=bool)
    )
    model_table = None
    if model is not None and modelled.any():
        have = ids[modelled]
        model_table = selection_table(
            pd.DataFrame(
                {
                    "match_id": have,
                    "lam_home": model.loc[have, "lam_home"].to_numpy(),
                    "lam_away": model.loc[have, "lam_away"].to_numpy(),
                }
            ),
            rho,
            anchor=Anchor(anchor.book, rates.loc[have], anchor.targets.loc[have], ()),
            weight=weight,
            max_goals=max_goals,
        )
    model_view = None if model_table is None else model_table[[*KEY, "p_model"]]
    chosen = choose_picks(table, replace(config, require_both=False))
    pieces = [
        _pick_rows(
            chosen,
            results,
            variant="market",
            season=season,
            week_of=week_of,
            model_view=model_view,
        )
    ]
    opinions = pd.DataFrame(columns=list(OPINION_COLUMNS))
    if model_table is not None:
        sheet = choose_picks(model_table, replace(config, require_both=True))
        pieces.append(
            _pick_rows(
                sheet,
                results,
                variant="sheet",
                season=season,
                week_of=week_of,
                model_view=None,
            )
        )
        opinions = _opinion_rows(model_table, results, week_of)
    row: dict[str, object] = {
        "season": season,
        "anchored": len(ids),
        "modelled": int(modelled.sum()),
        "market_picks": len(pieces[0]),
        "sheet_picks": len(pieces[1]) if len(pieces) > 1 else 0,
    }
    return board, pieces, opinions, row


def _stack(frames: list[pd.DataFrame], columns: Sequence[str]) -> pd.DataFrame:
    """The frames one under the other; an empty table with the columns if none."""
    if not frames:
        return pd.DataFrame(columns=list(columns))
    return pd.concat(frames, ignore_index=True)


def replay_history(
    enriched: pd.DataFrame,
    anchor: Anchor,
    rho: float,
    *,
    model: pd.DataFrame | None = None,
    weight: float = 0.0,
    config: PickConfig | None = None,
    first_season: int | None = None,
    max_goals: int = DEFAULT_MAX_GOALS,
) -> Replay:
    """Run the pick sheet on every anchored match of the past and settle it.

    Each season is priced from its own anchored rates only; nothing in a match's
    chances comes from its result. The picks are chosen with
    :func:`src.picks.choose_picks`, the code of the live sheet, once with the
    market's chance alone (``variant="market"``) and, where the model has a view of
    the match, once with the live default of asking both views (``"sheet"``).

    Args:
        enriched: The match table (``match_id``, ``season``, ``date``, the scores).
        anchor: From :func:`anchor_history`.
        rho: The Dixon-Coles ``rho`` of the boards.
        model: Optional goal rates of the model, ``match_id``, ``lam_home`` and
            ``lam_away`` (see :func:`walk_forward_rates`), for the matches it has
            a view of.
        weight: Share of the sheet's chance taken from the model.
        config: The sheet's rules; defaults to :class:`src.picks.PickConfig`.
        first_season: First season to replay; ``None`` takes every season.
        max_goals: Size of the score grid.

    Returns:
        A :class:`Replay`.

    Raises:
        ValueError: If columns are missing, a match is repeated, or no anchored
            match with a date and a season is left to replay.
    """
    config = config or PickConfig()
    _require(enriched, ENRICHED_REQUIRED, "the match table")
    if enriched["match_id"].duplicated().any():
        raise ValueError("the match table repeats a match")
    results = enriched[["match_id", "home_goals", "away_goals"]]
    catalog = market_set(max_goals).catalog.reset_index(drop=True)
    position = pd.MultiIndex.from_frame(catalog[["market_id", "selection"]])
    table = enriched[enriched["match_id"].isin(anchor.rates.index)].copy()
    table["date"] = pd.to_datetime(table["date"])
    dated = table["date"].notna() & table["season"].notna()
    if not dated.all():
        logger.warning(
            "%d matches have no date or season and are left out", int((~dated).sum())
        )
        table = table[dated]
    if first_season is not None:
        table = table[table["season"] >= first_season]
    if table.empty:
        raise ValueError("no anchored match with a date and a season to replay")
    table["week"] = batch_start(table["date"])
    totals = enriched["season"].value_counts()
    model_rates = (
        None if model is None else model.set_index("match_id")[["lam_home", "lam_away"]]
    )
    boards: list[pd.DataFrame] = []
    picks: list[pd.DataFrame] = []
    opinions: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    for season, block in table.groupby("season", sort=True):
        board, pieces, opinion, row = _replay_season(
            int(season),
            block,
            anchor,
            rho,
            results,
            position,
            model_rates,
            weight,
            config,
            max_goals,
        )
        if not board.empty:
            boards.append(board)
        picks.extend(piece for piece in pieces if not piece.empty)
        if not opinion.empty:
            opinions.append(opinion)
        rows.append({**row, "matches": int(totals.get(season, 0))})
        logger.info(
            "Season %d: %d matches replayed, %d market picks, %d sheet picks",
            season,
            row["anchored"],
            row["market_picks"],
            row["sheet_picks"],
        )
    seasons = pd.DataFrame(rows)[
        ["season", "matches", "anchored", "modelled", "market_picks", "sheet_picks"]
    ]
    return Replay(
        board=_stack(boards, BOARD_COLUMNS),
        picks=_stack(picks, PICK_COLUMNS),
        opinions=_stack(opinions, OPINION_COLUMNS),
        seasons=seasons,
        catalog=catalog,
    )


# --------------------------------------------------------------------------- #
# Real prices and the model's second opinion
# --------------------------------------------------------------------------- #
def _roi_interval(
    profit: NDArray[np.float64],
    week: NDArray[np.intp],
    n_weeks: int,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """95% interval of the profit per unit staked, resampling whole weeks."""
    above = np.bincount(week, weights=profit, minlength=n_weeks)
    below = np.bincount(week, minlength=n_weeks).astype("float64")
    return cluster_bootstrap(above, below, n_resamples=n_resamples, seed=seed)


def price_check(
    picks: pd.DataFrame,
    enriched: pd.DataFrame,
    bet_at: Sequence[str] = DEFAULT_BET_AT,
    snapshot: str = DEFAULT_SNAPSHOT,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> pd.DataFrame:
    """How the picks would have done at real prices, where history has them.

    Only 1X2 and over/under 2.5 have historical prices. For those picks the best
    price among ``bet_at`` is compared with the pick's limit, and one unit staked
    on each is settled.

    Args:
        picks: From :func:`replay_history`.
        enriched: The match table with the wide odds columns.
        bet_at: Bookmakers to take the price from (codes of
            :data:`src.odds_history.BOOKS`); the best of them counts.
        snapshot: ``"early"`` or ``"close"``.
        n_resamples: Bootstrap resamples for the intervals.
        seed: Seed of the resampling.

    Returns:
        One row per variant and priced market (:data:`PRICE_COLUMNS`): ``picks``
        (in that market), ``priced`` (with a real price), their mean chance
        (``expected``) and hit rate (``actual``), ``mean_edge`` (what a unit
        staked is worth at the real price if the board is right), flat ``roi``
        with its 95% interval over weeks, and the same for the ``at_limit`` picks
        whose price reached the limit (``at_limit`` is their number).
    """
    _require(picks, PICK_COLUMNS, "the picks")
    prices = odds_long(enriched, snapshot, tuple(bet_at))
    columns = list(PRICE_COLUMNS)
    if prices.empty or picks.empty:
        return pd.DataFrame(columns=columns)
    best = prices.sort_values("odds", ascending=False, kind="stable").drop_duplicates(
        KEY
    )[[*KEY, "odds"]]
    week, weeks = pd.factorize(picks["week"], sort=True)
    labelled = picks.assign(_week=week)
    rows = []
    for (variant, market_id), group in labelled.groupby(
        ["variant", "market_id"], sort=True
    ):
        if market_id not in MARKETS:
            continue
        priced = group.merge(best, on=KEY, how="inner")
        if priced.empty:
            continue
        odds = priced["odds"].to_numpy(dtype="float64")
        won = priced["won"].to_numpy(dtype=bool)
        refunded = priced["push"].to_numpy(dtype=bool)
        profit = np.where(won, odds - 1.0, np.where(refunded, 0.0, -1.0))
        chance = priced["probability"].to_numpy(dtype="float64")
        refund = priced["push_probability"].to_numpy(dtype="float64")
        reaches = odds >= priced["limit_odds"].to_numpy(dtype="float64")
        index = priced["_week"].to_numpy(dtype=np.intp)
        low, high = _roi_interval(profit, index, len(weeks), n_resamples, seed)
        row: dict[str, object] = {
            "variant": variant,
            "market_id": market_id,
            "picks": len(group),
            "priced": len(priced),
            "expected": float(chance.mean()),
            "actual": float(won.mean()),
            "mean_edge": float((odds * chance - (1.0 - refund)).mean()),
            "roi": float(profit.mean()),
            "roi_low": low,
            "roi_high": high,
            "at_limit": int(reaches.sum()),
            "at_limit_hit": float("nan"),
            "at_limit_roi": float("nan"),
            "at_limit_roi_low": float("nan"),
            "at_limit_roi_high": float("nan"),
        }
        if reaches.any():
            kept = _roi_interval(
                profit[reaches], index[reaches], len(weeks), n_resamples, seed
            )
            row["at_limit_hit"] = float(won[reaches].mean())
            row["at_limit_roi"] = float(profit[reaches].mean())
            row["at_limit_roi_low"], row["at_limit_roi_high"] = kept
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def opinion_table(
    opinions: pd.DataFrame, *, n_resamples: int = DEFAULT_RESAMPLES, seed: int = 0
) -> pd.DataFrame:
    """Brier score of the market's board and of the model's, family by family.

    The Brier score is the mean squared gap between a chance and what happened
    (1 if the selection won, else 0); lower is better. The model's board comes from
    walk-forward predictions, the market's from the book's prices.

    Args:
        opinions: ``Replay.opinions``.
        n_resamples: Bootstrap resamples.
        seed: Seed of the resampling.

    Returns:
        One row per family, and a final ``all`` row: ``family``, ``n``,
        ``brier_market``, ``brier_model``, ``diff`` (model minus market, negative
        when the model is better) with its 95% interval over weeks
        (``diff_low``, ``diff_high``) and ``better`` (``model``, ``market`` or
        ``no clear difference``).
    """
    columns = [
        "family",
        "n",
        "brier_market",
        "brier_model",
        "diff",
        "diff_low",
        "diff_high",
        "better",
    ]
    if opinions.empty:
        return pd.DataFrame(columns=columns)
    weeks = pd.Index(sorted(opinions["week"].unique()))
    pooled = opinions.assign(family="all")
    rows = []
    for family, group in (
        *opinions.groupby("family", sort=True),
        ("all", pooled),
    ):
        per_week = group.groupby("week", sort=True)[
            ["n", "sse_market", "d_model"]
        ].sum()
        per_week = per_week.reindex(weeks, fill_value=0.0)
        n = float(per_week["n"].sum())
        low, high = cluster_bootstrap(
            per_week["d_model"].to_numpy(dtype="float64"),
            per_week["n"].to_numpy(dtype="float64"),
            n_resamples=n_resamples,
            seed=seed,
        )
        diff = float(per_week["d_model"].sum() / n)
        market = float(per_week["sse_market"].sum() / n)
        if high < 0.0:
            better = "model"
        elif low > 0.0:
            better = "market"
        else:
            better = "no clear difference"
        rows.append(
            {
                "family": family,
                "n": int(n),
                "brier_market": market,
                "brier_model": market + diff,
                "diff": diff,
                "diff_low": low,
                "diff_high": high,
                "better": better,
            }
        )
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------- #
# The whole audit
# --------------------------------------------------------------------------- #
#: What each family of market is, for the tables.
FAMILY_NAMES: Final[dict[str, str]] = {
    "1X2": "match result",
    "1X2_BTTS": "result and both teams score",
    "1X2_OU": "result and over/under",
    "AH": "Asian handicap",
    "BTTS": "both teams to score",
    "BTTS_OU": "both teams score and over/under",
    "CS": "correct score",
    "DC": "double chance",
    "DC_BTTS": "double chance and both teams score",
    "DC_OU": "double chance and over/under",
    "DNB": "draw no bet",
    "EH": "European handicap",
    "GB": "goal brackets",
    "OE": "odd or even goals",
    "OU": "over/under goals",
    "TG": "exact goals",
    "TS": "team to score",
    "TT_AWAY": "away team goals over/under",
    "TT_HOME": "home team goals over/under",
    "WM": "winning margin",
    "WTN": "win to nil",
}


@dataclass(frozen=True)
class Thermometer:
    """The finished audit.

    Attributes:
        book: Bookmaker whose prices anchored the board.
        snapshot: ``"early"`` or ``"close"``.
        bet_at: Bookmakers whose prices the real-price check used.
        rho: Dixon-Coles ``rho`` of the boards.
        weight: Share of the sheet's chance taken from the model.
        config: The sheet's rules.
        seasons: :attr:`Replay.seasons`.
        summary: One row per scope (``scope``, then the columns of
            :func:`gap_table` with the limit columns).
        bands: The board by chance band (``label`` names the band).
        families: The board's pick zone (chance at the sheet's minimum and up) by
            family of market.
        selections: The same by single selection, for groups of at least
            ``min_group`` (``market_id``, ``selection``, ``family``, ``label``).
        pick_bands: The replayed picks by variant and chance band.
        pick_families: The replayed picks by variant and family.
        pick_seasons: The replayed picks by variant and season.
        second_opinion: Market picks of the matches the model also viewed, split by
            whether the model's own chance reaches the minimum.
        opinions: :func:`opinion_table`.
        prices: :func:`price_check`.
        picks: :attr:`Replay.picks`.
        stretch: The stretch test, or ``None`` without predictions.
        notes: Anything the audit could not do, in words.
        min_group: Fewest selections a group needs to be read (smaller ones read
            ``too few``) and a single selection needs to be listed.
    """

    book: str
    snapshot: str
    bet_at: tuple[str, ...]
    rho: float
    weight: float
    config: PickConfig
    seasons: pd.DataFrame
    summary: pd.DataFrame
    bands: pd.DataFrame
    families: pd.DataFrame
    selections: pd.DataFrame
    pick_bands: pd.DataFrame
    pick_families: pd.DataFrame
    pick_seasons: pd.DataFrame
    second_opinion: pd.DataFrame
    opinions: pd.DataFrame
    prices: pd.DataFrame
    picks: pd.DataFrame
    stretch: StretchResult | None
    notes: tuple[str, ...] = ()
    min_group: int = MIN_GROUP


def _with_labels(
    table: pd.DataFrame, column: str, labels: Sequence[str]
) -> pd.DataFrame:
    """Replace the integer key ``column`` of a gap table by the text it stands for."""
    return table.assign(**{column: [labels[int(code)] for code in table[column]]})


def _scopes(
    zone: pd.DataFrame, picks: pd.DataFrame, config: PickConfig, seeds: dict[str, Any]
) -> pd.DataFrame:
    """One row of :func:`gap_table` per scope the verdict talks about."""
    market = picks[picks["variant"] == "market"]
    candidates = (
        (f"board, chance {config.min_probability:.0%} and up (every selection)", zone),
        ("market picks, all seasons", market),
        (
            "market picks, matches with a model view",
            market[market["model_chance"].notna()],
        ),
        ("sheet picks (market and model agree)", picks[picks["variant"] == "sheet"]),
    )
    pieces = [
        gap_table(frame, margin=config.margin, **seeds).assign(scope=scope)
        for scope, frame in candidates
        if not frame.empty
    ]
    columns = ["scope", *GAP_COLUMNS, *LIMIT_COLUMNS]
    if not pieces:
        return pd.DataFrame(columns=columns)
    return pd.concat(pieces, ignore_index=True)[columns]


def run_thermometer(
    enriched: pd.DataFrame,
    oof: pd.DataFrame | None = None,
    *,
    book: str = DEFAULT_BOOK,
    snapshot: str = DEFAULT_SNAPSHOT,
    bet_at: Sequence[str] = DEFAULT_BET_AT,
    method: str = DEFAULT_METHOD,
    rho: float | None = None,
    weight: float = 0.0,
    config: PickConfig | None = None,
    first_season: int | None = None,
    model_first_season: int = FIRST_SEASON,
    min_calibration_matches: int = MIN_CALIBRATION_MATCHES,
    test_from_season: int = DEFAULT_TEST_FROM_SEASON,
    max_error: float = DEFAULT_MAX_ERROR,
    max_goals: int = DEFAULT_MAX_GOALS,
    min_group: int = MIN_GROUP,
    stretch: bool = True,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> Thermometer:
    """Replay the pick sheet on past matches and keep its record.

    Args:
        enriched: The enriched match table (see :func:`anchor_history`).
        oof: Walk-forward xG predictions (``python -m src.train``); without them the
            model parts (second opinion, stretch test) are left out.
        book: Bookmaker whose prices anchor the board.
        snapshot: ``"early"`` or ``"close"``.
        bet_at: Bookmakers for the real-price check.
        method: How the margin is taken out of the prices.
        rho: Fixed Dixon-Coles ``rho``; ``None`` fits it from the history.
        weight: Share of the sheet's chance taken from the model (``blend.json``).
        config: The sheet's rules; defaults to :class:`src.picks.PickConfig`.
        first_season: First season to replay; ``None`` takes every season.
        model_first_season: First season the model's walk-forward view starts at.
        min_calibration_matches: Fewest earlier matches a calibration may use.
        test_from_season: First season of the stretch test's test slice.
        max_error: Largest probability gap an anchored fit may leave.
        max_goals: Size of the score grid.
        min_group: Fewest selections a group needs to be read at all (smaller ones
            read ``too few``) and a single selection needs to be listed.
        stretch: Run the stretch test (needs ``oof``).
        n_resamples: Bootstrap resamples for every interval.
        seed: Seed of the resampling.

    Returns:
        A :class:`Thermometer`.

    Raises:
        ValueError: For unusable inputs, including a book with no complete quote.
    """
    config = config or PickConfig()
    seeds: dict[str, Any] = {"n_resamples": n_resamples, "seed": seed}
    notes: list[str] = []
    anchor, fitted_rho = anchor_history(
        enriched,
        book=book,
        snapshot=snapshot,
        method=method,
        rho=rho,
        max_error=max_error,
        max_goals=max_goals,
    )
    notes.extend(anchor.notes)
    results = enriched[["match_id", "home_goals", "away_goals"]]
    model = None
    if oof is not None:
        try:
            rates, _ = walk_forward_rates(
                oof,
                results,
                first_season=model_first_season,
                min_calibration_matches=min_calibration_matches,
            )
            model = rates[["match_id", "lam_home", "lam_away"]]
        except ValueError as exc:
            notes.append(f"The model's view is left out: {exc}")
            logger.warning("The model's view is left out: %s", exc)
    replay = replay_history(
        enriched,
        anchor,
        fitted_rho,
        model=model,
        weight=weight,
        config=config,
        first_season=first_season,
        max_goals=max_goals,
    )

    catalog = replay.catalog
    codes, names = pd.factorize(catalog["family"])
    family_of = np.asarray(codes)
    labels = [str(name) for name in names]
    board = replay.board.assign(
        band=band_index(replay.board["p"]),
        fam=family_of[replay.board["sel"].to_numpy(dtype=np.intp)],
    )
    zone = board[board["p"] >= config.min_probability]
    bands = gap_table(board, ["band"], min_n=min_group, **seeds)
    bands.insert(1, "label", [band_label(int(index)) for index in bands["band"]])
    families = _with_labels(
        gap_table(zone, ["fam"], margin=config.margin, min_n=min_group, **seeds),
        "fam",
        labels,
    ).rename(columns={"fam": "family"})
    selections = gap_table(zone, ["sel"], margin=config.margin, **seeds)
    selections = selections[selections["n"] >= min_group].reset_index(drop=True)
    places = selections["sel"].to_numpy(dtype=np.intp)
    chosen = catalog.iloc[places]
    selections = selections.assign(
        market_id=chosen["market_id"].to_numpy(),
        selection=chosen["selection"].to_numpy(),
        family=chosen["family"].to_numpy(),
        label=[
            describe_selection(market_id, selection, "Home", "Away")
            for market_id, selection in zip(chosen["market_id"], chosen["selection"])
        ],
    ).drop(columns="sel")

    picks = replay.picks
    view = picks.assign(
        p=picks["probability"],
        push=picks["push_probability"],
        band=band_index(picks["probability"]),
    )
    market_view = view[(view["variant"] == "market") & view["model_chance"].notna()]
    agree = np.where(
        market_view["model_chance"] >= config.min_probability,
        "model agrees",
        "model disagrees",
    )
    second_opinion = gap_table(
        market_view.assign(agree=agree),
        ["agree"],
        margin=config.margin,
        min_n=min_group,
        **seeds,
    )
    result = Thermometer(
        book=book,
        snapshot=snapshot,
        bet_at=tuple(bet_at),
        rho=fitted_rho,
        weight=weight,
        config=config,
        seasons=replay.seasons,
        summary=_scopes(zone, view, config, seeds),
        bands=bands,
        families=families,
        selections=selections,
        pick_bands=gap_table(
            view, ["variant", "band"], margin=config.margin, min_n=min_group, **seeds
        ),
        pick_families=gap_table(
            view,
            ["variant", "family"],
            margin=config.margin,
            min_n=min_group,
            **seeds,
        ),
        pick_seasons=gap_table(
            view,
            ["variant", "season"],
            margin=config.margin,
            min_n=min_group,
            **seeds,
        ),
        second_opinion=second_opinion,
        opinions=opinion_table(replay.opinions, **seeds),
        prices=price_check(picks, enriched, bet_at, snapshot, **seeds),
        picks=picks,
        stretch=None,
        notes=tuple(notes),
        min_group=min_group,
    )
    if stretch and oof is not None and model is not None:
        try:
            result = replace(
                result,
                stretch=stretch_report(
                    oof,
                    enriched,
                    first_season=model_first_season,
                    min_calibration_matches=min_calibration_matches,
                    test_from_season=test_from_season,
                    method=method,
                    max_goals=max_goals,
                    n_resamples=n_resamples,
                    seed=seed,
                ),
            )
        except ValueError as exc:
            logger.warning("The stretch test is left out: %s", exc)
            result = replace(
                result, notes=(*result.notes, f"The stretch test is left out: {exc}")
            )
    return result


# --------------------------------------------------------------------------- #
# Reading the record
# --------------------------------------------------------------------------- #
def _points(value: float) -> str:
    """A probability gap as signed percentage points."""
    return "-" if not np.isfinite(value) else f"{100.0 * value:+.1f}"


def _interval(low: float, high: float) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return "-"
    return f"({100.0 * low:+.1f}, {100.0 * high:+.1f})"


def _family_label(family: str) -> str:
    return f"{family:<9}{FAMILY_NAMES.get(family, '')}".rstrip()


def _gap_lines(
    table: pd.DataFrame, labels: Sequence[str], head: str, *, limits: bool = False
) -> list[str]:
    """A gap table as aligned text; ``labels`` name the rows."""
    width = max([len(head), *(len(label) for label in labels)])
    header = (
        f"  {head:<{width}} {'n':>9} {'expected':>9} {'actual':>8} {'gap':>6}  "
        f"{'95% interval':<16} {'reading':<11}"
    )
    lines = [header + ("  limit now -> true" if limits else "")]
    for label, row in zip(labels, table.itertuples(index=False)):
        text = (
            f"  {label:<{width}} {row.n:>9,} {row.expected:>9.1%} {row.actual:>8.1%} "
            f"{_points(row.gap):>6}  {_interval(row.gap_low, row.gap_high):<16} "
            f"{row.reading:<11}"
        )
        if limits:
            text += f"  {row.limit_now:>5.2f} -> {row.limit_true:<5.2f}"
        lines.append(text.rstrip())
    return lines


def _too_few_note(min_group: int, *tables: pd.DataFrame) -> list[str]:
    """A one-line legend when a table has a row too small to be read."""
    if any((table["reading"] == TOO_FEW).any() for table in tables):
        note = (
            f"  (too few: fewer than {min_group} cases, not enough to read; "
            "the numbers are shown all the same)"
        )
        return [note]
    return []


def _variant_name(variant: str) -> str:
    return "sheet picks" if variant == "sheet" else "market picks"


def _price_lines(prices: pd.DataFrame, bet_at: Sequence[str]) -> list[str]:
    names = " or ".join(bet_at)
    if prices.empty:
        return [f"  No 1X2 or over/under 2.5 pick has a price from {names}."]
    lines = []
    for row in prices.itertuples(index=False):
        lines.append(
            f"  {_variant_name(row.variant)}, {row.market_id}: {row.picks:,} picks, "
            f"{row.priced:,} with a {names} price"
        )
        lines.append(
            f"      every priced pick: won {row.actual:.1%} (the board said "
            f"{row.expected:.1%}); at the real price a unit is worth "
            f"{row.mean_edge:+.1%} if the board is right; flat stakes returned "
            f"{row.roi:+.1%} (95%: {_points(row.roi_low)} to {_points(row.roi_high)})"
        )
        if row.at_limit == 0:
            lines.append("      no price reached the limit")
        else:
            lines.append(
                f"      price at or above the limit: {row.at_limit:,} picks "
                f"({row.at_limit / row.priced:.0%}); won {row.at_limit_hit:.1%}; flat "
                f"stakes returned {row.at_limit_roi:+.1%} (95%: "
                f"{_points(row.at_limit_roi_low)} to {_points(row.at_limit_roi_high)})"
            )
    return lines


def _opinion_lines(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return ["  No match has both a market view and a model view."]
    width = max(len(_family_label(family)) for family in table["family"])
    lines = [
        (
            f"  {'family':<{width}} {'n':>9} {'market':>8} {'model':>8} {'diff':>8}  "
            f"{'95% interval':<22} better"
        )
    ]
    for row in table.itertuples(index=False):
        low, high = row.diff_low * 1000.0, row.diff_high * 1000.0
        lines.append(
            f"  {_family_label(row.family):<{width}} {row.n:>9,} "
            f"{row.brier_market:>8.4f} {row.brier_model:>8.4f} "
            f"{row.diff * 1000.0:>+8.2f}  {f'({low:+.2f}, {high:+.2f})':<22} "
            f"{row.better}"
        )
    return lines


def _season_lines(seasons: pd.DataFrame) -> list[str]:
    lines = [
        (
            f"  {'season':<7} {'matches':>8} {'priced':>8} {'model view':>11} "
            f"{'market picks':>13} {'sheet picks':>12}"
        )
    ]
    for row in seasons.itertuples(index=False):
        lines.append(
            f"  {row.season:<7} {row.matches:>8,} {row.anchored:>8,} "
            f"{row.modelled:>11,} {row.market_picks:>13,} {row.sheet_picks:>12,}"
        )
    return lines


def _off_lines(selections: pd.DataFrame) -> list[str]:
    """The selections whose limits are clearly off, strictest first."""
    lines = []
    for reading, title, ascending in (
        (UNDERRATED, "Reality beats the board (limits too strict):", False),
        (OVERRATED, "Reality falls short of the board (limits too generous):", True),
    ):
        part = selections[selections["reading"] == reading].sort_values(
            "gap", ascending=ascending, kind="stable"
        )
        lines.append(f"  {title}")
        if part.empty:
            lines.append("      none")
            continue
        shown = part.head(SHOWN)
        width = max(len(label) for label in shown["label"])
        for row in shown.itertuples(index=False):
            lines.append(
                f"      {row.label:<{width}} {row.n:>8,}  expected {row.expected:.1%}, "
                f"actual {row.actual:.1%} ({_points(row.gap)} points)  limit "
                f"{row.limit_now:.2f} -> {row.limit_true:.2f}"
            )
        if len(part) > len(shown):
            lines.append(
                f"      ... and {len(part) - len(shown)} more in selections.csv"
            )
    return lines


def format_thermometer(result: Thermometer) -> str:
    """Render the audit as text: every table, then :func:`verdict`."""
    config = result.config
    top = result.seasons
    book = {"avg": "market average", "ps": "Pinnacle", "b365": "bet365"}.get(
        result.book, result.book
    )
    lines = [
        "THERMOMETER: do the chances on the pick sheet come true?",
        (
            f"Replayed {int(top['anchored'].sum()):,} matches, seasons "
            f"{int(top['season'].min())} to {int(top['season'].max())}. Chances come "
            f"from the {result.snapshot} {book} prices (board fitted to 1X2 and "
            f"over/under 2.5), Dixon-Coles rho {result.rho:.3f}."
        ),
        f"Pick rules: chance {config.min_probability:.0%}+, limit {config.min_odds:.2f}+, "
        f"margin {config.margin:.0%}, up to {config.per_match} a match"
        + (", one per aspect" if config.one_per_aspect else "")
        + f". Model weight in the sheet's chance: {result.weight:.2f}.",
        "",
    ]
    lines += _season_lines(top)

    lines += [
        "",
        "1. THE BOARD: every selection of every match, by the chance it was given",
        *_gap_lines(
            result.bands, [str(label) for label in result.bands["label"]], "chance"
        ),
        *_too_few_note(result.min_group, result.bands),
        "",
        f"2. THE PICK ZONE (chance {config.min_probability:.0%} and up), BY KIND OF MARKET",
        *_gap_lines(
            result.families,
            [_family_label(str(family)) for family in result.families["family"]],
            "kind of market",
            limits=True,
        ),
        *_too_few_note(result.min_group, result.families),
        "",
        (
            f"3. SINGLE SELECTIONS WHOSE LIMITS ARE CLEARLY OFF (at least "
            f"{result.min_group} selections in the pick zone, an interval that "
            f"excludes zero and a gap of {MATERIAL_GAP:.0%} or more)"
        ),
        *_off_lines(result.selections),
        "",
        "4. THE PICKS THE SHEET RULES CHOOSE",
        *_gap_lines(
            result.summary,
            [str(scope) for scope in result.summary["scope"]],
            "scope",
            limits=True,
        ),
    ]
    for variant in ("market", "sheet"):
        part = result.pick_bands[result.pick_bands["variant"] == variant]
        if not part.empty:
            lines += [
                "",
                f"  {_variant_name(variant)} by chance band",
                *_gap_lines(part, [band_label(int(b)) for b in part["band"]], "chance"),
            ]
    part = result.pick_seasons[result.pick_seasons["variant"] == "market"]
    if not part.empty:
        lines += [
            "",
            "  market picks by season",
            *_gap_lines(part, [str(int(s)) for s in part["season"]], "season"),
        ]
    part = result.pick_families[result.pick_families["variant"] == "market"]
    if not part.empty:
        lines += [
            "",
            "  market picks by kind of market",
            *_gap_lines(
                part,
                [_family_label(str(f)) for f in part["family"]],
                "kind of market",
                limits=True,
            ),
        ]
    lines += _too_few_note(
        result.min_group, result.pick_bands, result.pick_seasons, result.pick_families
    )

    lines += [
        "",
        (
            f"5. REAL PRICES ({' or '.join(result.bet_at)}, {result.snapshot}; only "
            "1X2 and over/under 2.5 have prices in the history)"
        ),
        *_price_lines(result.prices, result.bet_at),
        "",
        "6. THE MODEL'S SECOND OPINION",
    ]
    if result.second_opinion.empty:
        lines.append("  No model view: run python -m src.train for the predictions.")
    else:
        lines += [
            (
                f"  Market picks of matches the model also viewed, by whether the "
                f"model's own chance reaches {config.min_probability:.0%}"
            ),
            *_gap_lines(
                result.second_opinion,
                [str(a) for a in result.second_opinion["agree"]],
                "model",
            ),
            *_too_few_note(result.min_group, result.second_opinion),
            "",
            (
                "  Brier score by kind of market, on every selection of those "
                "matches (lower is better; diff = model minus market, x1000, "
                "negative = model better)"
            ),
            *_opinion_lines(result.opinions),
        ]
    lines += ["", "7. THE STRETCH TEST"]
    if result.stretch is None:
        lines.append("  Not run (needs the walk-forward predictions).")
    else:
        lines += stretch_lines(result.stretch)
    if result.notes:
        lines += ["", "Notes:", *[f"  - {note}" for note in result.notes]]
    lines += ["", "WHAT THIS MEANS", *[f"  - {line}" for line in verdict(result)]]
    return "\n".join(lines)


def _phrase(reading: str) -> str:
    return {
        ABOUT_RIGHT: "the chances come true",
        UNDERRATED: "reality beats the board, so the limits are too strict",
        OVERRATED: "reality falls short of the board, so the limits are too generous",
    }.get(reading, "too close to call")


def _scope_line(label: str, unit: str, row: pd.Series) -> str:
    return (
        f"{label}: expected {row['expected']:.1%}, actual {row['actual']:.1%} over "
        f"{int(row['n']):,} {unit} ({_points(row['gap'])} points, 95% "
        f"{_interval(row['gap_low'], row['gap_high'])}): {_phrase(str(row['reading']))}."
    )


def _off_summary(selections: pd.DataFrame, reading: str, ascending: bool) -> str:
    part = selections[selections["reading"] == reading].sort_values(
        "gap", ascending=ascending, kind="stable"
    )
    return "; ".join(
        f"{row.label} (expected {row.expected:.0%}, actual {row.actual:.0%})"
        for row in part.head(3).itertuples(index=False)
    )


def _price_verdict(row: Any, bet_at: Sequence[str]) -> str:
    names = " or ".join(bet_at)
    if row.roi_high < 0.0:
        outcome = "lost money"
    elif row.roi_low > 0.0:
        outcome = "made money"
    else:
        outcome = "cannot be told apart from break-even"
    reached = (
        f"{row.at_limit:,} of {row.priced:,}"
        if row.at_limit
        else f"none of {row.priced:,}"
    )
    text = (
        f"At {names} prices, {reached} {row.market_id} {_variant_name(row.variant)} "
        f"reached their limit; flat stakes on all of them {outcome} "
        f"({row.roi:+.1%}, 95% {_points(row.roi_low)} to {_points(row.roi_high)})"
    )
    if row.at_limit:
        text += f"; the ones at or above the limit returned {row.at_limit_roi:+.1%}"
    return text + "."


def verdict(result: Thermometer) -> list[str]:
    """Plain-language reading of the audit."""
    config = result.config
    lines: list[str] = []
    zone = f"{config.min_probability:.0%} and up"
    for _, row in result.summary.iterrows():
        title = str(row["scope"])
        if title.startswith("board"):
            lines.append(
                _scope_line(f"The board's pick zone ({zone})", "selections", row)
            )
        elif title == "market picks, all seasons":
            lines.append(
                _scope_line(
                    "The replayed picks, chosen on the market's chance", "picks", row
                )
            )
        elif title.startswith("sheet picks"):
            lines.append(
                _scope_line(
                    "The picks the live sheet lists (the model must agree too)",
                    "picks",
                    row,
                )
            )
    floor = int(config.min_probability * N_BANDS)
    off = result.bands[
        (result.bands["band"] >= floor)
        & result.bands["reading"].isin([UNDERRATED, OVERRATED])
    ]
    if off.empty:
        lines.append(f"No chance band from {zone} is clearly off.")
    else:
        lines.append(
            "Chance bands that are off: "
            + "; ".join(
                f"{row.label} (expected {row.expected:.1%}, actual {row.actual:.1%}, "
                f"{row.reading})"
                for row in off.itertuples(index=False)
            )
            + "."
        )
    strict = _off_summary(result.selections, UNDERRATED, False)
    generous = _off_summary(result.selections, OVERRATED, True)
    if strict:
        lines.append(f"Limits too strict for: {strict}.")
    if generous:
        lines.append(f"Limits too generous for: {generous}.")
    if strict or generous:
        lines.append(
            f"About {len(result.selections)} selections were tested, so a few look off "
            "by chance alone: act on a pattern (a whole kind of market, or a selection "
            "that is off in every season), not on a single row."
        )
        if off.empty:
            lines.append(
                "The chance bands look right while single selections are off: errors in "
                "opposite directions cancel inside a band, so read the kind-of-market "
                "and single-selection tables, not the bands alone."
            )
    else:
        lines.append("No single selection has limits that are clearly off.")
    market_prices = result.prices[result.prices["variant"] == "market"]
    for row in market_prices.itertuples(index=False):
        lines.append(_price_verdict(row, result.bet_at))
    if not market_prices.empty:
        lines.append(
            "Accuracy is not profit: the bookmaker's margin comes out of likely picks "
            "too, so a pick needs a price at or above its limit to be worth taking."
        )
    second = result.second_opinion.set_index("agree")
    if {"model agrees", "model disagrees"} <= set(second.index):
        yes, no = second.loc["model agrees"], second.loc["model disagrees"]
        if yes["gap_low"] > no["gap_high"]:
            reading = "picks the model also likes do better than the rest"
        elif yes["gap_high"] < no["gap_low"]:
            reading = "picks the model also likes do worse than the rest"
        else:
            reading = "no clear difference, so the model's agreement filters nothing"
        lines.append(
            f"Where the model also says {config.min_probability:.0%}+ the picks won "
            f"{yes['actual']:.1%} (expected {yes['expected']:.1%}); where it did not, "
            f"{no['actual']:.1%} (expected {no['expected']:.1%}): {reading}."
        )
    if not result.opinions.empty:
        families = result.opinions[result.opinions["family"] != "all"]
        overall = result.opinions[result.opinions["family"] == "all"].iloc[0]
        lines.append(
            "Model against market, Brier score over every selection: the model is "
            f"better in {int((families['better'] == 'model').sum())} kinds of market "
            f"and the market in {int((families['better'] == 'market').sum())}; overall: "
            f"{overall['better']}."
        )
    if result.stretch is not None:
        lines += stretch_verdict(result.stretch)
    return lines


def save_thermometer(
    result: Thermometer, directory: Path = RELIABILITY_DIR
) -> list[Path]:
    """Write the report, every table and the replayed picks; return the files."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    report = directory / "report.txt"
    report.write_text(format_thermometer(result) + "\n", encoding="utf-8")
    written.append(report)
    tables: dict[str, pd.DataFrame] = {
        "seasons": result.seasons,
        "summary": result.summary,
        "bands": result.bands,
        "families": result.families,
        "selections": result.selections,
        "pick_bands": result.pick_bands,
        "pick_families": result.pick_families,
        "pick_seasons": result.pick_seasons,
        "second_opinion": result.second_opinion,
        "opinions": result.opinions,
        "prices": result.prices,
    }
    if result.stretch is not None:
        tables["stretch_fits"] = result.stretch.fits
        tables["stretch_table"] = result.stretch.table
        tables["stretch_spread"] = result.stretch.spread
    for name, table in tables.items():
        path = directory / f"{name}.csv"
        table.to_csv(path, index=False)
        written.append(path)
    picks = directory / "picks.parquet"
    result.picks.to_parquet(picks, index=False)
    written.append(picks)
    return written


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    defaults = PickConfig()
    parser = argparse.ArgumentParser(
        description="Replay the pick sheet on past matches and check its chances."
    )
    inputs = parser.add_argument_group("inputs")
    inputs.add_argument("--enriched", type=Path, default=ENRICHED_OUTPUT)
    inputs.add_argument(
        "--oof",
        type=Path,
        default=OOF_OUTPUT,
        help="walk-forward xG predictions (python -m src.train); without them the "
        "model parts are skipped",
    )
    inputs.add_argument("--blend", type=Path, default=BLEND_PATH)
    inputs.add_argument(
        "--weight",
        type=float,
        default=None,
        help="model weight in the sheet's chance (default: the one in blend.json)",
    )
    inputs.add_argument(
        "--market-only", action="store_true", help="skip the model parts"
    )
    prices = parser.add_argument_group("prices")
    prices.add_argument(
        "--book",
        choices=FAIR_BOOKS,
        default=DEFAULT_BOOK,
        help="whose prices anchor the board (default: %(default)s)",
    )
    prices.add_argument("--snapshot", choices=SNAPSHOTS, default=DEFAULT_SNAPSHOT)
    prices.add_argument(
        "--bet-at",
        nargs="+",
        choices=BOOKS,
        default=list(DEFAULT_BET_AT),
        help="bookmakers for the real-price check (the best of them counts)",
    )
    prices.add_argument("--demargin", choices=METHODS, default=DEFAULT_METHOD)
    prices.add_argument(
        "--rho", type=float, default=None, help="fix rho (default: fit it)"
    )
    rules = parser.add_argument_group("the sheet's rules")
    rules.add_argument(
        "--min-probability", type=float, default=defaults.min_probability
    )
    rules.add_argument("--min-odds", type=float, default=defaults.min_odds)
    rules.add_argument("--margin", type=float, default=defaults.margin)
    rules.add_argument("--per-match", type=int, default=defaults.per_match)
    audit = parser.add_argument_group("the audit")
    audit.add_argument(
        "--first-season", type=int, default=None, help="first season to replay"
    )
    audit.add_argument("--model-first-season", type=int, default=FIRST_SEASON)
    audit.add_argument("--test-from-season", type=int, default=DEFAULT_TEST_FROM_SEASON)
    audit.add_argument(
        "--min-group",
        type=int,
        default=MIN_GROUP,
        help="fewest selections a group needs to be read (and a single selection "
        "to be listed); default: %(default)s",
    )
    audit.add_argument(
        "--no-stretch", action="store_true", help="skip the stretch test"
    )
    audit.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    audit.add_argument("--seed", type=int, default=0)
    audit.add_argument("--output-dir", type=Path, default=RELIABILITY_DIR)
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be at least 1")
    if args.min_group < 1:
        parser.error("--min-group must be at least 1")
    if args.weight is not None and not 0.0 <= args.weight <= 1.0:
        parser.error("--weight must be between 0 and 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the audit, print and save it, and return the process exit code.

    Returns ``0`` on success and ``1`` when an input is missing or unusable.
    """
    args = _parse_args(argv)
    log = setup_logging("reliability")
    if not args.enriched.exists():
        log.error("Not found: %s; run python -m src.enrich first", args.enriched)
        return 1
    oof = None
    if not args.market_only:
        if args.oof.exists():
            oof = pd.read_parquet(args.oof)
        else:
            log.warning(
                "Not found: %s; the model parts are skipped (run python -m src.train)",
                args.oof,
            )
    try:
        weight, source = (
            _model_weight(args.weight, args.blend, log)
            if oof is not None
            else (0.0, "")
        )
        if source:
            log.info("Model weight in the sheet's chance: %.2f (%s)", weight, source)
        config = PickConfig(
            min_probability=args.min_probability,
            min_odds=args.min_odds,
            margin=args.margin,
            per_match=args.per_match,
        )
        result = run_thermometer(
            pd.read_parquet(args.enriched),
            oof,
            book=args.book,
            snapshot=args.snapshot,
            bet_at=args.bet_at,
            method=args.demargin,
            rho=args.rho,
            weight=weight,
            config=config,
            first_season=args.first_season,
            model_first_season=args.model_first_season,
            test_from_season=args.test_from_season,
            min_group=args.min_group,
            stretch=not args.no_stretch,
            n_resamples=args.resamples,
            seed=args.seed,
        )
    except (OSError, ValueError, KeyError) as exc:
        log.error("Cannot run the thermometer: %s", exc)
        return 1
    log.info("\n%s", format_thermometer(result))
    for path in save_thermometer(result, args.output_dir):
        log.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
