"""Market-anchored pricing: the goal rates that a bookmaker's prices imply.

Think of the score matrix as a chessboard with two dials, the home and the away
goal rate. Every betting market is a set of squares: "home win" is the squares
below the diagonal, "over 2.5" the squares where the goals add up to three or
more, "both teams to score" the squares away from the edges. The betting market
prices two of these sets very carefully, who wins (1X2) and how many goals there
will be (over/under 2.5), because that is where the money is. For the other fifty
markets the football-data feed has no prices at all.

Anchoring turns the two dials until the board puts the same weight on the
home-win, draw and over-2.5 squares as the market's margin-free prices do. Every
other market is then a different set of squares on that same board, so it is
priced consistently with the market without the market having to quote it. The
model's own board stays available as the second opinion.

The fit is a small least-squares problem per match: two unknowns (the goal rates)
and four probabilities to match (home, draw, away, over 2.5). The Dixon-Coles
``rho`` is not fitted: the model's calibrated value is used, so the draw squares
keep their usual shape. The leftover gap is reported as the fit ``error``, the
largest difference in probability, and a match whose prices the board cannot
reproduce is left unanchored instead of being forced.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares

from src.demargin import DEFAULT_METHOD, check_method, remove_margin
from src.dixon_coles import DEFAULT_MAX_GOALS, FloatArray
from src.evaluate import MAX_RATE, MIN_RATE
from src.markets import fixture_markets, score_matrices

logger = logging.getLogger("src.implied")

#: The markets the fit reads and their selections, in the order they are matched.
ANCHOR_MARKETS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("1X2", ("home", "draw", "away")),
    ("OU:2.5", ("over", "under")),
)
#: What the fit reproduces: the book's fair probability of each of these.
TARGET_COLUMNS: Final[tuple[str, ...]] = ("p_home", "p_draw", "p_away", "p_over")
RATE_COLUMNS: Final[tuple[str, ...]] = ("lam_home", "lam_away")
#: A fit whose largest probability gap is above this is not trusted.
DEFAULT_MAX_ERROR: Final[float] = 0.05
#: Where the search starts when the model's own rates are not given.
START_RATES: Final[tuple[float, float]] = (1.5, 1.2)
OVER_LINE_GOALS: Final[int] = 3  # over 2.5 means three goals or more


@dataclass(frozen=True)
class Anchor:
    """The goal rates that one bookmaker's prices imply, match by match.

    Attributes:
        book: The bookmaker the rates were fitted to (lower case).
        rates: Per match (indexed by ``match_id``): ``lam_home``, ``lam_away``
            and ``error``, the largest gap between the board and the book's fair
            probabilities. Only matches that were fitted well are listed.
        targets: The book's fair view of the same matches (``TARGET_COLUMNS``).
        notes: Matches or prices that could not be used, in words.
    """

    book: str
    rates: pd.DataFrame
    targets: pd.DataFrame
    notes: tuple[str, ...] = ()


def _require(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _empty_targets() -> pd.DataFrame:
    return pd.DataFrame(
        {column: pd.Series(dtype="float64") for column in TARGET_COLUMNS},
        index=pd.Index([], name="match_id", dtype="object"),
    )


def market_targets(
    odds: pd.DataFrame, bookmaker: str, *, method: str = DEFAULT_METHOD
) -> pd.DataFrame:
    """One bookmaker's margin-free view of every match it quotes completely.

    Both markets must be complete for a match to appear: 1X2 with all three
    prices and over/under 2.5 with both, each above 1. The margin is taken out of
    each market separately (see :mod:`src.demargin`).

    Args:
        odds: Prices with ``match_id``, ``bookmaker``, ``market_id``,
            ``selection`` and ``odds``.
        bookmaker: Whose prices to read (case does not matter).
        method: How the margin is removed.

    Returns:
        ``p_home``, ``p_draw``, ``p_away`` and ``p_over``, indexed by ``match_id``
        in the order the matches first appear in ``odds``; empty when the bookmaker
        quotes no complete match.

    Raises:
        ValueError: For an unknown ``method``, missing columns, or a selection the
            bookmaker prices twice for one match.
    """
    check_method(method)
    _require(odds, ("match_id", "bookmaker", "market_id", "selection", "odds"), "odds")
    name = bookmaker.strip().lower()
    book = odds[odds["bookmaker"].astype(str).str.strip().str.lower() == name]
    fair: dict[str, pd.DataFrame] = {}
    for market_id, selections in ANCHOR_MARKETS:
        part = book[book["market_id"] == market_id]
        if part.duplicated(["match_id", "selection"]).any():
            raise ValueError(
                f"{bookmaker} prices a selection of {market_id} more than once "
                "for the same match; keep one"
            )
        wide = (
            part.assign(odds=pd.to_numeric(part["odds"], errors="coerce"))
            .pivot(index="match_id", columns="selection", values="odds")
            .reindex(columns=list(selections))
        )
        fair[market_id] = pd.DataFrame(
            remove_margin(wide.to_numpy(dtype="float64"), method),
            index=wide.index,
            columns=[f"p_{selection}" for selection in selections],
        )
    both = fair["1X2"].join(fair["OU:2.5"][["p_over"]], how="inner").dropna()
    if both.empty:
        return _empty_targets()
    first_seen = {
        match: place for place, match in enumerate(pd.unique(book["match_id"]))
    }
    order = np.argsort([first_seen[match] for match in both.index], kind="stable")
    result = both.iloc[order][list(TARGET_COLUMNS)].copy()
    result.index.name = "match_id"
    return result


def _gap(
    log_rates: NDArray[np.float64],
    target: FloatArray,
    regions: FloatArray,
    rho: float,
    max_goals: int,
) -> FloatArray:
    """Weight the board puts on each region, minus what the market says it should."""
    lam, mu = np.exp(log_rates)
    matrix = score_matrices([lam], [mu], rho, max_goals)[0]
    return np.asarray(regions @ matrix.ravel() - target, dtype="float64")


def fit_rates(
    targets: pd.DataFrame,
    rho: float,
    *,
    start: pd.DataFrame | None = None,
    max_goals: int = DEFAULT_MAX_GOALS,
) -> pd.DataFrame:
    """Goal rates whose Dixon-Coles board best reproduces each match's targets.

    Args:
        targets: ``TARGET_COLUMNS`` per match (see :func:`market_targets`). A row
            with a missing target is not fitted.
        rho: Dixon-Coles dependence parameter, kept fixed.
        start: Optional starting rates per match (``lam_home``, ``lam_away``,
            same index as ``targets``), for example the model's own. They only
            speed the search; the answer does not depend on them.
        max_goals: Size of the score grid.

    Returns:
        ``lam_home``, ``lam_away`` and ``error`` (the largest absolute gap in
        probability) with the index of ``targets``; NaN where nothing was fitted.
        Rates stay within the range every other pricing step uses.

    Raises:
        ValueError: If a target column is missing.
    """
    _require(targets, TARGET_COLUMNS, "targets")
    size = max_goals + 1
    home, away = np.indices((size, size))
    regions = (
        np.stack(
            [
                home > away,
                home == away,
                home < away,
                home + away >= OVER_LINE_GOALS,
            ]
        )
        .reshape(len(TARGET_COLUMNS), -1)
        .astype("float64")
    )
    wanted = targets[list(TARGET_COLUMNS)].to_numpy(dtype="float64")
    guess = np.tile(np.log(START_RATES), (len(wanted), 1))
    if start is not None:
        given = start.reindex(targets.index)[list(RATE_COLUMNS)].to_numpy(
            dtype="float64"
        )
        usable = np.isfinite(given).all(axis=1) & (given > 0.0).all(axis=1)
        guess[usable] = np.log(np.clip(given[usable], MIN_RATE, MAX_RATE))
    low, high = np.log(MIN_RATE), np.log(MAX_RATE)
    rates = np.full((len(wanted), 2), np.nan)
    error = np.full(len(wanted), np.nan)
    for row, target in enumerate(wanted):
        if not np.isfinite(target).all():
            continue
        fit = least_squares(
            _gap,
            guess[row],
            args=(target, regions, rho, max_goals),
            bounds=(low, high),
            diff_step=1e-6,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        )
        rates[row] = np.exp(fit.x)
        error[row] = float(np.abs(fit.fun).max())
    return pd.DataFrame(
        {"lam_home": rates[:, 0], "lam_away": rates[:, 1], "error": error},
        index=targets.index,
    )


def anchor_to_book(
    odds: pd.DataFrame,
    bookmaker: str,
    rho: float,
    *,
    match_ids: Iterable[str] | None = None,
    method: str = DEFAULT_METHOD,
    max_error: float = DEFAULT_MAX_ERROR,
    start: pd.DataFrame | None = None,
    max_goals: int = DEFAULT_MAX_GOALS,
    otherwise: str = "priced by the model alone",
) -> Anchor:
    """Fit the goal rates one bookmaker's 1X2 and over/under 2.5 prices imply.

    Args:
        odds: Prices with ``match_id``, ``bookmaker``, ``market_id``, ``selection``
            and ``odds``.
        bookmaker: The book to anchor to, ideally a sharp or an averaged one.
        rho: Dixon-Coles ``rho`` of the model.
        match_ids: Only these matches (and a note for each one the book cannot
            anchor); ``None`` takes every match the book quotes.
        method: How the margin is removed.
        max_error: Largest gap in probability a fit may leave; a match above it is
            left out rather than forced.
        start: Optional starting rates, see :func:`fit_rates`.
        max_goals: Size of the score grid.
        otherwise: What happens to a match that is left out, in words, for the
            notes (the caller knows: the model's own prices, a book's own prices).

    Returns:
        The :class:`Anchor`. A book with no usable match gives empty tables and a
        note, never an error.

    Raises:
        ValueError: For an unknown ``method``, missing columns, or a bad
            ``max_error``.
    """
    if not 0.0 < max_error < 1.0:
        raise ValueError(f"max_error must be in (0, 1), got {max_error}")
    name = bookmaker.strip().lower()
    targets = market_targets(odds, name, method=method)
    notes: list[str] = []
    wanted = None if match_ids is None else list(dict.fromkeys(match_ids))
    if wanted is not None:
        targets = targets[targets.index.isin(set(wanted))]
    quoted = odds["bookmaker"].astype(str).str.strip().str.lower() == name
    if not quoted.any():
        notes.append(f"Anchor bookmaker '{name}' has no prices")
    elif wanted is not None and len(targets) < len(wanted):
        notes.append(
            f"{len(wanted) - len(targets)} of {len(wanted)} fixtures have no complete "
            f"1X2 and over/under 2.5 prices from {name}: {otherwise}"
        )
    if targets.empty:
        return Anchor(name, _empty_rates(), _empty_targets(), tuple(notes))
    rates = fit_rates(targets, rho, start=start, max_goals=max_goals)
    # NaN never passes, so a fit that did not run is left out as well
    good = (rates["error"] <= max_error).to_numpy()
    if not good.all():
        notes.append(
            f"{int((~good).sum())} fixtures do not fit the {name} prices (a gap above "
            f"{max_error:.0%}): {otherwise}"
        )
    return Anchor(name, rates[good], targets[good], tuple(notes))


def _empty_rates() -> pd.DataFrame:
    return pd.DataFrame(
        {column: pd.Series(dtype="float64") for column in (*RATE_COLUMNS, "error")},
        index=pd.Index([], name="match_id", dtype="object"),
    )


def anchored_table(
    anchor: Anchor, rho: float, max_goals: int = DEFAULT_MAX_GOALS
) -> pd.DataFrame:
    """Every selection of every anchored match, priced on the anchored board.

    Returns:
        ``match_id``, the market catalog columns, ``p_anchor`` (the chance the
        selection wins) and ``push_anchor`` (the chance its stake is refunded).
        Empty, with the same columns, when nothing was anchored.
    """
    if anchor.rates.empty:
        columns = [
            "match_id",
            "market_id",
            "family",
            "label",
            "line",
            "selection",
            "exclusive",
            "p_anchor",
            "push_anchor",
        ]
        return pd.DataFrame({column: pd.Series(dtype="object") for column in columns})
    table = fixture_markets(
        anchor.rates[list(RATE_COLUMNS)],
        rho,
        match_ids=anchor.rates.index,
        max_goals=max_goals,
    )
    return table.rename(
        columns={"probability": "p_anchor", "push_probability": "push_anchor"}
    ).drop(columns="fair_odds")
