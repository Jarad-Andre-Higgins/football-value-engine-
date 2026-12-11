"""The stretch test: does undoing the model's compression give it a say?

The model's forecasts look like a photograph with too little contrast: favourites
are not as strong as the market makes them and underdogs not as weak. On the
pick sheet that shows as the model rating the favourite lower and the underdog
higher than the market does, which is why ``python -m src.blend`` gives it a
blend weight of zero: blended in, a washed-out forecast only pulls the market's
sharper one towards the middle.

Turning up the contrast is one number. The goals a side scores are modelled as
``k * predicted_xg ** s``; ``s`` is the slope of a log-link Poisson regression of
goals on log xG. Above 1 the forecasts are too close together. ``s`` is fitted on
the seasons *before* the one it is applied to, the calibration after it likewise,
so no match is forecast with a number that has seen its own season.

The test then asks the question of :mod:`src.blend` again, for the model as it is
and for the stretched one: fitted on the development seasons, does a blend
``(1 - w) * market + w * model`` beat the *closing* market, the hardest price to
beat, on the test seasons? Both 1X2 and over/under 2.5 are tried. If the stretched
model earns a weight above zero and the gain over the market is clearly positive,
the model knows something the market does not, and the weight in
``models/blend.json`` should not stay at zero. If it does not, the model remains a
second opinion that has to agree with the market.

Limits worth knowing: the closing line is sharper than the early prices a Friday
sheet sees, so a model that fails this test may still disagree usefully with an
early price (the backtest's closing-line value measures that), and the bootstrap
treats matches as independent, which they only roughly are.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from src.backtest import FIRST_SEASON, MIN_CALIBRATION_MATCHES, OOF_REQUIRED
from src.blend import fit_model_weight, match_losses, paired_bootstrap_interval
from src.demargin import DEFAULT_METHOD
from src.dixon_coles import DEFAULT_MAX_GOALS
from src.evaluate import MIN_RATE, fit_calibration
from src.markets import market_set, score_matrices, selection_probabilities
from src.odds_history import FAIR_BOOKS, fair_view

logger = logging.getLogger("src.stretch")

DEFAULT_TEST_FROM_SEASON: Final[int] = 2025
STRETCH_BOUNDS: Final[tuple[float, float]] = (0.25, 4.0)


def _require(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


#: Probabilities each market's stretch test scores, in outcome order.
STRETCH_MARKETS: Final[dict[str, tuple[tuple[str, str, str], ...]]] = {
    "1X2": (
        ("p_home", "1X2", "home"),
        ("p_draw", "1X2", "draw"),
        ("p_away", "1X2", "away"),
    ),
    "OU2.5": (("p_over", "OU:2.5", "over"), ("p_under", "OU:2.5", "under")),
}
OVER_LINE_GOALS: Final[int] = 3  # over 2.5 means three goals or more


# --------------------------------------------------------------------------- #
# The model's rates, without hindsight, plain or stretched
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stretch:
    """How much the model's spread must be stretched to match the goals scored.

    Attributes:
        value: The power ``s`` in ``rate = k * predicted_xg ** s``. Above 1 the
            model's forecasts are too close together (favourites too weak,
            underdogs too strong); 1 is a model with the right spread.
        se: Approximate standard error of ``value``; NaN when the predictions have
            no spread to measure it by.
    """

    value: float
    se: float


def fit_stretch(
    pred_home: ArrayLike,
    pred_away: ArrayLike,
    goals_home: ArrayLike,
    goals_away: ArrayLike,
) -> Stretch:
    """Fit the power ``s`` of ``goals ~ Poisson(k * xG ** s)`` for both sides.

    ``k`` differs per side and is profiled out: for a given ``s`` its best value is
    total goals over total ``xG ** s``. What is left is a concave function of ``s``
    alone (the slope of a log-link Poisson regression of goals on log xG), so the
    bounded search finds its one maximum. Predictions below
    :data:`src.evaluate.MIN_RATE` count as that.

    Args:
        pred_home: Predicted xG of the home side, one entry per match.
        pred_away: Predicted xG of the away side.
        goals_home: Goals the home side scored.
        goals_away: Goals the away side scored.

    Returns:
        The fitted :class:`Stretch`; 1 with no standard error when the predictions
        are all equal.

    Raises:
        ValueError: If there are no matches, the arrays differ in length, or no
            goals were scored.
    """
    sides = []
    for pred, goals in ((pred_home, goals_home), (pred_away, goals_away)):
        xg = np.asarray(pred, dtype="float64")
        scored = np.asarray(goals, dtype="float64")
        if xg.ndim != 1 or len(xg) == 0 or xg.shape != scored.shape:
            raise ValueError("need one prediction and one score per match")
        log_xg = np.log(np.maximum(xg, MIN_RATE))
        sides.append((log_xg - log_xg.mean(), scored))
    if all(float(np.ptp(log_xg)) < 1e-12 for log_xg, _ in sides):
        return Stretch(1.0, float("nan"))
    if sum(float(scored.sum()) for _, scored in sides) <= 0.0:
        raise ValueError("no goals were scored, so there is nothing to fit")

    def negative(power: float) -> float:
        total = 0.0
        for log_xg, scored in sides:
            total += power * float(scored @ log_xg) - float(scored.sum()) * float(
                logsumexp(power * log_xg)
            )
        return -total

    fit = minimize_scalar(
        negative, bounds=STRETCH_BOUNDS, method="bounded", options={"xatol": 1e-8}
    )
    power = float(fit.x)
    information = 0.0
    for log_xg, scored in sides:
        weight = np.exp(power * log_xg - logsumexp(power * log_xg))
        centre = float(weight @ log_xg)
        information += float(scored.sum()) * float(weight @ (log_xg - centre) ** 2)
    se = float(1.0 / np.sqrt(information)) if information > 0.0 else float("nan")
    return Stretch(power, se)


def _stretched(
    pred: NDArray[np.float64], power: float, active: bool
) -> NDArray[np.float64]:
    return np.maximum(pred, MIN_RATE) ** power if active else pred


def walk_forward_rates(
    oof: pd.DataFrame,
    results: pd.DataFrame,
    *,
    stretch: bool = False,
    first_season: int = FIRST_SEASON,
    min_calibration_matches: int = MIN_CALIBRATION_MATCHES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The model's goal rates, one season at a time, calibrated on earlier seasons only.

    The calibration is the one :func:`src.backtest.walk_forward_probabilities`
    makes: goals per predicted xG and the Dixon-Coles ``rho``, fitted on the
    predictions of the seasons before the one being priced. With ``stretch`` the
    predictions are first raised to the power fitted on the same earlier seasons
    (:func:`fit_stretch`), so the stretch and the calibration after it never see
    the season they are applied to.

    Args:
        oof: Walk-forward predictions: ``match_id``, ``season``, ``pred_home_xg``
            and ``pred_away_xg``.
        results: ``match_id``, ``home_goals`` and ``away_goals``.
        stretch: Stretch the spread of the predictions before calibrating.
        first_season: First season to price.
        min_calibration_matches: Fewest earlier matches a calibration may rest on.

    Returns:
        ``(rates, fits)``. ``rates`` has ``match_id``, ``season``, ``lam_home``,
        ``lam_away`` and ``rho`` for every priced match; ``fits`` one row a season:
        ``season``, ``calibrated_on``, ``matches``, ``stretch`` (1 without
        stretching), ``stretch_se``, ``scale_home``, ``scale_away`` and ``rho``.

    Raises:
        ValueError: If columns are missing, a match is repeated, no season from
            ``first_season`` on has predictions, or a season has too few earlier
            matches to be calibrated on.
    """
    _require(oof, OOF_REQUIRED, "the out-of-fold predictions")
    _require(results, ("match_id", "home_goals", "away_goals"), "results")
    if oof["match_id"].duplicated().any():
        raise ValueError("the out-of-fold predictions repeat a match")
    if results["match_id"].duplicated().any():
        raise ValueError("results repeats a match")
    frame = oof[list(OOF_REQUIRED)].merge(
        results[["match_id", "home_goals", "away_goals"]], on="match_id", how="left"
    )
    usable = frame.dropna(
        subset=["pred_home_xg", "pred_away_xg", "home_goals", "away_goals"]
    )
    seasons = sorted(int(s) for s in usable["season"].unique() if s >= first_season)
    if not seasons:
        raise ValueError(f"no walk-forward predictions from season {first_season} on")
    pieces, rows = [], []
    for season in seasons:
        past = usable[usable["season"] < season]
        if len(past) < min_calibration_matches:
            raise ValueError(
                f"season {season} needs at least {min_calibration_matches} earlier "
                f"predicted matches to calibrate on, found {len(past)}; start at a "
                "later season"
            )
        if past["pred_home_xg"].sum() <= 0 or past["pred_away_xg"].sum() <= 0:
            raise ValueError("the earlier predictions add up to no expected goals")
        past_home = past["pred_home_xg"].to_numpy(dtype="float64")
        past_away = past["pred_away_xg"].to_numpy(dtype="float64")
        goals_home = past["home_goals"].to_numpy(dtype="float64")
        goals_away = past["away_goals"].to_numpy(dtype="float64")
        fitted = (
            fit_stretch(past_home, past_away, goals_home, goals_away)
            if stretch
            else Stretch(1.0, float("nan"))
        )
        calibration = fit_calibration(
            _stretched(past_home, fitted.value, stretch),
            _stretched(past_away, fitted.value, stretch),
            goals_home,
            goals_away,
        )
        block = usable[usable["season"] == season]
        pieces.append(
            pd.DataFrame(
                {
                    "match_id": block["match_id"].to_numpy(),
                    "season": season,
                    "lam_home": calibration.scale_home
                    * _stretched(
                        block["pred_home_xg"].to_numpy(dtype="float64"),
                        fitted.value,
                        stretch,
                    ),
                    "lam_away": calibration.scale_away
                    * _stretched(
                        block["pred_away_xg"].to_numpy(dtype="float64"),
                        fitted.value,
                        stretch,
                    ),
                    "rho": calibration.rho,
                }
            )
        )
        rows.append(
            {
                "season": season,
                "calibrated_on": len(past),
                "matches": len(block),
                "stretch": fitted.value,
                "stretch_se": fitted.se,
                "scale_home": calibration.scale_home,
                "scale_away": calibration.scale_away,
                "rho": calibration.rho,
            }
        )
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# The stretch test
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StretchResult:
    """What the stretch test found.

    Attributes:
        fits: One row per season: the power and its standard error, the calibration
            after it (:func:`walk_forward_rates` with ``stretch=True``).
        table: One row per market, variant (``model`` as it is, ``stretched``) and
            slice: ``n``, the log-loss of the closing market, of the model on its own
            and of the blend, the blend ``weight`` fitted on the development slice,
            and the ``gain`` of the blend over the market with its 95% interval. The
            weight was fitted on ``dev``, so only ``test`` is an honest test.
        spread: Standard deviation, over matches, of the chance each source gives to
            a home win, an away win and over 2.5 goals.
        test_from_season: First season of the test slice.
    """

    fits: pd.DataFrame
    table: pd.DataFrame
    spread: pd.DataFrame
    test_from_season: int

    def adds_information(self, market: str, variant: str) -> bool:
        """True when the blend clearly beats the closing market on the test slice."""
        rows = self.table[
            (self.table["market"] == market)
            & (self.table["variant"] == variant)
            & (self.table["slice"] == "test")
        ]
        return bool(not rows.empty and rows["gain_low"].iloc[0] > 0.0)


def _outcome_probabilities(
    rates: pd.DataFrame, max_goals: int = DEFAULT_MAX_GOALS
) -> pd.DataFrame:
    """1X2 and over/under 2.5 chances of every match of a table of rates.

    Args:
        rates: From :func:`walk_forward_rates` (it carries each season's ``rho``).
        max_goals: Size of the score grid.

    Returns:
        ``p_home``, ``p_draw``, ``p_away``, ``p_over`` and ``p_under`` indexed by
        ``match_id``.
    """
    columns = ["p_home", "p_draw", "p_away", "p_over", "p_under"]
    if rates.empty:
        return pd.DataFrame(columns=columns, index=pd.Index([], name="match_id"))
    catalog = market_set(max_goals).catalog
    where = {
        (market, selection): place
        for place, (market, selection) in enumerate(
            zip(catalog["market_id"], catalog["selection"])
        )
    }
    wanted = {
        name: where[(market, selection)]
        for outcomes in STRETCH_MARKETS.values()
        for name, market, selection in outcomes
    }
    pieces = []
    for _, block in rates.groupby("season", sort=True):
        win, _ = selection_probabilities(
            score_matrices(
                block["lam_home"].to_numpy(dtype="float64"),
                block["lam_away"].to_numpy(dtype="float64"),
                float(block["rho"].iloc[0]),
                max_goals,
            )
        )
        piece = pd.DataFrame({name: win[:, place] for name, place in wanted.items()})
        piece.insert(0, "match_id", block["match_id"].to_numpy())
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True).set_index("match_id")[columns]


def closing_view(enriched: pd.DataFrame, method: str = DEFAULT_METHOD) -> pd.DataFrame:
    """The closing market's margin-free 1X2 and over/under 2.5 chances.

    The sharpest book with a complete quote counts (Pinnacle first), as in
    :func:`src.odds_history.fair_view`.

    Returns:
        ``p_home``, ``p_draw``, ``p_away``, ``p_over`` and ``p_under`` indexed by
        ``match_id``; NaN where a market has no complete closing quote.
    """
    view = fair_view(enriched, "close", FAIR_BOOKS, method)
    columns = {}
    for outcomes in STRETCH_MARKETS.values():
        for name, market, selection in outcomes:
            part = view[
                (view["market_id"] == market) & (view["selection"] == selection)
            ]
            columns[name] = part.set_index("match_id")["p_fair"]
    return pd.DataFrame(columns)


def _result_index(market: str, home: pd.Series, away: pd.Series) -> NDArray[np.intp]:
    """Position of the outcome that happened among the market's outcomes."""
    if market == "1X2":
        return np.where(home > away, 0, np.where(home == away, 1, 2)).astype(np.intp)
    return np.where(home + away >= OVER_LINE_GOALS, 0, 1).astype(np.intp)


def stretch_report(
    oof: pd.DataFrame,
    enriched: pd.DataFrame,
    *,
    first_season: int = FIRST_SEASON,
    min_calibration_matches: int = MIN_CALIBRATION_MATCHES,
    test_from_season: int = DEFAULT_TEST_FROM_SEASON,
    method: str = DEFAULT_METHOD,
    max_goals: int = DEFAULT_MAX_GOALS,
    n_resamples: int = 2000,
    seed: int = 0,
) -> StretchResult:
    """Does stretching the model's spread give it something to add to the market?

    The model is stretched by a power fitted on earlier seasons only
    (:func:`fit_stretch`), calibrated, and turned into 1X2 and over/under 2.5
    chances. Then, as in :func:`src.blend.blend_report`, a blend
    ``(1 - w) * market + w * model`` is fitted on the development seasons against the
    *closing* market, the hardest price to beat, and tested on the later seasons,
    for the model as it is and for the stretched one.

    Args:
        oof: Walk-forward predictions from :mod:`src.model`.
        enriched: The match table (scores, odds and season of every match).
        first_season: First season to price (needs earlier predicted seasons).
        min_calibration_matches: Fewest earlier matches a calibration may use.
        test_from_season: First season of the test slice.
        method: How the margin is taken out of the closing prices.
        max_goals: Size of the score grid.
        n_resamples: Bootstrap resamples for the gain intervals.
        seed: Seed of the resampling.

    Returns:
        A :class:`StretchResult`.

    Raises:
        ValueError: For unusable inputs (see :func:`walk_forward_rates`) or when no
            match has a closing price and a model view.
    """
    _require(
        enriched, ("match_id", "season", "home_goals", "away_goals"), "the match table"
    )
    results = enriched[["match_id", "home_goals", "away_goals"]]
    settings = {
        "first_season": first_season,
        "min_calibration_matches": min_calibration_matches,
    }
    plain_rates, _ = walk_forward_rates(oof, results, stretch=False, **settings)
    stretched_rates, fits = walk_forward_rates(oof, results, stretch=True, **settings)
    sources = {
        "model": _outcome_probabilities(plain_rates, max_goals),
        "stretched": _outcome_probabilities(stretched_rates, max_goals),
    }
    market = closing_view(enriched, method)
    info = enriched.set_index("match_id")[["season", "home_goals", "away_goals"]]
    rows: list[dict[str, object]] = []
    spreads: dict[str, dict[str, float]] = {name: {} for name in ("market", *sources)}
    for name, outcomes in STRETCH_MARKETS.items():
        columns = [column for column, _, _ in outcomes]
        common = market.dropna(subset=columns).index
        for source in sources.values():
            common = common.intersection(source.dropna(subset=columns).index)
        common = common.intersection(info.dropna().index)
        if len(common) == 0:
            continue
        frame = info.loc[common]
        outcome = _result_index(name, frame["home_goals"], frame["away_goals"])
        is_test = (frame["season"] >= test_from_season).to_numpy()
        is_dev = ~is_test
        p_market = market.loc[common, columns].to_numpy(dtype="float64")
        for column in ("p_home", "p_away", "p_over"):
            if column in columns:
                spreads["market"][column] = float(market.loc[common, column].std())
                for variant, source in sources.items():
                    spreads[variant][column] = float(source.loc[common, column].std())
        for variant, source in sources.items():
            p_model = source.loc[common, columns].to_numpy(dtype="float64")
            if not is_dev.any():
                continue
            weight = fit_model_weight(
                p_model[is_dev], p_market[is_dev], outcome[is_dev]
            )
            blended = (1.0 - weight) * p_market + weight * p_model
            for label, selected in (("dev", is_dev), ("test", is_test)):
                if not selected.any():
                    continue
                market_loss = match_losses(p_market[selected], outcome[selected])
                gain = market_loss - match_losses(blended[selected], outcome[selected])
                low, high = paired_bootstrap_interval(
                    gain, n_resamples=n_resamples, seed=seed
                )
                rows.append(
                    {
                        "market": name,
                        "variant": variant,
                        "slice": label,
                        "n": int(selected.sum()),
                        "weight": weight,
                        "market_loss": float(market_loss.mean()),
                        "model_loss": float(
                            match_losses(p_model[selected], outcome[selected]).mean()
                        ),
                        "blend_loss": float(
                            match_losses(blended[selected], outcome[selected]).mean()
                        ),
                        "gain": float(gain.mean()),
                        "gain_low": low,
                        "gain_high": high,
                    }
                )
    if not rows:
        raise ValueError(
            "no match has a closing price, a model view and a development season; "
            "lower --test-from-season or check the odds with python -m src.odds_history"
        )
    table = pd.DataFrame(rows)
    spread = pd.DataFrame(spreads).T.rename_axis("source").reset_index()
    return StretchResult(fits, table, spread, test_from_season)


def stretch_lines(result: StretchResult) -> list[str]:
    lines = [
        (
            "  Power fitted on the seasons before each one "
            "(1 = right spread, above 1 = model too compressed):"
        )
    ]
    for row in result.fits.itertuples(index=False):
        lines.append(
            f"      {row.season}: {row.stretch:.2f} +/- {row.stretch_se:.2f} "
            f"(from {row.calibrated_on:,} matches)"
        )
    lines.append(
        "  Closing-market blend test, log-loss (lower is better). gain = market minus "
        "blend, 95% interval over matches; the weight was fitted on dev, so judge by "
        "test:"
    )
    lines.append(
        f"      {'market':<6} {'variant':<10} {'slice':<5} {'n':>6} {'weight':>7} "
        f"{'market':>8} {'model':>8} {'blend':>8} {'gain':>8}  95% interval"
    )
    for row in result.table.itertuples(index=False):
        lines.append(
            f"      {row.market:<6} {row.variant:<10} {row.slice:<5} {row.n:>6,} "
            f"{row.weight:>7.3f} {row.market_loss:>8.4f} {row.model_loss:>8.4f} "
            f"{row.blend_loss:>8.4f} {row.gain:>+8.4f}  "
            f"({row.gain_low:+.4f}, {row.gain_high:+.4f})"
        )
    lines.append(
        "  Spread of the chances, standard deviation over matches (a model that is too "
        "compressed has less than the market):"
    )
    lines.append(
        f"      {'source':<10} {'home win':>9} {'away win':>9} {'over 2.5':>9}"
    )
    for row in result.spread.itertuples(index=False):
        lines.append(
            f"      {row.source:<10} {row.p_home:>9.3f} {row.p_away:>9.3f} "
            f"{row.p_over:>9.3f}"
        )
    return lines


def stretch_verdict(result: StretchResult) -> list[str]:
    lines = []
    fits = result.fits
    first, last = fits.iloc[0], fits.iloc[-1]
    lines.append(
        f"The model's spread: the fitted stretch power is {first['stretch']:.2f} "
        f"(season {int(first['season'])}) to {last['stretch']:.2f} "
        f"(season {int(last['season'])}); 1 is the right spread and above 1 means the "
        "forecasts are too close together."
    )
    names = {"model": "the model as it is", "stretched": "the stretched model"}
    for market in ("1X2", "OU2.5"):
        for variant in ("model", "stretched"):
            rows = result.table[
                (result.table["market"] == market)
                & (result.table["variant"] == variant)
            ]
            test = rows[rows["slice"] == "test"]
            if test.empty:
                continue
            row = test.iloc[0]
            clear = result.adds_information(market, variant)
            lines.append(
                f"{market}, {names[variant]}: blend weight {row['weight']:.2f}; on the "
                f"test seasons the blend's gain over the closing market is "
                f"{row['gain']:+.4f} log-loss (95% {row['gain_low']:+.4f} to "
                f"{row['gain_high']:+.4f}): "
                + ("it adds information." if clear else "no clear gain.")
            )
    if not (result.table["slice"] == "test").any():
        lines.append("There is no test slice to judge by; lower --test-from-season.")
    elif any(
        result.adds_information(market, "stretched") for market in ("1X2", "OU2.5")
    ):
        lines.append(
            "The stretched model adds information the closing market lacks: a weight "
            "above zero is justified. Next step: build the stretch into the model "
            "bundle and refit models/blend.json with it."
        )
    else:
        lines.append(
            "Even stretched, the model adds nothing clear to the closing market: keep "
            "the weight at zero. The model stays a second opinion that must agree "
            "with the market."
        )
    return lines
