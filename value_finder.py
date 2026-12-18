"""
value_finder.py

Stage 1 of "place bets automatically": builds the daily PRICE LIST for the
markets you look up by hand each morning, and the recent actual results the
dashboard needs to settle the bets it places.

## The idea

The model gives a fair price for every selection (1 / probability). A bet
only has value when the bookmaker's price is clearly better than that. So the
model picks WHAT is worth pricing; you type in the bookmaker's price; the
dashboard places a virtual bet on the separate Model bankroll when the price
beats fair odds by the minimum edge. Nothing is placed without a price.

## Markets covered (football, to start with)

  * Corners: match total, and each team's own corners, in every league
             (English, Scottish, Serie A, Bundesliga, La Liga, Ligue 1).
  * Cards:   match total, and each team's own cards (Over 1.5 and above only -
             Over 0.5 is priced far too short to ever have value), but ONLY
             in the leagues listed in CARD_LEAGUES. League One / League Two
             usually have no card markets.

Probabilities are the pack's CALIBRATED ones (calibration.py), i.e. already
corrected for how each market has actually performed in bets_log.csv.

## Which lines make the list

For each fixture / market / scope the pack keeps the ONE line whose
calibrated probability is closest to TARGET_P (a fair price of about 1.4),
and drops it if that is outside P_MIN..P_MAX. Very likely selections are
priced too short to beat the bookmaker's margin; unlikely ones are too
speculative to learn from. MAX_PER_DAY caps the list so the morning job stays
short; the closest-to-target selections win the places.

## Settling

value_finder_data.js also carries every football result of the last
ACTUALS_DAYS days (corners and cards per side, cards counted as yellow + 2 x
red, the same as the rest of the pack), so the browser can settle placed bets
itself - no server needed.

Run after build_statpack.py.
"""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from calibration import calibrated_confidence, load_calibration, market_key
from track_bets import _load_football_results, _parse_date

LEAGUES = {"E0", "E1", "E2", "E3", "SC0", "I1", "D1", "SP1", "F1"}   # MLS has no corners/cards data
LEAGUE_ORDER = ["E0", "E1", "E2", "E3", "SC0", "I1", "D1", "SP1", "F1"]  # order shown on the dashboard
CARD_LEAGUES = {"E0", "E1", "SC0", "I1", "D1", "SP1", "F1"}        # leagues where card markets are normally offered
                                          # (League One / League Two usually have none)
TARGET_P = 0.70
P_MIN, P_MAX = 0.50, 0.80
WINDOW_DAYS = 2                           # today plus the next N days
MAX_PER_DAY = 60                          # the dashboard lets you hide leagues, so the list can be long
MIN_TEAM_CARD_LINE = 1.5
ACTUALS_DAYS = 60

# (statpack metric key, scope) -> where its over/under list lives in a fixture's predictions
_SCOPES = (("match", "over_under"), ("home", "home_over_under"), ("away", "away_over_under"))


def build_candidates(statpack: dict, calibration: dict | None, today: date) -> list[dict]:
    last = today + timedelta(days=WINDOW_DAYS)
    out = []
    for code, league in statpack.get("generated_leagues", {}).items():
        if code not in LEAGUES:
            continue
        for fx in league.get("upcoming_fixtures", []):
            d = _parse_date(fx.get("date", ""))
            if d is None or not (today <= d <= last):
                continue
            if fx.get("low_sample") or fx.get("cross_league_data"):
                continue
            for metric in ("corners", "cards"):
                if metric == "cards" and code not in CARD_LEAGUES:
                    continue
                block = (fx.get("predictions") or {}).get(metric)
                if not block:
                    continue
                for scope, key in _SCOPES:
                    best = None
                    for ou in block.get(key) or []:
                        line = ou["line"]
                        if metric == "cards" and scope != "match" and line < MIN_TEAM_CARD_LINE:
                            continue
                        pick = {"sport": "football", "metric": metric, "scope": scope,
                                "direction": "Over", "line": line, "confidence": ou["over"]}
                        p = calibrated_confidence(calibration, pick)
                        if not (P_MIN <= p <= P_MAX):
                            continue
                        dist = abs(p - TARGET_P)
                        if best is None or dist < best[0]:
                            best = (dist, line, p, ou["over"])
                    if best is None:
                        continue
                    _, line, p, raw = best
                    team = fx["home_team"] if scope == "home" else fx["away_team"] if scope == "away" else None
                    noun = "Corners" if metric == "corners" else "Cards"
                    who = team or "Match"
                    out.append({
                        "id": f"fb|{fx['home_team']}|{fx['away_team']}|{fx['date']}|{metric}|{scope}|{line}",
                        "league": code, "league_name": league.get("league_name", code),
                        "home": fx["home_team"], "away": fx["away_team"],
                        "date": fx["date"], "iso": d.isoformat(), "time": fx.get("time", ""),
                        "metric": metric, "scope": scope, "line": line,
                        "label": f"{who} Over {line} {noun}",
                        "p": round(p, 3), "raw": round(raw, 3), "fair": round(1 / p, 2),
                        "n": (calibration or {}).get(market_key("football", metric, scope, "Over", line), {}).get("n", 0),
                        "_dist": abs(p - TARGET_P),
                    })
    # Closest to the target price first, per day, then cap each day.
    out.sort(key=lambda c: (c["iso"], c["_dist"]))
    capped, per_day = [], {}
    for c in out:
        per_day[c["iso"]] = per_day.get(c["iso"], 0) + 1
        if per_day[c["iso"]] <= MAX_PER_DAY:
            capped.append(c)
    for c in capped:
        del c["_dist"]
    capped.sort(key=lambda c: (c["iso"], LEAGUE_ORDER.index(c["league"]) if c["league"] in LEAGUE_ORDER else 99, c["time"], c["home"], c["metric"], c["scope"]))
    return capped


def build_actuals(data_dir: Path, today: date) -> dict:
    """{ "Home|Away": [ {d: iso date, c: [home corners, away corners], k: [home cards, away cards]} ] }"""
    since = today - timedelta(days=ACTUALS_DAYS)
    out: dict[str, list] = {}
    for (home, away), rows in _load_football_results(data_dir).items():
        for row in rows:
            d = _parse_date(row.get("Date", ""))
            if d is None or d < since:
                continue
            try:
                hc, ac = int(row["HC"]), int(row["AC"])
                hk = int(row["HY"]) + 2 * int(row.get("HR") or 0)
                ak = int(row["AY"]) + 2 * int(row.get("AR") or 0)
            except (KeyError, ValueError, TypeError):
                continue
            out.setdefault(f"{home}|{away}", []).append({"d": d.isoformat(), "c": [hc, ac], "k": [hk, ak]})
    return out


def main() -> None:
    here = Path(__file__).parent
    today = datetime.now(timezone.utc).date()
    with open(here / "statpack.json") as f:
        statpack = json.load(f)
    calibration = load_calibration(here / "bets_log.csv")
    cands = build_candidates(statpack, calibration, today)
    payload = {
        "generated": today.isoformat(),
        "candidates": cands,
        "actuals": build_actuals(here / "data", today),
    }
    with open(here / "value_finder_data.js", "w") as f:
        f.write("const VALUE_FINDER_DATA = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")
    by_day = {}
    for c in cands:
        by_day[c["iso"]] = by_day.get(c["iso"], 0) + 1
    print(f"Value finder: {len(cands)} selection(s) to price {by_day}; "
          f"{sum(len(v) for v in payload['actuals'].values())} recent results for settling.")


if __name__ == "__main__":
    main()