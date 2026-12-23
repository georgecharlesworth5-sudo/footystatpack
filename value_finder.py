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
  * Goals:   match Over 1.5 only, and only when the calibrated chance is at
             GOALS_MIN_P (80%) or more - the line is priced short, so it is
             only worth looking up where the model is very confident.
  * NBA:     total points and each team's points, Over lines only (the track
             record covers Overs only), kept in whole games.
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
short. The cap works on whole games (all of a game's lines are kept together),
best-scoring games first, and games with a qualifying Over 1.5 Goals line always rank first.

## Settling

value_finder_data.js also carries every football result of the last
ACTUALS_DAYS days (corners and cards per side, cards counted as yellow + 2 x
red, the same as the rest of the pack), so the browser can settle placed bets
itself - no server needed.

Run after build_statpack.py.
"""

import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from calibration import calibrated_confidence, load_calibration, market_key
from track_bets import _load_football_results, _parse_date

LEAGUES = {"E0", "E1", "E2", "E3", "SC0", "I1", "D1", "SP1", "F1"}   # MLS has no corners/cards data
LEAGUE_ORDER = ["E0", "E1", "E2", "E3", "SC0", "I1", "D1", "SP1", "F1", "NBA"]  # order shown on the dashboard
NBA_CODE, NBA_NAME = "NBA", "NBA"
MAX_NBA_PER_DAY = 45                      # lines per day for NBA, whole games, kept separate from the football cap
CARD_LEAGUES = {"E0", "E1", "SC0", "I1", "D1", "SP1", "F1"}        # leagues where card markets are normally offered
                                          # (League One / League Two usually have none)
TARGET_P = 0.70
P_MIN, P_MAX = 0.50, 0.80
WINDOW_DAYS = 2                           # today plus the next N days
MAX_PER_DAY = 100                         # lines per day, filled with whole games, best-ranked first
MIN_TEAM_CARD_LINE = 1.5
GOALS_LINE = 1.5                          # match Over 1.5 goals, tracked as its own market
GOALS_MIN_P = 0.80                        # only list it when the calibrated chance is at least this
_METRIC_ORDER = {"goals": 0, "corners": 1, "cards": 2}   # order of the lines inside each game's box
_SCOPE_ORDER = {"match": 0, "home": 1, "away": 2}
ACTUALS_DAYS = 60
_NBA_SCOPES = (("match", None), ("home", "home"), ("away", "away"))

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
    goals = []
    for code, league in statpack.get("generated_leagues", {}).items():
        if code not in LEAGUES:
            continue
        for fx in league.get("upcoming_fixtures", []):
            d = _parse_date(fx.get("date", ""))
            if d is None or not (today <= d <= last) or fx.get("low_sample") or fx.get("cross_league_data"):
                continue
            for ou in ((fx.get("predictions") or {}).get("goals") or {}).get("over_under") or []:
                if ou["line"] != GOALS_LINE:
                    continue
                pick = {"sport": "football", "metric": "goals", "scope": "match",
                        "direction": "Over", "line": GOALS_LINE, "confidence": ou["over"]}
                p = calibrated_confidence(calibration, pick)
                if p < GOALS_MIN_P:
                    continue
                goals.append({
                    "id": f"fb|{fx['home_team']}|{fx['away_team']}|{fx['date']}|goals|match|{GOALS_LINE}",
                    "league": code, "league_name": league.get("league_name", code),
                    "home": fx["home_team"], "away": fx["away_team"],
                    "date": fx["date"], "iso": d.isoformat(), "time": fx.get("time", ""),
                    "metric": "goals", "scope": "match", "line": GOALS_LINE,
                    "label": f"Match Over {GOALS_LINE} Goals",
                    "p": round(p, 3), "raw": round(ou["over"], 3), "fair": round(1 / p, 2),
                    "n": (calibration or {}).get(market_key("football", "goals", "match", "Over", GOALS_LINE), {}).get("n", 0),
                    "_dist": 0.0,     # goals lines are few and wanted, so they always make the cut
                })
    out.extend(goals)
    # Keep WHOLE games, never single lines. Per day, games are ranked and added
    # (with all their lines) until the next game would take the day past
    # MAX_PER_DAY lines. Games with a qualifying Over 1.5 Goals line go first
    # (most confident first); the rest follow, highest game score first.
    games: dict[tuple, list] = {}
    for c in out:
        games.setdefault((c["iso"], c["home"], c["away"]), []).append(c)

    def rank(lines: list[dict]) -> tuple:
        # Game score = sum over its lines of how close each is to the target chance
        # (1.0 on target, 0 at 20+ points away). Rewards games with several strong
        # lines, and does not favour games just because they have few lines.
        g = [c for c in lines if c["metric"] == "goals"]
        score = sum(max(0.0, 1 - c["_dist"] / 0.20) for c in lines if c["metric"] != "goals")
        return (0, -g[0]["p"], -score) if g else (1, 0.0, -score)

    capped, used, full = [], {}, set()
    for key in sorted(games, key=lambda k: (k[0], rank(games[k]))):
        iso = key[0]
        if iso in full:
            continue
        lines = games[key]
        if used.get(iso, 0) + len(lines) > MAX_PER_DAY:
            full.add(iso)                 # stop at the first game that does not fit: strictly the best-ranked games
            continue
        used[iso] = used.get(iso, 0) + len(lines)
        capped.extend(lines)
    for c in capped:
        del c["_dist"]
    capped.sort(key=lambda c: (c["iso"], LEAGUE_ORDER.index(c["league"]) if c["league"] in LEAGUE_ORDER else 99, c["time"], c["home"], c["away"], _METRIC_ORDER.get(c["metric"], 9), _SCOPE_ORDER.get(c["scope"], 9)))
    return capped


def build_nba_candidates(nba: dict, calibration: dict | None, today: date) -> list[dict]:
    """NBA team points and total points, Over lines only (that is all the track record covers).

    Same idea as football: for each game and market keep the single Over line whose
    calibrated chance is closest to TARGET_P. Bookmakers offer these as alternative
    lines, so the price list shows the model's line rather than the bookmaker's main one.
    Whole games are kept together, capped per day."""
    last = today + timedelta(days=WINDOW_DAYS)
    games: dict[tuple, list] = {}
    for fx in nba.get("upcoming_fixtures", []):
        d = _parse_date(fx.get("date", ""))
        if d is None or not (today <= d <= last):
            continue
        pred = fx.get("predictions") or {}
        for scope, team_key in _NBA_SCOPES:
            rows = pred.get("total") if team_key is None else (pred.get("team_totals") or {}).get(team_key)
            best = None
            for ou in rows or []:
                pick = {"sport": "nba", "metric": "points", "scope": scope, "direction": "Over",
                        "line": ou["line"], "confidence": ou["over"]}
                p = calibrated_confidence(calibration, pick)
                if not (P_MIN <= p <= P_MAX):
                    continue
                dist = abs(p - TARGET_P)
                if best is None or dist < best[0]:
                    best = (dist, ou["line"], p, ou["over"])
            if best is None:
                continue
            dist, line, p, raw = best
            who = "Match" if scope == "match" else fx["home_team"] if scope == "home" else fx["away_team"]
            games.setdefault((d.isoformat(), fx["home_team"], fx["away_team"]), []).append({
                "id": f"nba|{fx['home_team']}|{fx['away_team']}|{fx['date']}|points|{scope}|{line}",
                "league": NBA_CODE, "league_name": NBA_NAME, "gid": str(fx.get("game_id", "")),
                "home": fx["home_team"], "away": fx["away_team"],
                "date": fx["date"], "iso": d.isoformat(), "time": fx.get("time", ""),
                "metric": "points", "scope": scope, "line": line,
                "label": f"{who} Over {line} Points",
                "p": round(p, 3), "raw": round(raw, 3), "fair": round(1 / p, 2),
                "n": (calibration or {}).get(market_key("nba", "points", scope, "Over", line), {}).get("n", 0),
            })
    out, used = [], {}
    for key in sorted(games, key=lambda k: (k[0], games[k][0]["time"], k[1])):
        lines = games[key]
        if used.get(key[0], 0) + len(lines) > MAX_NBA_PER_DAY:
            continue
        used[key[0]] = used.get(key[0], 0) + len(lines)
        out.extend(lines)
    return out


def build_nba_actuals(data_dir: Path, today: date) -> dict:
    """{ "Home|Away": [ {d, gid, p: [home points, away points]} ] } from the NBA box scores.
    d is the US date the game was played, which can be a day behind the UK date shown in the list,
    so the dashboard matches on the game id, not the date."""
    path = data_dir / "nba_team_games.csv"
    if not path.exists():
        return {}
    since = today - timedelta(days=ACTUALS_DAYS)
    games: dict[str, dict] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                d = date.fromisoformat(row["date"])
                if d < since:
                    continue
                g = games.setdefault(row["game_id"], {"d": d.isoformat()})
                g["home" if row["home"] == "1" else "away"] = (row["team"], int(row["pts"]))
            except (KeyError, ValueError):
                continue
    out: dict[str, list] = {}
    for gid, g in games.items():
        if "home" in g and "away" in g:
            out.setdefault(f"{g['home'][0]}|{g['away'][0]}", []).append(
                {"d": g["d"], "gid": gid, "p": [g["home"][1], g["away"][1]]})
    return out


def build_actuals(data_dir: Path, today: date) -> dict:
    """{ "Home|Away": [ {d: iso date, c: [home, away corners], k: [home, away cards], g: [home, away goals]} ] }"""
    since = today - timedelta(days=ACTUALS_DAYS)
    out: dict[str, list] = {}
    for (home, away), rows in _load_football_results(data_dir).items():
        for row in rows:
            d = _parse_date(row.get("Date", ""))
            if d is None or d < since:
                continue
            try:
                hc, ac = int(row["HC"]), int(row["AC"])
                hg, ag = int(row["FTHG"]), int(row["FTAG"])
                hk = int(row["HY"]) + 2 * int(row.get("HR") or 0)
                ak = int(row["AY"]) + 2 * int(row.get("AR") or 0)
            except (KeyError, ValueError, TypeError):
                continue
            out.setdefault(f"{home}|{away}", []).append({"d": d.isoformat(), "c": [hc, ac], "k": [hk, ak], "g": [hg, ag]})
    return out


def main() -> None:
    here = Path(__file__).parent
    today = datetime.now(timezone.utc).date()
    with open(here / "statpack.json") as f:
        statpack = json.load(f)
    calibration = load_calibration(here / "bets_log.csv")
    cands = build_candidates(statpack, calibration, today)
    nba_path = here / "nba_statpack.json"
    if nba_path.exists():
        with open(nba_path) as f:
            cands += build_nba_candidates(json.load(f), calibration, today)
    actuals = build_actuals(here / "data", today)
    actuals.update(build_nba_actuals(here / "data", today))
    payload = {
        "generated": today.isoformat(),
        "candidates": cands,
        "actuals": actuals,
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
