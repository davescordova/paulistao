"""Paulistão Bayesian prediction model with a chained prior.

Same Poisson model as the Brasileirão project. Team strengths start from a prior built
from the 2022-2026 Paulistão editions (paulistao_2022_2026.csv, Soccerway
results, kept out of the repository: the prior is built locally once and committed), where each edition's posterior becomes the next edition's
prior, shrunk towards the average. During the tournament the model is refit on
the matches already played (ESPN public scoreboard API) and the rest of the
tournament is simulated: 8-round single table, single-match quarterfinals and
semifinals (better seed at home, penalties 50/50) and a two-leg final.

Outputs:
    site/index.html                      -> published on GitHub Pages
    site/probabilities.csv               -> latest table
    data/history/paulistao_<dated>.csv   -> one snapshot per run, committed
    data/prior_paulistao_<season>.json   -> chained prior, built once and committed
"""

import json
import os
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymc as pm
import pytensor.tensor as pt
import requests

SEASON = 2027
HISTORY = [2022, 2023, 2024, 2025, 2026]
N_SIMS = 20_000
DRAWS = 2000
TUNE = 1000
CHAINS = 4
SEED = 42

# Chained prior settings (shrink chosen in the Paulistao_2027.ipynb backtest)
SHRINK = 0.9
RETURNING_SD = 0.25
PROMOTED_SD = 0.35
FIRST_SEASON_SD = 1.0
MIN_NEWCOMER_REFERENCE = 3

N_QUALIFIED = 8
N_RELEGATED = 2
FINAL_TWO_LEGS = True  # set False if the FPF confirms a single-match final

ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.camp.paulista/scoreboard"
ESPN_DATES = f"{SEASON}0101-{SEASON}0430"

DATA_DIR = "data"
HISTORY_CSV = "paulistao_2022_2026.csv"
HISTORY_DIR = os.path.join(DATA_DIR, "history")
PRIOR_PATH = os.path.join(DATA_DIR, f"prior_paulistao_{SEASON}.json")
SITE_DIR = "site"
LOCAL_TZ = ZoneInfo("America/Sao_Paulo")

# 2027 first phase: round;date;home;away (published by the FPF)
FIXTURE_2027 = """
1;2027-01-09;Corinthians;Novorizontino
1;2027-01-09;Ferroviaria;Portuguesa
1;2027-01-09;RB Bragantino;Noroeste
1;2027-01-09;Capivariano;Palmeiras
1;2027-01-10;Juventus;Sao Bernardo
1;2027-01-10;Santos;Guarani
1;2027-01-10;Primavera;Botafogo SP
1;2027-01-10;Sao Paulo;Mirassol
2;2027-01-12;Novorizontino;Capivariano
2;2027-01-13;Guarani;RB Bragantino
2;2027-01-13;Palmeiras;Santos
2;2027-01-13;Botafogo SP;Juventus
2;2027-01-13;Sao Bernardo;Primavera
2;2027-01-14;Mirassol;Ferroviaria
2;2027-01-14;Noroeste;Corinthians
2;2027-01-14;Portuguesa;Sao Paulo
3;2027-01-16;Santos;Juventus
3;2027-01-16;Novorizontino;RB Bragantino
3;2027-01-16;Capivariano;Sao Bernardo
3;2027-01-16;Primavera;Palmeiras
3;2027-01-17;Portuguesa;Mirassol
3;2027-01-17;Ferroviaria;Noroeste
3;2027-01-17;Botafogo SP;Guarani
3;2027-01-17;Sao Paulo;Corinthians
4;2027-01-20;Sao Bernardo;Novorizontino
4;2027-01-20;Santos;Sao Paulo
4;2027-01-20;Noroeste;Primavera
4;2027-01-20;Mirassol;Botafogo SP
4;2027-01-21;RB Bragantino;Portuguesa
4;2027-01-21;Guarani;Palmeiras
4;2027-01-21;Juventus;Ferroviaria
4;2027-01-21;Corinthians;Capivariano
5;2027-01-23;Botafogo SP;Novorizontino
5;2027-01-23;Sao Bernardo;Sao Paulo
5;2027-01-24;Portuguesa;Juventus
5;2027-01-24;Mirassol;Primavera
5;2027-01-24;Guarani;Noroeste
5;2027-01-24;Capivariano;RB Bragantino
5;2027-01-24;Corinthians;Santos
5;2027-01-24;Palmeiras;Ferroviaria
6;2027-01-30;Novorizontino;Portuguesa
6;2027-01-30;Noroeste;Sao Bernardo
6;2027-01-30;Primavera;Capivariano
6;2027-01-30;Sao Paulo;Botafogo SP
6;2027-01-31;Ferroviaria;Guarani
6;2027-01-31;Palmeiras;Corinthians
6;2027-01-31;Juventus;Mirassol
6;2027-01-31;RB Bragantino;Santos
7;2027-02-06;Sao Paulo;Palmeiras
7;2027-02-06;Capivariano;Noroeste
7;2027-02-06;Guarani;Mirassol
7;2027-02-06;Sao Bernardo;Botafogo SP
7;2027-02-07;Juventus;Novorizontino
7;2027-02-07;Santos;Portuguesa
7;2027-02-07;RB Bragantino;Ferroviaria
7;2027-02-07;Corinthians;Primavera
8;2027-02-14;Botafogo SP;Corinthians
8;2027-02-14;Noroeste;Juventus
8;2027-02-14;Primavera;Guarani
8;2027-02-14;Ferroviaria;Sao Bernardo
8;2027-02-14;Mirassol;Santos
8;2027-02-14;Novorizontino;Sao Paulo
8;2027-02-14;Palmeiras;RB Bragantino
8;2027-02-14;Portuguesa;Capivariano
"""

# Fixture name -> lowercase key that must appear in the ESPN team name
ESPN_KEYS = {
    "Botafogo SP": "botafogo", "Capivariano": "capivariano", "Corinthians": "corinthians",
    "Ferroviaria": "ferroviaria", "Guarani": "guarani", "Juventus": "juventus",
    "Mirassol": "mirassol", "Noroeste": "noroeste", "Novorizontino": "novorizontino",
    "Palmeiras": "palmeiras", "Portuguesa": "portuguesa", "Primavera": "primavera",
    "RB Bragantino": "bragantino", "Santos": "santos", "Sao Bernardo": "sao bernardo",
    "Sao Paulo": "sao paulo",
}

DISPLAY_NAMES = {
    "Botafogo SP": "Botafogo-SP", "Ferroviaria": "Ferroviária", "RB Bragantino": "Bragantino",
    "Sao Bernardo": "São Bernardo", "Sao Paulo": "São Paulo",
}

CATEGORIES = [
    ("champion", "Campeão", "#2ecc71", "white"),
    ("runner_up", "Vice", "#27ae60", "white"),
    ("semi_out", "Semifinal", "#f1c40f", "black"),
    ("quarter_out", "Quartas", "#3498db", "white"),
    ("no_knockout", "Sem mata-mata", "#95a5a6", "black"),
    ("relegated", "Rebaixamento", "#e74c3c", "white"),
]


def display(team):
    return DISPLAY_NAMES.get(team, team)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_history():
    raw = pd.read_csv(HISTORY_CSV, parse_dates=["date"])
    raw = raw.rename(columns={"home_goals": "home_score", "away_goals": "away_score"})
    return {s: raw[raw["season"] == s].sort_values("date").reset_index(drop=True) for s in HISTORY}


def load_fixture():
    """2027 first-phase fixture (FPF table), scores filled in later from ESPN."""
    rows = [line.split(";") for line in FIXTURE_2027.strip().splitlines()]
    fixture = pd.DataFrame(rows, columns=["round", "date", "home_team", "away_team"])
    fixture["round"] = fixture["round"].astype(int)
    fixture["date"] = pd.to_datetime(fixture["date"])
    fixture["home_score"] = np.nan
    fixture["away_score"] = np.nan
    assert len(fixture) == 64 and fixture["home_team"].nunique() == 16
    return fixture


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower().replace("-", " ")


def espn_team(name):
    matches = [team for team, key in ESPN_KEYS.items() if key in normalize(name)]
    assert len(matches) == 1, f"ESPN team name not mapped (fix ESPN_KEYS): {name}"
    return matches[0]


def fetch_espn_results():
    """Completed Paulistão matches from ESPN. Any non-200 answer -> no results."""
    response = requests.get(ESPN_URL, params={"dates": ESPN_DATES, "limit": 400}, timeout=30)
    if response.status_code != 200:
        print(f"ESPN answered {response.status_code}: simulating without 2027 results")
        return pd.DataFrame(columns=["date", "home_team", "away_team", "home_score",
                                     "away_score", "home_advanced"])

    rows = []
    for event in response.json().get("events", []):
        competition = event["competitions"][0]
        if not competition["status"]["type"]["completed"]:
            continue
        sides = {c["homeAway"]: c for c in competition["competitors"]}
        rows.append({
            "date": pd.Timestamp(event["date"]).tz_convert(LOCAL_TZ).tz_localize(None),
            "home_team": espn_team(sides["home"]["team"]["displayName"]),
            "away_team": espn_team(sides["away"]["team"]["displayName"]),
            "home_score": int(sides["home"]["score"]),
            "away_score": int(sides["away"]["score"]),
            "home_advanced": bool(sides["home"].get("winner", False)),
        })
    results = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_score",
                                          "away_score", "home_advanced"])
    print(f"ESPN: {len(results)} completed matches")
    return results


def merge_results(fixture, results):
    """First-phase scores into the fixture; everything else is a knockout result."""
    if results.empty:
        return fixture, results
    first_meeting = {}
    for _, match in results.sort_values("date", ascending=False).iterrows():
        first_meeting[(match["home_team"], match["away_team"])] = match
    fixture = fixture.copy()
    for i, row in fixture.iterrows():
        key = (row["home_team"], row["away_team"])
        if key in first_meeting and pd.isna(row["home_score"]):
            fixture.loc[i, ["home_score", "away_score"]] = [first_meeting[key]["home_score"],
                                                            first_meeting[key]["away_score"]]
    last_first_phase = fixture["date"].max() + pd.Timedelta(days=1)
    knockout = results[results["date"] > last_first_phase].sort_values("date").reset_index(drop=True)
    return fixture, knockout


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def season_teams(df):
    return sorted(pd.unique(df[["home_team", "away_team"]].values.ravel()))


def flat_prior(teams, sd):
    n = len(teams)
    return {
        "teams": list(teams), "source": ["flat"] * n,
        "att_mu": np.zeros(n), "att_sd": np.full(n, sd),
        "def_mu": np.zeros(n), "def_sd": np.full(n, sd),
        "home_mu": 0.0, "home_sd": 1.0,
        "int_mu": 0.0, "int_sd": 2.0,
    }


def draws_from_prior(prior, n_draws):
    rng = np.random.default_rng(SEED)
    n = len(prior["teams"])
    att = rng.normal(prior["att_mu"], prior["att_sd"], size=(n_draws, n))
    dfn = rng.normal(prior["def_mu"], prior["def_sd"], size=(n_draws, n))
    return {
        "att": att - att.mean(axis=1, keepdims=True),
        "def": dfn - dfn.mean(axis=1, keepdims=True),
        "home": rng.normal(prior["home_mu"], prior["home_sd"], size=n_draws),
        "intercept": rng.normal(prior["int_mu"], prior["int_sd"], size=n_draws),
    }


def fit_model(matches, prior):
    if len(matches) == 0:
        return draws_from_prior(prior, DRAWS * CHAINS)

    team_to_idx = {t: i for i, t in enumerate(prior["teams"])}
    home_idx = matches["home_team"].map(team_to_idx).to_numpy()
    away_idx = matches["away_team"].map(team_to_idx).to_numpy()
    n = len(prior["teams"])

    with pm.Model():
        att_offset = pm.ZeroSumNormal("att_offset", sigma=1.0, shape=n)
        def_offset = pm.ZeroSumNormal("def_offset", sigma=1.0, shape=n)
        atts_raw = prior["att_mu"] + prior["att_sd"] * att_offset
        defs_raw = prior["def_mu"] + prior["def_sd"] * def_offset
        atts = pm.Deterministic("atts", atts_raw - atts_raw.mean())
        defs = pm.Deterministic("defs", defs_raw - defs_raw.mean())
        home_adv = pm.Normal("home_adv", mu=prior["home_mu"], sigma=prior["home_sd"])
        intercept = pm.Normal("intercept", mu=prior["int_mu"], sigma=prior["int_sd"])

        home_theta = pt.exp(intercept + home_adv + atts[home_idx] - defs[away_idx])
        away_theta = pt.exp(intercept + atts[away_idx] - defs[home_idx])
        pm.Poisson("home_goals", mu=home_theta, observed=matches["home_score"].to_numpy())
        pm.Poisson("away_goals", mu=away_theta, observed=matches["away_score"].to_numpy())

        idata = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, nuts_sampler="numpyro",
                          random_seed=SEED, progressbar=False)

    post = idata.posterior
    return {
        "att": post["atts"].values.reshape(-1, n),
        "def": post["defs"].values.reshape(-1, n),
        "home": post["home_adv"].values.reshape(-1),
        "intercept": post["intercept"].values.reshape(-1),
    }


def season_strengths(draws, teams):
    return {t: (float(draws["att"][:, i].mean()), float(draws["def"][:, i].mean()))
            for i, t in enumerate(teams)}


def newcomer_base(strengths, last_season, new_teams):
    """One-and-done clubs of the period; completed with last season's relegated clubs
    when there are fewer than MIN_NEWCOMER_REFERENCE."""
    appearances = {}
    for s in sorted(strengths):
        for t in strengths[s]:
            appearances.setdefault(t, []).append(s)
    reference = {t: strengths[ss[0]][t] for t, ss in appearances.items()
                 if len(ss) == 1 and ss[0] < last_season and t not in new_teams}
    if len(reference) < MIN_NEWCOMER_REFERENCE:
        reference.update({t: v for t, v in strengths[last_season].items() if t not in new_teams})
    return np.mean(list(reference.values()), axis=0), sorted(reference)


def carry_over_prior(strengths, last_season, last_draws, new_teams, shrink):
    newcomer_mean, reference = newcomer_base(strengths, last_season, new_teams)
    newcomer = shrink * newcomer_mean
    att_mu, def_mu, sd, source = [], [], [], []
    for t in new_teams:
        if t in strengths[last_season]:
            base, label, team_sd = shrink * np.array(strengths[last_season][t]), "stayed", RETURNING_SD
        else:
            seasons_played = [s for s in sorted(strengths) if t in strengths[s]]
            team_sd = PROMOTED_SD
            if seasons_played:
                last = seasons_played[-1]
                weight = shrink ** (last_season + 1 - last)
                base = weight * np.array(strengths[last][t]) + (1 - weight) * newcomer
                label = f"returning (last in {last}, weight {weight:.3f})"
            else:
                base, label = newcomer, f"new (newcomer value: {', '.join(reference)})"
        att_mu.append(base[0]); def_mu.append(base[1]); sd.append(team_sd); source.append(label)

    att_mu, def_mu, sd = np.array(att_mu), np.array(def_mu), np.array(sd)
    return {
        "teams": list(new_teams), "source": source,
        "att_mu": att_mu - att_mu.mean(), "att_sd": sd,
        "def_mu": def_mu - def_mu.mean(), "def_sd": sd.copy(),
        "home_mu": float(last_draws["home"].mean()), "home_sd": 0.1,
        "int_mu": float(last_draws["intercept"].mean()), "int_sd": 0.2,
    }


def build_prior(history_data, next_teams, shrink=SHRINK):
    prior = flat_prior(season_teams(history_data[HISTORY[0]]), FIRST_SEASON_SD)
    team_lists = [season_teams(history_data[s]) for s in HISTORY[1:]] + [list(next_teams)]
    strengths = {}
    for s, nxt in zip(HISTORY, team_lists):
        print(f"Fitting Paulistão {s} ({len(history_data[s])} matches)...")
        draws = fit_model(history_data[s], prior)
        strengths[s] = season_strengths(draws, prior["teams"])
        prior = carry_over_prior(strengths, s, draws, nxt, shrink)
    prior["shrink"] = shrink
    return prior


def get_prior(teams):
    if os.path.exists(PRIOR_PATH):
        with open(PRIOR_PATH) as f:
            cached = json.load(f)
        if cached["teams"] != teams or cached.get("shrink") != SHRINK:
            os.remove(PRIOR_PATH)
    if not os.path.exists(PRIOR_PATH):
        assert os.path.exists(HISTORY_CSV), (
            f"{PRIOR_PATH} must be rebuilt, which needs {HISTORY_CSV} (kept out of the repository): "
            "run paulistao.py locally next to the CSV and commit the new prior.")
        os.makedirs(DATA_DIR, exist_ok=True)
        prior = build_prior(load_history(), teams)
        with open(PRIOR_PATH, "w") as f:
            json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in prior.items()},
                      f, indent=1)
    with open(PRIOR_PATH) as f:
        data = json.load(f)
    return {k: (np.array(v) if k in ("att_mu", "att_sd", "def_mu", "def_sd") else v)
            for k, v in data.items()}


# --------------------------------------------------------------------------
# Monte Carlo: first phase + knockout
# --------------------------------------------------------------------------
def simulate(fixture, knockout, draws, teams):
    rng = np.random.default_rng(SEED)
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    sims = np.arange(N_SIMS)
    pick = rng.integers(0, len(draws["home"]), size=N_SIMS)
    att, dfn = draws["att"][pick], draws["def"][pick]
    intercept, home_adv = draws["intercept"][pick], draws["home"][pick]

    def goals(home, away):
        lam_h = np.exp(intercept + home_adv + att[sims, home] - dfn[sims, away])
        lam_a = np.exp(intercept + att[sims, away] - dfn[sims, home])
        return rng.poisson(lam_h), rng.poisson(lam_a)

    # Real knockout results: (team_a, team_b) -> list of matches in date order
    real = {}
    for _, m in knockout.iterrows():
        pair = frozenset((team_to_idx[m["home_team"]], team_to_idx[m["away_team"]]))
        real.setdefault(pair, []).append(m)

    def winner_of(match):
        h, a = team_to_idx[match["home_team"]], team_to_idx[match["away_team"]]
        if match["home_score"] != match["away_score"]:
            return h if match["home_score"] > match["away_score"] else a
        return h if match["home_advanced"] else a

    def final_winner(legs):
        first, second = legs[0], legs[1]
        h, a = team_to_idx[second["home_team"]], team_to_idx[second["away_team"]]
        total_h = second["home_score"] + first["away_score"]
        total_a = second["away_score"] + first["home_score"]
        if total_h != total_a:
            return h if total_h > total_a else a
        return h if second["home_advanced"] else a

    def apply_real(x, y, winner, legs_needed):
        """Overwrite simulated winners with the real result where the pairing matches."""
        for pair, matches in real.items():
            if len(matches) < legs_needed:
                continue
            a, b = tuple(pair)
            w = final_winner(matches) if legs_needed == 2 else winner_of(matches[0])
            mask = ((x == a) & (y == b)) | ((x == b) & (y == a))
            winner = np.where(mask, w, winner)
        return winner

    def single_match(home, away):
        gh, ga = goals(home, away)
        penalties = rng.random(N_SIMS) < 0.5
        winner = np.where((gh > ga) | ((gh == ga) & penalties), home, away)
        winner = apply_real(home, away, winner, 1)
        return winner, np.where(winner == home, away, home)

    def two_legs(better, worse):
        g1_worse, g1_better = goals(worse, better)
        g2_better, g2_worse = goals(better, worse)
        agg_b, agg_w = g1_better + g2_better, g1_worse + g2_worse
        penalties = rng.random(N_SIMS) < 0.5
        winner = np.where((agg_b > agg_w) | ((agg_b == agg_w) & penalties), better, worse)
        winner = apply_real(better, worse, winner, 2)
        return winner, np.where(winner == better, worse, better)

    # First phase
    home_idx = fixture["home_team"].map(team_to_idx).to_numpy()
    away_idx = fixture["away_team"].map(team_to_idx).to_numpy()
    n_matches = len(fixture)
    lam_home = np.exp(intercept[:, None] + home_adv[:, None] + att[:, home_idx] - dfn[:, away_idx])
    lam_away = np.exp(intercept[:, None] + att[:, away_idx] - dfn[:, home_idx])
    gh = rng.poisson(lam_home)
    ga = rng.poisson(lam_away)
    real_h = fixture["home_score"].fillna(-1).to_numpy(dtype=int)
    real_a = fixture["away_score"].fillna(-1).to_numpy(dtype=int)
    gh = np.where(real_h >= 0, real_h, gh)
    ga = np.where(real_a >= 0, real_a, ga)

    pts_h = np.where(gh > ga, 3, np.where(gh == ga, 1, 0))
    pts_a = np.where(ga > gh, 3, np.where(gh == ga, 1, 0))
    M_home = np.zeros((n_teams, n_matches)); M_home[home_idx, np.arange(n_matches)] = 1
    M_away = np.zeros((n_teams, n_matches)); M_away[away_idx, np.arange(n_matches)] = 1
    points = pts_h @ M_home.T + pts_a @ M_away.T
    wins = (gh > ga) @ M_home.T + (ga > gh) @ M_away.T
    gd = (gh - ga) @ M_home.T + (ga - gh) @ M_away.T
    gf = gh @ M_home.T + ga @ M_away.T

    score = points * 1e9 + wins * 1e6 + (gd + 500) * 1e3 + gf + rng.random((N_SIMS, n_teams))
    order = np.argsort(-score, axis=1)
    ranks = np.argsort(order, axis=1)

    def better_of(x, y):
        x_better = ranks[sims, x] < ranks[sims, y]
        return np.where(x_better, x, y), np.where(x_better, y, x)

    seed = lambda k: order[:, k - 1]
    qf_winners = [single_match(seed(a), seed(b))[0] for a, b in [(1, 8), (4, 5), (2, 7), (3, 6)]]
    sf_winners = []
    for x, y in [(qf_winners[0], qf_winners[1]), (qf_winners[2], qf_winners[3])]:
        sf_winners.append(single_match(*better_of(x, y))[0])
    better, worse = better_of(sf_winners[0], sf_winners[1])
    champion = (two_legs(better, worse) if FINAL_TWO_LEGS else single_match(better, worse))[0]

    def share(arrays):
        return sum(np.bincount(a, minlength=n_teams) for a in arrays) / N_SIMS * 100

    probs = {
        "points": points.mean(axis=0),
        "qualified": (ranks < N_QUALIFIED).mean(axis=0) * 100,
        "semi": share(qf_winners),
        "final": share(sf_winners),
        "champion": share([champion]),
        "relegated": (ranks >= n_teams - N_RELEGATED).mean(axis=0) * 100,
    }
    assert abs(probs["champion"].sum() - 100) < 1e-6
    return probs


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def build_standings(matches, teams):
    home = pd.DataFrame({"team": matches["home_team"], "GF": matches["home_score"], "GA": matches["away_score"]})
    away = pd.DataFrame({"team": matches["away_team"], "GF": matches["away_score"], "GA": matches["home_score"]})
    rows = pd.concat([home, away], ignore_index=True)
    rows["W"] = (rows["GF"] > rows["GA"]).astype(int)
    rows["D"] = (rows["GF"] == rows["GA"]).astype(int)
    rows["P"] = 1
    table = rows.groupby("team")[["P", "W", "D", "GF", "GA"]].sum().reindex(teams, fill_value=0)
    table["GD"] = table["GF"] - table["GA"]
    table["Pts"] = table["W"] * 3 + table["D"]
    return table.sort_values(["Pts", "W", "GD", "GF"], ascending=False)


def build_results_table(teams, probs):
    return pd.DataFrame({
        "Team": [display(t) for t in teams],
        "Expected points": probs["points"].round(1),
        "Quarterfinal (%)": probs["qualified"].round(2),
        "Semifinal (%)": probs["semi"].round(2),
        "Final (%)": probs["final"].round(2),
        "Champion (%)": probs["champion"].round(2),
        "Relegation (%)": probs["relegated"].round(2),
    }).sort_values(["Champion (%)", "Expected points"], ascending=False).reset_index(drop=True)


def build_figure(teams, probs, standings, n_played, updated_at):
    outcomes = pd.DataFrame({
        "champion": probs["champion"],
        "runner_up": probs["final"] - probs["champion"],
        "semi_out": probs["semi"] - probs["final"],
        "quarter_out": probs["qualified"] - probs["semi"],
        "no_knockout": 100 - probs["qualified"] - probs["relegated"],
        "relegated": probs["relegated"],
        "expected": probs["points"].round(1),
    }, index=teams)

    if n_played > 0:
        order = standings.index.tolist()
    else:
        order = (outcomes["champion"] * 1000 + outcomes["expected"]).sort_values(ascending=False).index.tolist()
    plot_df = outcomes.loc[order[::-1]].join(standings[["Pts", "P"]])
    y_labels = [f"{order.index(t) + 1}º {display(t)}" for t in plot_df.index]
    names = [display(t) for t in plot_df.index]

    fig = go.Figure()
    for col, label, color, text_color in CATEGORIES:
        values = plot_df[col].to_numpy()
        fig.add_trace(go.Bar(
            name=label, y=y_labels, x=values, orientation="h", marker_color=color,
            text=[f"{v:.0f}%" if v >= 4 else "" for v in values],
            textposition="inside", insidetextanchor="middle",
            textfont={"color": text_color, "size": 11},
            customdata=np.stack([names, plot_df["Pts"], plot_df["P"], plot_df["expected"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]} pts em %{customdata[2]} jogos, "
                           "projeção %{customdata[3]} pts)" f"<br>{label}: <b>%{{x:.2f}}%</b><extra></extra>"),
        ))

    subtitle = (f"Pré-temporada: força inicial dos times a partir das edições {HISTORY[0]}–{HISTORY[-1]}"
                if n_played == 0 else f"Com base nos {n_played} de 64 jogos da primeira fase")
    fig.update_layout(
        barmode="stack",
        title={"text": (f"<b>Paulistão {SEASON} – Até onde cada time chega</b><br>"
                        f"<sup>{subtitle} (atualizado em {updated_at})</sup>"), "x": 0.5},
        xaxis={"range": [0, 100], "title": "Probabilidade (%)", "ticksuffix": "%"},
        yaxis={"automargin": True},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.1, "traceorder": "normal"},
        height=max(600, 34 * len(plot_df) + 200),
        margin={"l": 20, "r": 20, "t": 90, "b": 60},
        plot_bgcolor="white",
        hoverlabel={"bgcolor": "white", "font_size": 13},
        uniformtext={"minsize": 8, "mode": "hide"},
    )
    return fig


def write_page(fig, path):
    final_text = "final em dois jogos" if FINAL_TWO_LEGS else "final em jogo único"
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn",
                             config={"displaylogo": False, "responsive": True})
    page = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paulistão {SEASON} – Probabilidades</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 1100px; margin: 0 auto; padding: 16px; color: #222; }}
  footer {{ font-size: 13px; color: #666; margin-top: 12px; }}
  a {{ color: #2471a3; }}
</style>
</head>
<body>
{chart_html}
<footer>
  Modelo bayesiano de Poisson (ataque/defesa por time + mando de campo) com prior encadeado das edições
  {HISTORY[0]}–{HISTORY[-1]} (shrink {SHRINK}). {N_SIMS:,} simulações de Monte Carlo da primeira fase e do
  mata-mata (quartas e semifinais em jogo único, {final_text}, pênaltis 50/50).
  <a href="probabilities.csv" download>Baixar tabela (CSV)</a> · <a href="https://davescordova.github.io/brasileirao/">Brasileirão {SEASON}</a>
</footer>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def main():
    now = datetime.now(LOCAL_TZ)
    fixture, knockout = merge_results(load_fixture(), fetch_espn_results())
    teams = season_teams(fixture)
    prior = get_prior(teams)

    played = fixture.dropna(subset=["home_score", "away_score"]).copy()
    played["home_score"] = played["home_score"].astype(int)
    played["away_score"] = played["away_score"].astype(int)
    fit_matches = pd.concat([played, knockout[played.columns.intersection(knockout.columns)]],
                            ignore_index=True)
    print(f"First phase played: {len(played)} / 64 | knockout played: {len(knockout)}")

    draws = fit_model(fit_matches, prior)
    probs = simulate(fixture, knockout, draws, teams)
    results_df = build_results_table(teams, probs)
    print(results_df.to_string(index=False))

    os.makedirs(SITE_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    results_df.to_csv(os.path.join(SITE_DIR, "probabilities.csv"), index=False)
    results_df.to_csv(os.path.join(HISTORY_DIR, f"paulistao_{SEASON}_probabilities_{now:%Y_%m_%d}.csv"),
                      index=False)
    standings = build_standings(played, teams)
    fig = build_figure(teams, probs, standings, len(played), now.strftime("%d/%m/%Y %H:%M"))
    write_page(fig, os.path.join(SITE_DIR, "index.html"))
    print(f"Page written to {os.path.join(SITE_DIR, 'index.html')}")


if __name__ == "__main__":
    main()
