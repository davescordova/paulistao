# ⚽ Paulistão 2027 — Bayesian Prediction Model

[![Update predictions](https://github.com/davescordova/paulistao/actions/workflows/update.yml/badge.svg)](https://github.com/davescordova/paulistao/actions/workflows/update.yml)
[![Live page](https://img.shields.io/badge/live-GitHub%20Pages-2ea44f?logo=github)](https://davescordova.github.io/paulistao/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/PyMC-Bayesian-1F77B4)](https://www.pymc.io/)
[![JAX](https://img.shields.io/badge/JAX%20%2B%20NumPyro-NUTS-A8B1FF)](https://num.pyro.ai/)
[![Plotly](https://img.shields.io/badge/Plotly-interactive-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Daily-updated probabilities of how far every club goes in the **Campeonato Paulista 2027**: title, final, semifinal, quarterfinal, no knockout and relegation.

👉 **[See the interactive chart](https://davescordova.github.io/paulistao/)**. Hover over the bars to see the exact percentages.

🔗 Sister project: **[Brasileirão 2027](https://github.com/davescordova/brasileirao)**, same model.

---

## 📊 What it shows

| Category | Meaning |
|---|---|
| 🏆 Champion | wins the final |
| 🥈 Runner-up | loses the final |
| 🟡 Semifinal | knocked out in the semifinal |
| 🔵 Quarterfinal | knocked out in the quarterfinal |
| ⚪ No knockout | 9th – 14th in the first phase |
| 🔻 Relegation | 15th – 16th, down to the Série A2 |

The page also shows each club's expected points in the first phase, and a CSV with every probability can be downloaded from it.

## 🏟️ Format

- **First phase:** 16 clubs in a single table, 8 rounds (64 matches). Tie-breakers: points, wins, goal difference, goals scored.
- **Quarterfinals:** single match, better seed at home: 1st × 8th, 4th × 5th, 2nd × 7th, 3rd × 6th.
- **Semifinals:** single match, fixed bracket, better seed at home.
- **Final:** two legs, better seed hosts the second leg (`FINAL_TWO_LEGS = False` switches to a single match).
- Draws in the knockout go to penalties, 50/50 in the simulation.

## 🧠 How it works

1. **Data**: the 2027 first-phase fixture is written in `paulistao.py`, and the 2027 results come from the ESPN public scoreboard API, refreshed every day. Knockout results, penalty winners included, are read from the same source.
2. **Chained prior**: team strengths do not start from zero. The 2022–2026 editions (498 matches from Soccerway, including the Troféu do Interior knockout games of 2022–2023) are fitted in order, and each edition's posterior becomes the next edition's prior, multiplied by `shrink = 0.9`.
   - Clubs that stayed keep 90% of last edition's strength.
   - Promoted clubs that played the A1 earlier in the period reuse their old strength, weighted by `0.9 ** editions away` and completed with the newcomer value. In 2027, Ferroviária (last A1 edition in 2023) starts with about two thirds of its old strength.
   - Clubs new to the period get the newcomer value: the average of the clubs that had a single A1 edition and went down, completed with last edition's relegated clubs, since the Paulistão has very few one-and-done clubs. In 2027, Juventus starts from the average of São Bento, Ponte Preta and Velo Clube.

   The prior was built once and is saved in [`data/prior_paulistao_2027.json`](data). The historical results are not part of this repository.
3. **Model**: Bayesian Poisson model with an attack and a defense strength per team plus a global home-advantage term, fitted with NUTS (PyMC + NumPyro) on the 2027 matches played so far, starting from the chained prior.
4. **Simulation**: 20,000 Monte Carlo simulations of the first phase and the knockout, each one using a posterior draw. Real results are kept, in the first phase and in the knockout.
5. **Output**: an interactive Plotly page and a CSV with the probabilities.

## 🧪 Backtest

Walk-forward test: each round or knockout stage predicted only with the matches played before it, knockout matches scored on the 90-minute result. Lower is better for every metric.

**Tuning on 2025** (chain 2022–2024, 104 matches):

| Model | Log-loss | Brier | RPS |
|---|---|---|---|
| Chained prior, shrink 0.9 | **1.028** | **0.622** | **0.199** |
| Chained prior, shrink 0.7 | 1.037 | 0.627 | 0.202 |
| Chained prior, shrink 0.5 | 1.048 | 0.634 | 0.205 |
| Chained prior, shrink 0.3 | 1.059 | 0.641 | 0.209 |
| Current edition only | 1.131 | 0.687 | 0.230 |

**Test on 2026** (chain 2022–2025, shrink 0.9, 72 matches):

| Model | Log-loss | Brier | RPS |
|---|---|---|---|
| Chained prior (2022–2025, shrink 0.9) | **1.036** | **0.622** | **0.220** |
| Current edition only | 1.175 | 0.700 | 0.254 |

| Phase | Current edition only | Chained prior |
|---|---|---|
| Rounds 1–4 | 1.169 | 1.047 |
| Rounds 5–8 | 1.194 | 1.062 |
| Knockout | 1.123 | 0.889 |

## 🤖 Automation

A [GitHub Actions workflow](.github/workflows/update.yml) runs every day at **02:43 (Brasília)**:

- runs `paulistao.py`
- commits a dated snapshot to [`data/history/`](data/history)
- publishes `site/` to GitHub Pages

It can also be started by hand from the Actions tab (**Run workflow**).

## 💻 Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python paulistao.py
```

The page is written to `site/index.html` and the table to `site/probabilities.csv`.

## 📁 Structure

```
├── paulistao.py                    # fixture → ESPN results → model → simulation → page
├── requirements.txt
├── data/history/                   # daily CSV snapshots
├── data/prior_paulistao_2027.json  # chained prior from the 2022–2026 editions
└── .github/workflows/update.yml
```

## ⚠️ Disclaimer

The 2027 results come from an unofficial endpoint, and the probabilities are model estimates, not certainties.

## 📄 License

[MIT](LICENSE) © 2026 Daves de Azevedo Cordova
