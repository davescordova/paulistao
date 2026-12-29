# Paulistão 2027 — Bayesian prediction model

Daily forecast of the Campeonato Paulista 2027, published at
**https://davescordova.github.io/paulistao/**.

## How it works

- **Model:** Bayesian Poisson model (attack/defense per team + home advantage), PyMC + NumPyro.
- **Chained prior:** team strengths start from the 2022–2026 editions (`paulistao_2022_2026.csv`, Soccerway
  results). Each edition's posterior becomes the next edition's prior, shrunk towards the average.
  Promoted clubs reuse their old strength (weighted by `shrink ** seasons away`) or a newcomer value.
- **2027 results:** ESPN public scoreboard API, refreshed every day.
- **Simulation:** 20,000 Monte Carlo runs of the first phase (16 clubs, 8 rounds, single table) and the
  knockout (single-match quarterfinals and semifinals, better seed at home, two-leg final, penalties 50/50).
  Real knockout results replace the simulated ones as they happen.

`Paulistao_2027.ipynb` holds the backtest (shrink tuned on 2025, tested on 2026) and the same forecast.

## Automation

[`.github/workflows/update.yml`](.github/workflows/update.yml) runs every day at 06:17 (Brasília): runs
`paulistao.py`, commits a dated snapshot to `data/history/` and publishes `site/` to GitHub Pages.

## Files

```
├── paulistao.py                 # data → model → simulation → page
├── Paulistao_2027.ipynb         # backtest + forecast notebook
├── paulistao_2022_2026.csv      # results 2022–2026
├── paulistao_2027_tabela.csv    # 2027 first-phase fixture
├── requirements.txt
├── data/                        # prior (built on the first run) and daily snapshots
└── .github/workflows/update.yml
```
