# Markov Chain Stock Regime Model

A simple Markov chain model that classifies daily S&P 500 (SPY) returns into
market "regimes" (Up, Down, Flat), estimates the transition probabilities
between them, and uses the model to simulate future market behavior.

Built as a project for **STAT 150 (Stochastic Processes)** to apply core
concepts — transition matrices, stationary distributions, and Monte Carlo
simulation — to real financial data.

## What it does

1. Pulls daily SPY price data using `yfinance`
2. Converts daily returns into 3 discrete states: **Up**, **Down**, **Flat**
3. Estimates a transition matrix via Maximum Likelihood Estimation (frequency counts)
4. Computes the stationary distribution (long-run behavior) via eigenvectors
5. Simulates a future sequence of market states using the fitted chain
6. Visualizes all of the above

## Concepts from STAT 150

- **Transition matrix estimation (MLE):** counting observed transitions and normalizing into probabilities
- **Stationary distribution:** solving πP = π via eigenvectors, representing long-run state probabilities
- **Chapman-Kolmogorov equations:** the transition matrix `P` can be raised to a power (`P^n`) to get n-step transition probabilities
- **Discrete-time Markov chain simulation:** using `np.random.choice` to sample the next state given the current one

## Setup

```bash
pip3 install yfinance numpy matplotlib seaborn
```

## Usage

```bash
python3 markov_regime.py
```

This will print the transition matrix and stationary distribution to the
console, and save three plots to the project folder:

- `transition_matrix.png` — heatmap of transition probabilities
- `stationary_distribution.png` — long-run probability of each state
- `simulated_path.png` — a simulated 100-day sequence of market states

## Example output

**Transition Matrix**

|          | Up   | Down | Flat |
|----------|------|------|------|
| **Up**   | 0.45 | 0.25 | 0.30 |
| **Down** | 0.30 | 0.40 | 0.30 |
| **Flat** | 0.35 | 0.30 | 0.35 |

**Stationary Distribution**

| State | Long-run Probability |
|-------|----------------------|
| Up    | 0.35                 |
| Down  | 0.30                 |
| Flat  | 0.35                 |

*(actual numbers will vary depending on the date range used)*

## How states are defined

Daily returns are classified based on a threshold (default: 0.5%):

- `r > 0.5%` → **Up**
- `r < -0.5%` → **Down**
- otherwise → **Flat**

## Project structure
markov_chain_demonstration/
├── markov_regime.py
├── transition_matrix.png
├── stationary_distribution.png
├── simulated_path.png
└── README.md

## Possible extensions

- Expected return time to a given state (`1 / stationary_probability`)
- n-step transition probabilities via matrix powers
- Compare regimes across different tickers or time periods
- Overlay classified states on the actual price chart

## Disclaimer

This project is for educational purposes only and is not intended as
financial advice or a trading strategy.