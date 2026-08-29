import numpy as np
import yfinance as yf

# 1. Get data
data = yf.download("SPY", start="2015-01-01")
returns = data['Close'].pct_change().dropna().squeeze()

# 2. Discretize into states
def classify(r, thresh=0.005):
    if r > thresh: return 0   # Up
    elif r < -thresh: return 1 # Down
    else: return 2             # Flat

states = returns.apply(classify).values
n_states = 3

# 3. Estimate transition matrix (MLE)
P = np.zeros((n_states, n_states))
for (i, j) in zip(states[:-1], states[1:]):
    P[i, j] += 1
P = P / P.sum(axis=1, keepdims=True)

print("Transition Matrix:\n", P)

# 4. Stationary distribution (solve πP = π)
eigvals, eigvecs = np.linalg.eig(P.T)
stat = np.real(eigvecs[:, np.isclose(eigvals, 1)])
stat = (stat / stat.sum()).flatten()
print("Stationary distribution:", stat)

# 5. Simulate future states
def simulate(P, start, steps=20):
    state = start
    path = [state]
    for _ in range(steps):
        state = np.random.choice(n_states, p=P[state])
        path.append(state)
    return path

print("Simulated path:", simulate(P, start=0))


import matplotlib.pyplot as plt
import seaborn as sns

labels = ["Up", "Down", "Flat"]

# --- Plot 1: Transition matrix heatmap ---
plt.figure(figsize=(6, 5))
sns.heatmap(P, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Transition Matrix (P)")
plt.xlabel("Next State")
plt.ylabel("Current State")
plt.tight_layout()
plt.savefig("transition_matrix.png")
plt.show()

# --- Plot 2: Stationary distribution bar chart ---
plt.figure(figsize=(6, 4))
plt.bar(labels, stat, color=["green", "red", "gray"])
plt.title("Stationary Distribution")
plt.ylabel("Long-run Probability")
plt.ylim(0, 1)
for i, v in enumerate(stat):
    plt.text(i, v + 0.02, f"{v:.2f}", ha="center")
plt.tight_layout()
plt.savefig("stationary_distribution.png")
plt.show()

# --- Plot 3: Simulated state path over time ---
sim_path = simulate(P, start=0, steps=100)
plt.figure(figsize=(12, 3))
colors = ["green" if s == 0 else "red" if s == 1 else "gray" for s in sim_path]
plt.scatter(range(len(sim_path)), sim_path, c=colors, s=15)
plt.yticks([0, 1, 2], labels)
plt.title("Simulated State Path (100 days)")
plt.xlabel("Day")
plt.tight_layout()
plt.savefig("simulated_path.png")
plt.show()