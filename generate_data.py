"""Simulated machine sensor data: normal (train) + test stream with injected anomalies."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)

# 3 operating regimes (idle / normal load / high load): [temperature, vibration]
MEANS = np.array([[50, 0.5], [65, 1.2], [80, 2.0]])
STDS = np.array([[1.5, 0.08], [2.0, 0.12], [2.5, 0.15]])
A = np.array([[.97, .03, 0], [.02, .96, .02], [0, .04, .96]])

def simulate(n, rng):
    s, X, st = 0, [], []
    for _ in range(n):
        s = rng.choice(3, p=A[s]); st.append(s)
        X.append(rng.normal(MEANS[s], STDS[s]))
    return np.array(X)

train = simulate(3000, rng)
test = simulate(1500, rng)
labels = np.zeros(len(test), int)
# injected anomalies: spike, drift, vibration burst
test[300:330, 0] += 25;                      labels[300:330] = 1
test[800:860, 0] += np.linspace(0, 30, 60);  labels[800:860] = 1
test[1200:1240, 1] += 2.5;                   labels[1200:1240] = 1

cols = ["temperature", "vibration"]
pd.DataFrame(train, columns=cols).to_csv("data/train_normal.csv", index=False)
d = pd.DataFrame(test, columns=cols); d["is_anomaly"] = labels
d.to_csv("data/test_stream.csv", index=False)
print("data generated", train.shape, test.shape)
