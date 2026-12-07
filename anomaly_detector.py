"""Real-time anomaly detector for sensor data using Gaussian-emission HMMs (hmmlearn)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["temperature", "vibration"]
WINDOW = 10          # samples per sliding window
PERCENTILE = 0.5     # threshold = this percentile of training window log-likelihoods
MAX_STATES = 6
SEED = 42


def load_data():
    train = pd.read_csv("data/train_normal.csv")[FEATURES].values
    test_df = pd.read_csv("data/test_stream.csv")
    return train, test_df[FEATURES].values, test_df["is_anomaly"].values


def fit_hmm(X, n_states, n_restarts=8):
    """Fit a GaussianHMM; keep the best of several EM restarts (EM finds local optima)."""
    best, best_ll = None, -np.inf
    for i in range(n_restarts):
        model = GaussianHMM(n_states, "diag", n_iter=200, min_covar=1e-2, random_state=SEED + i).fit(X)
        ll = model.score(X)
        if ll > best_ll:
            best, best_ll = model, ll
    return best


def select_n_states(X, max_states=MAX_STATES):
    """Pick the number of hidden states with the lowest BIC (80/20 split, also reports held-out LL)."""
    split = int(0.8 * len(X))
    fit_part, val_part = X[:split], X[split:]
    d, rows = X.shape[1], []
    for k in range(1, max_states + 1):
        model = fit_hmm(fit_part, k)
        n_params = (k - 1) + k * (k - 1) + 2 * k * d   # start + transitions + means + diag covars
        bic = -2 * model.score(fit_part) + n_params * np.log(len(fit_part))
        rows.append((k, bic, model.score(val_part) / len(val_part)))
    table = pd.DataFrame(rows, columns=["states", "BIC", "val_loglik_per_step"])
    return int(table.loc[table.BIC.idxmin(), "states"]), table


def window_scores(model, X, window):
    """Per-step log-likelihood of every sliding window (index i -> window ending at sample i+window-1)."""
    return np.array([model.score(X[i:i + window]) / window for i in range(len(X) - window + 1)])


def sequence_scores(model, X, window):
    """Log-likelihood of each non-overlapping test sequence."""
    n = len(X) // window
    return np.array([model.score(X[i * window:(i + 1) * window]) / window for i in range(n)])


def stream_detect(model, X, window, threshold):
    """Simulated real-time loop: at time t only the latest `window` samples are scored (no look-ahead)."""
    scores = np.full(len(X), np.nan)
    flagged_windows = []
    for t in range(window, len(X) + 1):
        ll = model.score(X[t - window:t]) / window
        scores[t - 1] = ll
        if ll < threshold:
            flagged_windows.append((t - window, t))
    return scores, flagged_windows


def plot_detection(test, scores, flagged_windows, threshold, path):
    mask = np.zeros(len(test), bool)
    for start, end in flagged_windows:
        mask[start:end] = True
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for ax, i, color in zip(axes[:2], range(2), ["tab:blue", "tab:green"]):
        ax.plot(test[:, i], color=color, lw=0.8, label=FEATURES[i])
        ax.fill_between(range(len(test)), test[:, i].min(), test[:, i].max(),
                        where=mask, color="red", alpha=0.25, label="Detected anomaly region")
        ax.set_ylabel(FEATURES[i]); ax.legend(loc="upper right")
    axes[2].plot(scores, color="purple", lw=0.8, label="Window log-likelihood / step")
    axes[2].axhline(threshold, color="red", ls="--", label="Threshold")
    axes[2].set(ylabel="Log-likelihood", xlabel="Time step"); axes[2].legend(loc="lower right")
    axes[0].set_title("HMM Anomaly Detection on Sensor Stream")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return mask


def plot_model_selection(table, train_scores, threshold, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].plot(table.states, table.BIC, "o-"); axes[0].set(title="BIC vs number of states", xlabel="states")
    axes[1].hist(train_scores, 50); axes[1].axvline(threshold, color="r", ls="--")
    axes[1].set(title="Training window log-likelihoods + threshold")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    train, test, labels = load_data()
    scaler = StandardScaler().fit(train)
    X_train, X_test = scaler.transform(train), scaler.transform(test)

    # 1. Model selection + training
    n_states, table = select_n_states(X_train)
    print(table.to_string(index=False)); print("Chosen number of states:", n_states)
    table.to_csv("outputs/model_selection.csv", index=False)
    model = fit_hmm(X_train, n_states, n_restarts=10)

    # 2. Threshold from the training likelihood distribution
    train_scores = window_scores(model, X_train, WINDOW)
    threshold = np.percentile(train_scores, PERCENTILE)
    print(f"Threshold (percentile {PERCENTILE} of training window LL): {threshold:.3f}")

    # 3. Sequence-level log-likelihood on the test set
    seq_ll = sequence_scores(model, X_test, WINDOW)
    seq_true = np.array([labels[i * WINDOW:(i + 1) * WINDOW].any() for i in range(len(seq_ll))])
    seq_pred = seq_ll < threshold

    # 4. Real-time sliding-window detection
    scores, flagged = stream_detect(model, X_test, WINDOW, threshold)
    flagged_start = {s for s, _ in flagged}
    win_true = np.array([labels[i:i + WINDOW].any() for i in range(len(X_test) - WINDOW + 1)])
    win_pred = np.array([i in flagged_start for i in range(len(win_true))])

    # 5. Evaluation (a window/sequence is truly anomalous if it contains any injected anomaly)
    results = {}
    for name, (y_true, y_pred) in {"sequence": (seq_true, seq_pred), "window": (win_true, win_pred)}.items():
        results[name] = (precision_score(y_true, y_pred), recall_score(y_true, y_pred), f1_score(y_true, y_pred))
        print(f"{name:8s} precision {results[name][0]:.3f} | recall {results[name][1]:.3f} | F1 {results[name][2]:.3f}")
    with open("outputs/metrics.txt", "w") as f:
        f.write(f"states={n_states}\nwindow={WINDOW}\nthreshold={threshold:.4f}\n")
        for name, (p, r, f1) in results.items():
            f.write(f"{name}: precision={p:.3f} recall={r:.3f} f1={f1:.3f}\n")

    # 6. Plots
    plot_detection(test, scores, flagged, threshold, "outputs/anomaly_detection.png")
    plot_model_selection(table, train_scores, threshold, "outputs/model_selection.png")


if __name__ == "__main__":
    main()
