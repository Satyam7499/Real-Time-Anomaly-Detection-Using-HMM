# Anomaly Detector with Hidden Markov Models

## Run
```
pip install -r requirements.txt
python generate_data.py        # simulated normal + test sensor data
python anomaly_detector.py     # train, detect, plot
```

## Approach
1. **Data**: simulated machine sensor (temperature, vibration) with 3 operating regimes (idle/normal/high load). Test stream has 3 injected anomalies: temperature spike, gradual drift, vibration burst. If your portal provides its own data, replace `data/train_normal.csv` and `data/test_stream.csv` (same columns).
2. **Model**: `hmmlearn.GaussianHMM` (diagonal covariance) on standardized features.
3. **Model selection**: trained k = 1..6 states with 8 EM restarts each; picked lowest **BIC** on 80% of train, also checked held-out log-likelihood on remaining 20%. BIC drops sharply at **k = 3** and rises after (overfitting), matching the 3 operating regimes. See `outputs/model_selection.png`.
4. **Threshold**: sliding windows (size 10) over the training data -> per-step log-likelihood distribution; threshold = **0.5th percentile**. Test-set log-likelihood is also computed per non-overlapping sequence.
5. **Real-time detection**: stream is processed sample by sample; at each step only the latest 10 samples are scored (no look-ahead). Windows with log-likelihood < threshold are flagged as anomalous.
6. **Visualization**: `outputs/anomaly_detection.png` overlays raw readings with red anomaly regions + likelihood vs threshold.

## Results
Window-level: precision 0.97, recall 0.72, F1 0.83. Sequence-level: precision 0.83, recall 0.77, F1 0.80 (a window/sequence is truly anomalous if it contains an injected anomaly). Details in `outputs/metrics.txt`.

## Notes
- Smaller window = faster detection but noisier; larger window = smoother but delayed.
- Lower percentile = fewer false alarms but lower recall (precision/recall trade-off).
- Limitation: HMM assumes Gaussian emissions and fixed regimes; new normal regimes would be flagged as anomalies, so retraining is needed periodically.
