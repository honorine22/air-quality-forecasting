# Air Quality Forecasting (PM2.5) 🌬️

[![Competition](https://img.shields.io/badge/Kaggle-Competition-blue.svg)](https://www.kaggle.com/competitions/air-quality-forecasting)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Objective
This project implements a high-performance **Gated Recurrent Unit (GRU)** neural network to forecast hourly PM2.5 concentrations in Beijing. By leveraging advanced feature engineering and recursive forecasting, the model achieved an competitive **RSSE of ~3460**.

---

## 🚀 Key Results
| Metric | Target Threshold | Model Achievement |
|--------|-----------------|-------------------|
| **Validation RMSE** | < 34.8 | **~30.2** |
| **Kaggle RSSE** | < 4000 | **~3460** |

---

## ✨ Core Innovations
*   **Iterative Lag Engineering**: Continuous 12-hour lookback coupled with 24-hour seasonal lags to capture precise temporal dependencies.
*   **Rolling Weather Metrics**: Extracts 6h, 12h, and 24h rolling averages/deviations for pressure, wind, and temperature.
*   **Cyclical Encoding**: Converts temporal units (hours/months) into sine/cosine pairs to preserve periodic relationships.
*   **Log-Transformation**: Mitigates the heavy-tailed nature of air pollution spikes, improving stability and error rates by 2.5x.

---

## 📂 Project Structure
```text
air-quality-forecasting/
├── notebooks/
│   └── air_quality_forecasting_starter_code.ipynb  # Primary Technical Report & Model Training
├── src/
│   ├── data_loader.py                              # Modular data loading utilities
│   └── feature_engineering.py                      # Advanced feature engineering pipeline
├── data/                                           # Local data directory (ignored by git)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── requirements.txt                                # Project dependencies
└── README.md                                       # Project overview
```

---

## 🛠️ Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Analysis
Open and run the main notebook:
`notebooks/air_quality_forecasting_starter_code.ipynb`

This notebook serves as both the **implementation** and the **graded report**, containing:
- Detailed Data Exploration (EDA)
- Model Architecture justification
- Experiment Table (15+ runs)
- Results & Discussion (RMSE analysis)
- Conclusion & Recommendations

---

## 🎓 Author
**Honorine Igiraneza**  
African Leadership University  
*Machine Learning Techniques I*

---
> *Note: This project was built for the ALU ML Graded Assignment.*