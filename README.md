# Robustness of Recurrent Neural Networks for Human Activity Recognition Under Missing Sensor Data

Brandon Imhof and Michael Odemena  
Data Analytics II (CS 6120), SUNY Old Westbury, Fall 2026

A Streamlit application for exploring the effects of missing smartphone sensor observations on SimpleRNN, LSTM and GRU. The application uses the completed UCI HAR experiment and its saved PyTorch weights to classify real held-out sensor windows under random and continuous missingness. It also provides the original research tables, figures, statistical contrasts, training histories and supporting SVM results.

## Application

- Overview and research questions
- Dataset explorer: all 10,299 processed windows and 30 participants
- Prediction lab: all 30 saved RNNs, original test masks or new simulated masks, class scores and an optional compatible CSV input
- Results: robustness curves, three research questions, activity errors and SVM benchmarks
- Statistical analysis: original paired participant-bootstrap intervals and sensitivity analysis
- Training and computational benchmarks
- Original research archive and literature discussion

## Deployment

Use `app.py` as the entry point and Python 3.12 on Streamlit Community Cloud. The app is CPU-only and requires no API credentials, external data downloads or retraining. Dependencies are listed in `requirements.txt`.

## Research artifacts

The supplied `outputs.zip` and `checkpoints.zip` are retained unchanged. The two processed NPZ files and the original dataset documentation are copied unchanged from the research data archive. The complete processed dataset is available to the app; redundant original text signal files and the nested original dataset archive are not bundled. All seven SVM checkpoints are preserved, but SVM results are displayed from the original evaluation files rather than loading serialized scikit-learn models. Interactive displays calculate or format values in memory; source artifacts are read-only.

## Data attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., and Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K. The UCI repository lists the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed arrays were standardized for the research experiment and retain the original participant and activity labels. The original dataset README is included as `artifacts/README.txt`.

The experimental findings apply to simulated missingness in filtered UCI HAR sequences and nine independent test participants. The application is a research demonstration, not a validated real-time activity or medical monitoring product.
