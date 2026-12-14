# Robustness of Recurrent Neural Networks for Human Activity Recognition Under Missing Sensor Data

Brandon Imhof and Michael Odemena  
Data Analytics II (CS 6120)  
SUNY Old Westbury — Fall 2026

[Interactive Research Application](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/)

## Research Overview

This research investigates the effects of missing smartphone sensor measurements on human activity recognition using SimpleRNN, Long Short-Term Memory (LSTM), and Gated Recurrent Unit (GRU) networks.

The experimental analysis was conducted in Python using JupyterLab. The Streamlit application presents the resulting data, figures, statistical analyses, and trained models, allowing users to explore the research and perform classification experiments using the saved model weights.

## Research Questions

1. Which recurrent neural network architecture experiences the least performance degradation when sensor observations are missing?
2. Are continuous gaps more detrimental to classification performance than randomly missing observations?
3. Does training with incomplete sensor sequences improve classification performance on previously unseen participants?

## Dataset

The UCI Human Activity Recognition Using Smartphones dataset contains 10,299 windows from 30 participants. Each window contains 128 time steps and nine acceleration and angular velocity channels sampled at 50 Hz over 2.56 seconds. The six activities are walking, walking upstairs, walking downstairs, sitting, standing, and lying down.

The original participant-independent partition was retained: 7,352 development windows from 21 participants and 2,947 test windows from nine participants.

Dataset: https://doi.org/10.24432/C54S4K

## Methodology

The sensor sequences were standardized using development data, with preprocessing fitted only on the appropriate training partition during hyperparameter selection. Randomly missing observations and continuous gaps were simulated at missingness rates of 10%, 25%, 50%, and 75%, alongside complete sequences.

Missing time steps were replaced with zeros after standardization. A binary availability channel distinguished observed from missing measurements.

| Architecture | Hidden Units | Trainable Parameters |
|---|---:|---:|
| SimpleRNN | 64 | 5,254 |
| LSTM | 30 | 5,226 |
| GRU | 35 | 5,151 |

Each architecture was trained using complete sequences or a mixture of 50% complete and 50% incomplete sequences. Five training seeds and five masks per corrupted test condition resulted in 30 final recurrent models and 1,230 RNN evaluations.

Macro F1 was the primary evaluation metric, with accuracy, activity-specific classification performance, and computational efficiency providing additional comparisons. Statistical uncertainty was evaluated using 10,000 paired participant-level bootstrap resamples. Standard and gap-aware support vector machines were included as supporting benchmarks.

## Results

### Complete-Data Performance

| Architecture | Clean-Trained Macro F1 | Gap-Trained Macro F1 |
|---|---:|---:|
| SimpleRNN | 84.05% | 85.53% |
| LSTM | 89.49% | 90.70% |
| GRU | 90.06% | 90.80% |

### Average Performance Degradation

| Architecture | Clean Training | Gap-Augmented Training |
|---|---:|---:|
| SimpleRNN | 20.83 pp | 6.73 pp |
| LSTM | 21.27 pp | 2.28 pp |
| GRU | 21.21 pp | 1.88 pp |

Performance degradation is the absolute reduction in macro F1 relative to complete-data performance, expressed in percentage points.

### Principal Findings

- Clean-trained recurrent architectures exhibited similar average performance degradation; primary pairwise confidence intervals included zero.
- Following gap-augmented training, LSTM and GRU retained more classification performance than SimpleRNN. The difference in degradation between LSTM and GRU was not statistically distinguishable.
- Averaged across clean-trained recurrent architectures, continuous gaps were more damaging at 10% and 25% missingness, while random loss was more damaging at 50% and 75%. The rate-dependent reversal is descriptive.
- Gap-augmented training improved average macro F1 across corrupted test conditions by 18.63 percentage points (95% participant-bootstrap interval: 14.44 to 22.70 percentage points).
- At 75% random missingness, GRU macro F1 increased from 21.80% to 85.33% with augmentation.
- The standard SVM achieved 95.49% classification accuracy on complete observations.

Both the distribution of missing observations and the training strategy influence classification performance. Recurrent gating alone does not establish a robustness advantage.

## Interactive Research Application

The application provides twelve sequential research chapters covering the background, questions, dataset, preprocessing, models, experimental design, results, literature comparisons, and conclusions. The sidebar separates the guided presentation from interactive exploration, model laboratories, and research documentation. Readers can follow the numbered chapters or open individual pages directly.

Independent exploration includes participant and activity selection, sensor traces, model comparisons, confusion matrices, statistical intervals, training histories, and computational benchmarks.

The model laboratory uses the 30 recurrent networks trained during the Jupyter notebook experiments. Users can select held-out sensor windows, change missingness conditions, compare architectures and training strategies, or upload compatible 128 × 9 preprocessed sensor sequences for classification. The laboratory performs inference using saved PyTorch weights. Uploaded sequences are processed temporarily on the server and do not modify the research dataset or repository. Individual predictions illustrate model behavior rather than measure aggregate accuracy, and softmax scores are not calibrated probabilities.

## Repository Structure

| File or Directory | Description |
|---|---|
| `app.py` | Streamlit application and navigation |
| `research.py` | Data loading, preprocessing, masking, and model inference |
| `src/story.py` | Guided research presentation |
| `src/explore.py` | Interactive visualizations and statistical analysis |
| `src/laboratory.py` | Model demonstrations and experimental inference |
| `src/methods.py` | Methodology, references, and research documentation |
| `src/layout.py` | Shared presentation layout |
| `artifacts/` | Notebook outputs, trained models, processed data, and dataset documentation |
| `tests/` | Research integrity and model verification tests |
| `requirements.txt` | Python dependencies |
| `.streamlit/` | Streamlit configuration |

## Running Locally

Python 3.12 is recommended for the Streamlit application.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run the verification tests:

```bash
python -m unittest discover -s tests -v
```

## Reproducibility

The application uses the experimental outputs from research run `057bcb09d71bb44e`. The exported tables, figures, predictions, statistical analyses, checkpoints, and processed arrays are retained in their original form. Interactive visualizations are calculated without modifying the underlying results. The original experiment manifest records 285 files and their checksums.

The application does not require model retraining. Reproducing the complete training experiment requires the original UCI HAR dataset and research Jupyter notebook, maintained separately from this application. The experiment configuration, training histories, and file manifest document the computational research. The recorded code fingerprint represents the protocol version, not a hash of the executed notebook.

## Limitations and Future Work

The study is limited to simulated missingness in preprocessed UCI HAR signals. The 2,947 test windows originate from nine independent participants. Bootstrap intervals are conditional on the trained models and missingness masks. Future research could investigate additional datasets, individual sensor failures, actual acquisition interruptions, interpolation and imputation, missingness-specific recurrent architectures, and generalization to new missingness mechanisms.

## References

- Anguita et al. (2013). [A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf). ESANN, 437–442.
- Reyes-Ortiz et al. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.
- Che et al. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://doi.org/10.1038/s41598-018-24271-9). Scientific Reports, 8, 6085.
- [A Method for Sensor-Based Activity Recognition in Missing Data Scenario](https://doi.org/10.3390/s20143811) (2020). Sensors, 20(14), 3811.
- Xiao et al. (2024). [A hybrid deep approach to recognizing student activity and monitoring health physique based on accelerometer data from smartphones](https://doi.org/10.1038/s41598-024-63934-8). Scientific Reports, 14, 14006.
- Liu et al. (2025). [Assessing the Impact of Sampling Irregularity in Time Series Data: Human Activity Recognition As A Case Study](https://doi.org/10.1109/PerComWorkshops65533.2025.00083). IEEE PerCom Workshops, 311–316.
- Saha et al. (2025). [Activity and Subject Detection for UCI HAR Dataset with & without missing Sensor Data](https://arxiv.org/abs/2505.06730). Preprint.

## Data attribution

The sensor data originate from the UCI HAR dataset cited above. The processed arrays contain standardized signal windows and the original participant and activity labels. The current [UCI dataset listing](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), while the historical dataset README (`artifacts/README.txt`) contains earlier noncommercial-use wording. Both notices are retained for reference. This application is for academic research and demonstration, not commercial or medical use.
