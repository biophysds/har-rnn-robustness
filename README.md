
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

The research uses the UCI Human Activity Recognition Using Smartphones dataset.

- 30 participants
- 10,299 sensor windows
- 128 time steps per window
- Nine acceleration and angular velocity channels
- Sampling frequency of 50 Hz
- Window duration of 2.56 seconds

The six activity classes are:

- Walking
- Walking upstairs
- Walking downstairs
- Sitting
- Standing
- Lying down

The original participant-independent dataset partition was retained, consisting of 7,352 development windows from 21 participants and 2,947 test windows from nine participants.

Dataset: https://doi.org/10.24432/C54S4K

## Methodology

The sensor sequences were standardized using development data, with preprocessing fitted only on the appropriate training partition during hyperparameter selection. Randomly missing observations and continuous gaps were simulated at missingness rates of 10%, 25%, 50%, and 75%.

Missing time steps were replaced with zeros after standardization, and an additional binary availability channel was included to distinguish observed and missing measurements.

Three recurrent architectures with approximately equal parameter counts were evaluated:

| Architecture | Hidden Units | Trainable Parameters |
|---|---:|---:|
| SimpleRNN | 64 | 5,254 |
| LSTM | 30 | 5,226 |
| GRU | 35 | 5,151 |

Each architecture was evaluated using two training strategies:

- Clean training: complete sensor sequences.
- Gap-augmented training: a mixture of complete and incomplete sensor sequences.

The experiment included five training seeds and five missingness masks per corrupted test condition, resulting in 30 trained recurrent models and 1,230 RNN evaluations.

Macro F1 was the primary evaluation metric, with accuracy, activity-specific classification performance, and computational efficiency providing additional comparisons. Statistical uncertainty was evaluated using 10,000 paired participant-level bootstrap resamples.

Standard and gap-aware support vector machines were included as supporting benchmarks.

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

Performance degradation is measured as the absolute reduction in macro F1 relative to complete-data performance, expressed in percentage points.

### Principal Findings

- Clean-trained recurrent architectures exhibited similar average performance degradation.
- Following gap-augmented training, LSTM and GRU retained more classification performance than SimpleRNN.
- Continuous gaps were more damaging on average at lower missingness rates, while random loss was more damaging at higher missingness rates across the clean-trained recurrent models.
- Gap-augmented training improved average macro F1 across corrupted test conditions by 18.63 percentage points, with a 95% participant-bootstrap confidence interval of 14.44 to 22.70 percentage points.
- At 75% random missingness, GRU macro F1 increased from 21.80% to 85.33% with gap-augmented training.
- The standard SVM achieved 95.49% classification accuracy on complete observations.

The results indicate that recurrent architecture alone does not determine robustness. Both the distribution of missing observations and the training strategy influence classification performance.

## Interactive Research Application

The Streamlit application provides a guided presentation of the research alongside independent exploratory and experimental tools.

### Research Presentation

- Background and literature review
- Research questions and hypotheses
- Dataset description and exploratory analysis
- Data preprocessing and missingness simulation
- Recurrent network architectures
- Experimental methodology
- Research results and statistical analysis
- Comparison with published research
- Conclusions, limitations, and future work

### Interactive Exploration

- Participant and activity selection
- Acceleration and gyroscope signal visualization
- Model performance comparisons
- Random and continuous missingness comparisons
- Confusion matrices and activity-specific classification metrics
- Statistical confidence intervals
- Training histories and computational benchmarks

### Model Laboratory

The model laboratory uses the 30 recurrent networks trained during the Jupyter notebook experiments.

Users can select held-out sensor windows, modify missingness conditions, compare recurrent architectures and training strategies, or upload compatible sensor sequences for classification.

The laboratory performs inference using the saved PyTorch model weights. Uploaded sensor sequences are processed temporarily and do not modify the research dataset or repository.

## Repository Structure

| File or Directory | Description |
|---|---|
| `app.py` | Streamlit application and navigation |
| `research.py` | Data loading, preprocessing, missingness simulation, and model inference |
| `src/story.py` | Guided research presentation |
| `src/explore.py` | Interactive visualizations and statistical analysis |
| `src/laboratory.py` | Model demonstrations and experimental inference |
| `src/methods.py` | Methodology, references, and research documentation |
| `artifacts/` | Notebook outputs, trained models, processed datasets, and dataset documentation |
| `tests/` | Research integrity and model verification tests |
| `requirements.txt` | Python dependencies |
| `.streamlit/` | Streamlit configuration |

## Running Locally

Python 3.12 is recommended for the Streamlit application.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run app.py
```

Run the verification tests:

```bash
python -m unittest discover -s tests -v
```

## Reproducibility

The application uses the experimental outputs from research run `057bcb09d71bb44e`.

The exported research tables, figures, predictions, statistical analyses, model checkpoints, and processed sensor arrays are retained in their original form. Interactive visualizations are generated from these files without altering the original experimental results.

The application does not require model retraining. Reproducing the complete training experiment requires the original UCI HAR dataset and the research Jupyter notebook, which are maintained separately from this application.

The exported experiment configuration, training histories, and file manifest provide additional documentation of the computational research.

## Limitations and Future Work

The study is limited to simulated missingness in previously processed smartphone sensor signals from the UCI HAR dataset.

Although the test partition contains 2,947 windows, these observations originate from only nine independent participants. Bootstrap confidence intervals are conditional on the trained models and missingness masks used in the experiment.

Future research could investigate:

- Additional human activity recognition datasets.
- Missingness affecting individual sensor channels.
- Actual sensor acquisition failures.
- Alternative interpolation and imputation techniques.
- Recurrent architectures designed specifically for incomplete time-series data.
- Generalization to additional missingness patterns.

## References

- Anguita et al. (2013). [A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf). ESANN, 437–442.
- Reyes-Ortiz et al. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.
- Che et al. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://doi.org/10.1038/s41598-018-24271-9). Scientific Reports, 8, 6085.
- [A Method for Sensor-Based Activity Recognition in Missing Data Scenario](https://doi.org/10.3390/s20143811) (2020). Sensors, 20(14), 3811.
- Xiao et al. (2024). [A Hybrid Deep Approach to Recognizing Student Activity and Monitoring Health Physique Based on Accelerometer Data from Smartphones](https://doi.org/10.1038/s41598-024-63934-8). Scientific Reports, 14, 14006.
- Liu et al. (2025). [Assessing the Impact of Sampling Irregularity in Time Series Data: Human Activity Recognition As A Case Study](https://doi.org/10.1109/PerComWorkshops65533.2025.00083). IEEE PerCom Workshops, 311–316.
- Saha et al. (2025). [Activity and Subject Detection for UCI HAR Dataset with & without Missing Sensor Data](https://arxiv.org/abs/2505.06730). Preprint.

## Data Attribution

The sensor data originate from the [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

The current UCI dataset listing specifies the Creative Commons Attribution 4.0 International license (CC BY 4.0). The original dataset documentation, including its historical usage terms, is retained in `artifacts/README.txt`.

This repository is intended for academic research and demonstration.
