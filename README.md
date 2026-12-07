# Robustness of Recurrent Neural Networks for Human Activity Recognition Under Missing Sensor Data

Brandon Imhof and Michael Odemena  
Data Analytics II (CS 6120), SUNY Old Westbury, Fall 2026

## Research objective

This study compares SimpleRNN, LSTM and GRU for human activity recognition when smartphone motion measurements are missing. The experiment examines the effects of recurrent architecture, missingness severity, temporal distribution of missing observations and training with incomplete sensor sequences.

## Data and methods

The UCI Human Activity Recognition Using Smartphones dataset contains 10,299 windows from 30 participants. Each window consists of 128 time steps and nine preprocessed acceleration and angular velocity channels. The original partition of 21 development and nine test participants is retained. Five development participants are held out during hyperparameter selection.

Random loss and continuous gaps are simulated at 10%, 25%, 50% and 75% missingness, with complete sequences as the reference condition. Missing time steps are zero-filled after training-based standardization, with an additional availability indicator. Models are trained on either complete windows or a mixture of 50% complete and 50% corrupted windows. The three architectures have approximately equal parameter counts.

Five training seeds and five masks per corrupted test condition yield 30 final RNNs and 1,230 RNN evaluations. Macro F1 is the primary metric. Statistical comparisons use 10,000 paired participant-level bootstrap resamples. Standard and gap-aware SVMs provide supporting benchmarks.

## Findings

- Clean-trained models exhibit similar average absolute macro F1 degradation (20.83–21.27 percentage points). The primary pairwise architecture intervals include zero.
- Continuous gaps are more damaging at 10% and 25% missingness, whereas random loss is more damaging at 50% and 75% for clean-trained models.
- Gap-augmented training improves average corrupted-data macro F1 by 18.63 percentage points (95% participant-bootstrap interval: 14.44–22.70).
- At 75% random loss, mean GRU macro F1 increases from 21.80% with clean training to 85.33% with augmentation. Augmented LSTM and GRU exhibit less average absolute degradation than augmented SimpleRNN.
- The original-feature SVM achieves 95.49% accuracy on complete inputs, comparable to the rounded 96% benchmark reported by Anguita et al. (2013). The validation and multiclass procedures differ.

The results indicate that both the training strategy and the temporal arrangement of available measurements influence recognition performance. The study is limited to simulated missingness in preprocessed UCI HAR signals and nine independent test participants. Bootstrap intervals condition on the trained models and masks.

## Application

The Streamlit application includes a dataset explorer, live RNN inference on held-out sensor windows, comparisons of the three research questions, statistical analysis, training histories, computational benchmarks and a literature discussion. The prediction lab can reproduce archived masks or generate new masks for individual demonstrations. SVM results are available for comparison; live inference uses the recurrent networks.

## Repository and deployment

- `app.py`: Streamlit interface
- `research.py`: sensor preprocessing, mask construction and model inference
- `artifacts/`: trained checkpoints, experimental outputs, processed sensor sequences and dataset documentation
- `requirements.txt`: deployment dependencies
- `.streamlit/config.toml`: application configuration

Deploy `app.py` using Python 3.12 on Streamlit Community Cloud. Inference runs on CPU using the saved PyTorch parameters. The training environment and experimental configuration are documented in `outputs.zip`. The application supports inference and examination of the results; reproducing the original training also requires the research notebook and original UCI dataset.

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
