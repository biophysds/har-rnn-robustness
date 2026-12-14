# Robustness of Recurrent Neural Networks for Human Activity Recognition Under Missing Sensor Data

Brandon Imhof and Michael Odemena  
Data Analytics II (CS 6120), SUNY Old Westbury, Fall 2026

[Live research application](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/)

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

The application is both a guided research presentation and an independent interactive study. Twelve numbered chapters cover the motivation, questions, dataset, preprocessing, models, experimental design, three research questions, literature comparison and conclusions. Each chapter has a direct URL using `?chapter=` and Previous/Next navigation. Independent exploration includes dataset windows, model performance, activity errors, statistical contrasts and computational benchmarks.

The guided laboratory uses selected held-out examples and original test masks, including a case where augmentation improves classification and a case where the augmented model fails. The custom laboratory accepts held-out windows or a compatible 128 × 9 CSV before standardization. It compares actual predictions from the six architecture/training combinations at the selected seed. Uploaded CSVs are processed temporarily by the server; no training, repository writes or external API calls occur. Softmax scores are not calibrated probabilities. Individual examples do not measure aggregate accuracy.

### Presentation links

| PowerPoint topic | Chapter |
|---|---|
| Title and overview | [Overview](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=overview) |
| Introduction | [Background](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=background) |
| Questions and hypotheses | [Questions](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=questions) |
| Dataset and EDA | [Dataset](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=dataset) |
| Preprocessing | [Preprocessing](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=preprocessing) |
| Models | [Models](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=models) |
| Experimental design | [Methodology](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=methodology) |
| RQ1 | [Architecture robustness](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=rq1) |
| RQ2 | [Missingness patterns](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=rq2) |
| RQ3 | [Gap-augmented training](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=rq3) |
| Published comparisons | [Literature comparison](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=comparison) |
| Conclusions | [Conclusions](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=conclusions) |
| Demonstration | [Guided lab](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=guided-lab) |
| References | [References and reproducibility](https://har-rnn-robustness-te3vnozbmymrpouxqhcmir.streamlit.app/?chapter=references) |

## Repository and deployment

- `app.py`: navigation and application entry point
- `research.py`: data loading, mask construction and inference
- `src/story.py`: guided research chapters
- `src/explore.py`: exploratory charts, statistical analysis and benchmarks
- `src/laboratory.py`: guided and custom inference
- `src/methods.py`: methods, references, artifact library and integrity checks
- `artifacts/`: original output archive, checkpoints, processed sequences and dataset documentation
- `tests/test_research.py`: artifact and inference checks
- `requirements.txt`, `.streamlit/config.toml`: deployment configuration

Deploy `app.py` with Python 3.12 on Streamlit Community Cloud. For local execution:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run research checks with `python -m unittest discover -s tests -v`. The training environment and deployed inference environment differ; the inference checks compare predictions against the saved experiment.

## Research integrity and reproducibility

The application uses run `057bcb09d71bb44e`. The original `outputs.zip`, `checkpoints.zip`, processed arrays and dataset documentation remain unchanged. The original notebook's 285-entry manifest is checked at application startup. Additional charts and relative-loss ratios are derived in memory, not written to the research files. The archive allows downloading individual original files and full original archives. The original SVM checkpoints are included, but live inference is limited to the RNNs. The full original source dataset and executed training notebook are maintained separately; reproducing training requires both. The stored code fingerprint records the protocol version, not the executed notebook's hash.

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
