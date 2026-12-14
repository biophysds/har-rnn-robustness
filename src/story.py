"""Guided research chapters based on the completed HAR experiment."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import research as r
from src.explore import chart, show_table, percent, overview as research_overview
from src.layout import heading, takeaway, table_details

CHAPTERS = [
    ('overview', 'Research overview'), ('background', 'Background and literature'),
    ('questions', 'Research questions'), ('dataset', 'Dataset and descriptive analysis'),
    ('preprocessing', 'Preprocessing and missingness'), ('models', 'Machine learning models'),
    ('methodology', 'Experimental methodology'), ('rq1', 'RQ1 — Architecture robustness'),
    ('rq2', 'RQ2 — Missingness patterns'), ('rq3', 'RQ3 — Gap-augmented training'),
    ('comparison', 'Comparison with published research'), ('conclusions', 'Conclusions and future work'),
]
LABEL = {'clean': 'Clean-trained', 'augmented': 'Gap-trained'}
REFERENCES = '''- Anguita et al. (2013). [A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf). ESANN, 437–442.
- Reyes-Ortiz et al. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.
- Che et al. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://doi.org/10.1038/s41598-018-24271-9). Scientific Reports, 8, 6085.
- [A Method for Sensor-Based Activity Recognition in Missing Data Scenario](https://doi.org/10.3390/s20143811) (2020). Sensors, 20(14), 3811.
- Xiao et al. (2024). [A hybrid deep approach to recognizing student activity and monitoring health physique based on accelerometer data from smartphones](https://doi.org/10.1038/s41598-024-63934-8). Scientific Reports, 14, 14006.
- Liu et al. (2025). [Assessing the Impact of Sampling Irregularity in Time Series Data: Human Activity Recognition As A Case Study](https://doi.org/10.1109/PerComWorkshops65533.2025.00083). IEEE PerCom Workshops, 311–316.
- Saha et al. (2025). [Activity and Subject Detection for UCI HAR Dataset with & without missing Sensor Data](https://arxiv.org/abs/2505.06730). Preprint.'''


def link(slug, label):
    st.markdown(f'[{label}](?chapter={slug})')


def original_figure(name, explanation):
    path = 'outputs/figures/' + name + '.png'
    with st.expander('Original research figure: ' + name.replace('_', ' ')):
        st.image(r.read_member(path), caption=explanation, use_container_width=True)
        st.download_button('Download original figure', r.read_member(path), name+'.png', 'image/png', key='fig_'+name)


def section(title, subtitle):
    heading(title, subtitle)


def overview():
    research_overview()
    st.subheader('How to read this study')
    st.write('The twelve numbered chapters follow the scientific presentation in order. Each chapter explains the question, the method, the results and their interpretation. Use Previous and Next, or go directly to a section. The exploration and laboratory pages support independent investigation without changing the research results.')
    a,b,c=st.columns(3)
    a.markdown('**Follow the presentation**  \n[Background](?chapter=background) · [Research questions](?chapter=questions) · [Experimental methodology](?chapter=methodology)')
    b.markdown('**Inspect the evidence**  \n[Architecture robustness](?chapter=rq1) · [Missingness patterns](?chapter=rq2) · [Augmentation](?chapter=rq3)')
    c.markdown('**Try the trained models**  \n[Guided demonstration](?chapter=guided-lab) · [Custom laboratory](?chapter=lab) · [Dataset explorer](?chapter=data-explorer)')
    st.markdown('[Conclusions and future work](?chapter=conclusions) · [References and reproducibility](?chapter=references)')


def background():
    section('Recognizing activity from incomplete motion signals', 'Introduction · Scientific motivation')
    st.subheader('Scientific motivation')
    st.markdown('''Human activity recognition (HAR) assigns an activity label to a sequence of motion measurements. A smartphone accelerometer measures acceleration, while its gyroscope measures angular velocity. These signals can distinguish activities such as walking, sitting and standing.

Sensor measurements are not always available. Interruptions in acquisition, transmission or storage can remove observations from a time series. A classifier that performs well on complete measurements may be unreliable when part of a sequence is absent. The research question is therefore not just how accurately a model classifies activities, but how much performance it retains when observations are missing.

### Research foundations
**Anguita et al. (2013)** established the UCI HAR benchmark using engineered features and a support vector machine. Their work motivates the dataset and complete-data baseline.

**Liu et al. (2025)** examined irregular sampling and random observation loss in HAR. Their work motivates testing degradation under missing measurements. Our experiment adds a matched comparison with contiguous gaps and changes the training procedure.

**Che et al. (2018)** describes recurrent models with explicit missingness information. **Saha et al. (2025)** investigates LSTM and imputation on UCI HAR (preprint). The 2020 missing-data HAR study provides precedent for training classifiers with missing observations; Xiao et al. (2024) provides context for recurrent HAR models.

Our contribution is a controlled empirical comparison, not a new recurrent architecture or an algorithm that reconstructs missing sensor values.''')
    link('comparison','Read the detailed published research comparisons')
    link('references','Full references')


def questions():
    section('Research questions and hypotheses', 'Three questions established before the experiment')
    questions_table = pd.DataFrame([
        ('RQ1','Which of SimpleRNN, LSTM and GRU loses the least performance?','Gated networks experience less degradation.','Average absolute macro F1 loss; paired architecture contrasts.'),
        ('RQ2','Are continuous gaps more harmful than random loss at equal rates?','Continuous gaps cause greater degradation.','Random minus continuous macro F1 at matched rates.'),
        ('RQ3','Does training with missing data improve recognition on unseen participants?','Gap-augmented training improves robustness.','Augmented minus clean-trained macro F1 under corrupted conditions.'),
    ],columns=['Question','Research question','Hypothesis','Evaluation'])
    for question_id, question, hypothesis, evaluation in questions_table.itertuples(index=False, name=None):
        st.subheader(question_id + ' · ' + question)
        st.markdown('**Hypothesis:** ' + hypothesis)
        st.write('Evaluation: ' + evaluation)
    table_details('Research question summary', questions_table, show_table)
    st.write('Complete sequences provide a reference for measuring degradation. The primary metric is macro F1; accuracy, class-specific results and computational costs are secondary. The test participants remain independent of training and model selection.')
    for slug,label in [('rq1','RQ1 results'),('rq2','RQ2 results'),('rq3','RQ3 results')]: link(slug,label)


def dataset():
    section('Understanding the dataset', 'UCI Human Activity Recognition Using Smartphones')
    st.subheader('Data source and signal structure')
    st.markdown('''The original study recorded 30 volunteers aged 19–48 performing six activities with a waist-mounted Samsung Galaxy S II. The original files are plain text: separate inertial signal matrices, participant IDs, activity labels and a 561-feature engineered representation. Each preprocessed sequence contains 128 readings at 50 Hz (2.56 seconds); adjacent windows overlap by 50%.

The nine channels are three axes each of body acceleration, total acceleration and angular velocity. Acceleration is originally measured in units of gravitational acceleration (g); angular velocity is in radians per second. The body component separates motion from gravity using the original study's filtering. This experiment uses those preprocessed sequences, not unfiltered phone logs.''')
    d=r.table('dataset_summary'); table_details('Dataset dimensions and summary', d, show_table)
    st.write('The official split places 21 participants in development and nine in testing. During tuning, five development participants are held out. The final models use all 21 development participants; no test participant is used for training or standardization.')
    st.subheader('Exploratory analysis')
    a=r.table('activity_distribution'); chart(px.bar(a.melt(id_vars='activity',value_vars=['development','test'],var_name='Partition',value_name='Windows'),x='activity',y='Windows',color='Partition',barmode='stack',title='Activity distribution',labels={'activity':'Activity'}))
    table_details('Activity counts by partition', a, show_table)
    st.write(f'All six classes are represented; total class counts range from {a.total.min():,} to {a.total.max():,}. The original dataset has no reported missing observations. Macro F1 gives each activity equal weight instead of letting more frequent classes dominate.')
    original_figure('F03_acceleration','Representative acceleration traces from the completed experiment.')
    original_figure('F04_gyroscope','Representative angular velocity traces from the completed experiment.')
    original_figure('F02_participant_distribution','Participant distribution across the original partitions.')
    link('data-explorer','Interact with real sensor windows and descriptive statistics')
    st.markdown('[Original dataset and documentation](https://doi.org/10.24432/C54S4K)')


def preprocessing():
    section('Preparing incomplete sensor sequences', 'Training-only standardization and controlled missingness')
    st.markdown('''**1. Validate and assemble:** load all nine inertial channels, labels and participant identifiers; check shapes, finite values and disjoint participants.

**2. Standardize:** subtract the training mean and divide by the training standard deviation per channel. Tuning uses its training subset statistics; final inference uses the saved full-development statistics.

**3. Simulate missing time steps:** remove all nine channels together at selected times. Random loss chooses individual positions without replacement; continuous loss removes one contiguous interval. Complete sequences and four nonzero rates (10, 25, 50 and 75%) are evaluated.

**4. Represent unavailable observations:** set missing standardized values to zero, and append a binary availability indicator (1 observed, 0 missing). A 128 × 9 sequence becomes 128 × 10. This is not reconstruction or interpolation.''')
    st.subheader('Interactive missingness illustration')
    rate=st.select_slider('Missing time steps (%)',options=[0,10,25,50,75],value=25,key='prep_rate')
    masks=[]
    for pattern in ['random','continuous']:
        mask=r.create_mask(pattern,rate,1021)
        masks.append(mask.astype(int))
    f=go.Figure(go.Heatmap(z=masks,x=np.arange(128),y=['Random loss','Continuous gap'],zmin=0,zmax=1,colorscale=[[0,'#d99a48'],[.499,'#d99a48'],[.5,'#4477aa'],[1,'#4477aa']],showscale=False,hovertemplate='Step %{x}<br>%{y}<br>Observed: %{z}<extra></extra>'))
    f.update_layout(title='Same number of available time steps, different arrangement',xaxis_title='Time-step index'); chart(f,230)
    st.caption(f'Illustrative masks generated in memory: {int(masks[0].sum())} observed and {128-int(masks[0].sum())} missing steps per sequence. Orange = missing; blue = observed. The archived test masks are retained unchanged.')
    original_figure('F05_random_loss','Original random-loss example.')
    original_figure('F06_continuous_gap','Original contiguous-gap example.')
    link('lab','Explore actual archived or newly simulated masks with the trained models')


def models():
    section('Machine learning techniques', 'Recurrent architectures and non-recurrent benchmarks')
    st.subheader('Recurrent network architecture')
    st.markdown('''A recurrent network processes a sequence step by step, updating a hidden state. The final hidden state represents information from the sequence and is passed to a six-class linear classifier.

- **SimpleRNN:** updates one hidden state using a tanh transformation of the current input and previous hidden state.
- **LSTM:** uses a separate cell state and input, forget and output gates to regulate memory.
- **GRU:** uses reset and update gates to control the hidden state, without a separate cell state.

The models use one recurrent layer, dropout and a six-class linear output. The numbers of hidden units differ so that trainable parameter counts are approximately equal; this controls model size but does not guarantee equal capacity.''')
    st.subheader('Matched model sizes')
    d=r.table('model_configurations'); table_details('Model configuration table', d, show_table); chart(px.bar(d,x='architecture',y='parameters',color='architecture',color_discrete_map=r.COLORS,range_y=[0,6000],title='Comparable parameter counts'))
    st.markdown('''### Supporting SVM models
The standard radial-basis-function SVM uses the original 561 engineered features on complete observations. The gap-aware SVM uses observed-value summaries (mean, standard deviation, minimum, maximum, median, interquartile range and RMS per channel) and three mask summaries. It provides a non-recurrent comparison on incomplete inputs.

### Software
Python and JupyterLab support the experiment; NumPy and pandas handle data, PyTorch implements the recurrent models, scikit-learn provides SVMs and metrics, and Matplotlib creates the original figures. Streamlit and Plotly present the results and provide live inference.''')
    link('training','Inspect tuning, convergence and computational benchmarks')


def methodology():
    section('Experimental design', 'Repeated experiments with independent participants')
    st.subheader('Training and model selection')
    st.markdown('''**Training design:** three architectures × two strategies × five seeds = 30 final recurrent networks. Clean training uses complete windows; gap-augmented training uses a 50/50 mixture of complete and corrupted windows each epoch, with the original epoch size. Missingness is simulated during training, not by modifying the original dataset.

**Model selection:** the same architecture-specific settings are selected across both strategies using development-participant validation. Adam, cross-entropy, batch size 64 and gradient clipping are used. The tuning grid varies learning rate and dropout, with a maximum of 100 epochs and patience 12. Final models are retrained on all development participants for the selected epoch counts.''')
    locked=r.metadata('locked_rnn_settings')['settings']; show_table(pd.DataFrame.from_dict(locked,orient='index').rename_axis('Architecture').reset_index())
    st.subheader('Held-out testing and statistical evaluation')
    st.markdown('''**Evaluation:** each final model predicts 2,947 held-out windows with one complete condition and eight corrupted conditions (two patterns × four rates), five masks for each corrupted condition. Identical masks are used across models. There are 41 evaluations per model, 1,230 RNN evaluations and 3,624,810 RNN predictions; seven SVMs add 247 evaluations.

**Metrics:** accuracy is the fraction of correct activity labels; macro F1 averages each class's harmonic mean of precision and recall. Absolute degradation is clean macro F1 minus corrupted macro F1. Relative loss divides that difference by clean macro F1. Percentage points measure differences between percentages.

**Uncertainty:** 10,000 paired bootstrap resamples of nine test participants preserve within-participant dependence and compare models on the same sampled participants. The three primary RQ1 comparisons have Bonferroni-adjusted intervals. The intervals are conditional on the trained models and generated masks; repeated windows, seeds and masks are not independent participants.''')
    link('statistics','Inspect confidence intervals and leave-one-participant-out sensitivity')
    link('methods','View the code walkthrough and reproducibility information')


def rq1():
    section('RQ1 · Which recurrent architecture is most robust?', 'Hypothesis: LSTM and GRU experience less degradation than SimpleRNN')
    takeaway('Without augmentation, no primary comparison establishes an architecture advantage. After augmentation, LSTM and GRU lose less performance than SimpleRNN.')
    st.subheader('Experimental evidence')
    d=percent(r.table('architecture_average_degradation'),['average_degradation','average_corrupted_f1','clean_f1']); d['Training']=d.strategy.map(LABEL)
    chart(px.bar(d,x='architecture',y='average_degradation',color='Training',barmode='group',labels={'average_degradation':'Average macro F1 loss (pp)','architecture':'Architecture'},title='Average degradation across eight corrupted conditions'))
    show_table(d[['architecture','Training','clean_f1','average_corrupted_f1','average_degradation']].rename(columns={'clean_f1':'Complete F1 (%)','average_corrupted_f1':'Corrupted F1 (%)','average_degradation':'Loss (pp)'}))
    st.subheader('Statistical comparisons')
    p=r.table('primary_contrasts','statistical_analysis'); show_table(percent(p[p.category=='RQ1'][['contrast','estimate','ci95_low','ci95_high','ci_adjusted_low','ci_adjusted_high']],['estimate','ci95_low','ci95_high','ci_adjusted_low','ci_adjusted_high']))
    st.caption('Contrast estimates and intervals in percentage points.')
    s=r.table('secondary_contrasts','statistical_analysis'); show_table(percent(s[s.category=='RQ1_secondary'][['contrast','estimate','ci95_low','ci95_high']],['estimate','ci95_low','ci95_high']))
    st.subheader('Interpretation and hypothesis assessment')
    st.markdown('''**Finding:** the three clean-trained networks lose approximately 21 percentage points on average. All primary pairwise intervals include zero, including after adjustment. This is insufficient evidence of a difference in absolute degradation, not proof of equivalence. With augmentation, LSTM and GRU lose less than SimpleRNN in the secondary comparisons; the LSTM–GRU interval includes zero.

**Hypothesis assessment:** not supported in the primary clean-trained analysis; partially supported in the secondary augmented comparisons. Gating does not by itself guarantee robustness. These findings motivate investigating the training strategy rather than architecture alone.''')
    original_figure('F12_average_degradation','Original architecture degradation comparison.')
    link('performance','Explore robustness curves and architecture comparisons')


def rq2():
    section('RQ2 · Does the arrangement of missing observations matter?', 'Hypothesis: continuous gaps are more damaging than random loss')
    takeaway('The average pattern reverses at higher missingness rates for clean-trained models. Individual architectures differ.')
    st.subheader('Experimental evidence')
    d=r.table('missingness_pattern_comparison'); strategy=st.radio('Training strategy',r.STRATEGIES,format_func=LABEL.get,horizontal=True,key='story_rq2_training'); q=d[d.strategy==strategy].copy(); q['Difference (pp)']=100*q.random_minus_continuous
    g=q.groupby('rate',as_index=False)['Difference (pp)'].mean(); fig=px.bar(g,x='rate',y='Difference (pp)',title='Average across the three architectures',labels={'rate':'Missing time steps (%)'}); fig.add_hline(y=0,line_dash='dash'); chart(fig)
    f=px.line(q,x='rate',y='Difference (pp)',color='architecture',markers=True,color_discrete_map=r.COLORS,labels={'rate':'Missing time steps (%)'},title='Individual architecture differences'); f.add_hline(y=0,line_dash='dash'); chart(f)
    p=r.table('primary_contrasts','statistical_analysis').query('category=="RQ2"').iloc[0]
    st.metric('Primary clean-trained contrast',f'{p.estimate*100:+.2f} pp'); st.caption(f'95% interval: {p.ci95_low*100:.2f} to {p.ci95_high*100:.2f} pp. Negative means random loss is more damaging.')
    st.subheader('Interpretation and hypothesis assessment')
    st.markdown('''**Finding:** averaging clean-trained architectures, continuous gaps are more damaging at 10% and 25%, but random loss is more damaging at 50% and 75%. Individual architecture patterns differ, so this is not a universal crossover. The overall primary contrast excludes zero. The rate-dependent reversal is descriptive; a formal interaction test was not part of the original analysis.

One possible explanation is that a continuous gap can leave longer uninterrupted motion segments while severe random loss fragments observations throughout the sequence. This mechanism was not directly tested.

**Hypothesis assessment:** not supported overall. Our findings extend Liu et al. (2025) by comparing two temporal patterns at matched missingness rates.''')
    original_figure('F13_pattern_difference','Original random-minus-continuous comparison.')
    link('guided-lab','Compare actual random and continuous masks on the same recording')


def rq3():
    section('RQ3 · Can training with gaps improve recognition?', 'Hypothesis: augmentation improves performance on unseen participants')
    takeaway('Training with gaps improves average macro F1 across corrupted test conditions.')
    st.subheader('Experimental evidence')
    p=r.table('primary_contrasts','statistical_analysis').query('category=="RQ3"').iloc[0]
    a,b=st.columns(2); a.metric('Mean improvement',f'{p.estimate*100:+.2f} pp'); b.metric('95% participant interval',f'{p.ci95_low*100:.2f} to {p.ci95_high*100:.2f} pp')
    s=r.table('performance_summary'); arch=st.selectbox('Architecture',r.ARCHS,index=2,key='story_rq3_arch'); pat=st.radio('Pattern',['random','continuous'],horizontal=True,key='story_rq3_pattern'); q=s[(s.architecture==arch)&s.pattern.isin(['clean',pat])].copy(); q['Macro F1 (%)']=q.macro_f1*100; q['Training']=q.strategy.map(LABEL)
    chart(px.line(q.sort_values('rate'),x='rate',y='Macro F1 (%)',color='Training',markers=True,range_y=[0,100],labels={'rate':'Missing time steps (%)'},title=f'{arch}: clean versus gap-trained'))
    d=r.table('augmentation_comparison'); d=d[d.rate>0].copy(); d['Gain (pp)']=100*d.augmented_minus_clean
    chart(px.line(d,x='rate',y='Gain (pp)',color='architecture',facet_col='pattern',markers=True,color_discrete_map=r.COLORS,labels={'rate':'Missing steps (%)'},title='Augmentation gains across all corrupted conditions'),430)
    severe=s[(s.architecture.isin(r.ARCHS))&(s.pattern=='random')&(s.rate==75)].copy(); show_table(percent(severe[['architecture','strategy','macro_f1','accuracy']],['macro_f1','accuracy']).rename(columns={'macro_f1':'Macro F1 (%)','accuracy':'Accuracy (%)'}))
    st.subheader('Interpretation and hypothesis assessment')
    st.markdown('''**Finding:** all 24 architecture-specific corrupted conditions improve on average. At 75% random loss, augmented GRU retains 85.33% macro F1, compared with 21.80% for clean-trained GRU. No reduction in average complete-data performance is observed. The primary augmentation contrast excludes zero.

**Hypothesis assessment:** supported. Conventional recurrent networks can improve recognition without reconstructing missing measurements or introducing a new architecture. The study generalizes to held-out participants and mask realizations within the investigated mechanisms, not to every possible sensor failure.''')
    original_figure('F15_augmentation_curves','Original augmentation curves.')
    link('guided-lab','See the actual saved models classify an incomplete sensor window')


def comparison():
    section('Relationship to published research', 'Comparable benchmarks and contextual comparisons')
    st.subheader('Comparable benchmark: UCI HAR')
    st.markdown('''Anguita et al. (2013) provides the strongest numerical benchmark because the original SVM uses the same dataset, official test partition and engineered features. Our RBF SVM uses participant-based validation and one-versus-one multiclass classification, rather than their ten-fold validation and one-versus-all formulation. The result is comparable, not an exact replication.''')
    s=r.table('performance_summary'); q=s[s.rate==0].copy(); show_table(percent(q[['architecture','strategy','accuracy','macro_f1']],['accuracy','macro_f1']).rename(columns={'accuracy':'Accuracy (%)','macro_f1':'Macro F1 (%)'}))
    own=float(q[q.architecture=='SVM-original'].accuracy.iloc[0])*100
    st.write(f'Anguita et al. report approximately 96% accuracy (96.37% calculated from their published confusion matrix). Our SVM achieves {own:.2f}%.')
    st.subheader('Published comparisons and protocol differences')
    show_table(pd.DataFrame([
        ('Anguita et al. (2013)','SVM; 561 features','96% reported','Comparable SVM benchmark; validation differs'),
        ('Liu et al. (2025)','Hybrid/continuous-time models; other HAR datasets','Not directly comparable','Supports random-loss degradation; extends to contiguous gaps and augmentation'),
        ('Xiao et al. (2024)','Optimized bidirectional LSTM','97.56% reported for UCI HAR','Context only; different architecture and protocol'),
        ('Saha et al. (2025), preprint','LSTM and imputation','93.89% reported','Context only; feature representation and missingness differ'),
        ('Che et al. (2018)','GRU-D','Not directly comparable','Precedent for missingness indicators; GRU-D not implemented'),
        ('Missing-data HAR study (2020)','Feature-based classifiers','Not directly comparable','Precedent for training on incomplete observations'),
    ],columns=['Study','Method','Complete-data accuracy','Relationship to this study']))
    st.write('The published deep models use different capacities, inputs or validation procedures. Our experiment does not establish superiority over them. The objective is controlled robustness, not maximum complete-data accuracy.')
    d=r.table('architecture_average_degradation').copy(); d['Relative loss (%)']=100*d.average_degradation/d.clean_f1; d['Training']=d.strategy.map(LABEL); chart(px.bar(d,x='architecture',y='Relative loss (%)',color='Training',barmode='group',title='Supplementary relative-loss comparison'))
    st.caption('Liu et al. use relative loss. Here the ratio is computed from the mean corrupted and corresponding mean clean macro F1. It is descriptive and no additional confidence intervals were calculated. Original primary analyses use absolute loss.')
    link('references','Read the cited publications')


def conclusions():
    section('Conclusions and future work', 'Findings, limitations, technical challenges and lessons')
    st.markdown('''### Scientific conclusions
1. Clean-trained models exhibit similar average absolute degradation; the primary intervals do not establish an advantage from gating alone. Following augmentation, LSTM and GRU retain more performance than SimpleRNN.
2. Missingness severity and temporal arrangement both matter. Averaged across clean-trained architectures, the relative harm of random and continuous loss reverses at higher missingness.
3. Gap-augmented training substantially improves classification of incomplete sequences on unseen participants, without an observed reduction in mean complete-data performance. GRU has the highest descriptive average corrupted F1; its degradation advantage over LSTM is not statistically distinguishable.

### Technical challenges and lessons
Preventing participant leakage required independent splits and training-only standardization. Matching parameter counts, masks and tuning budgets made architecture comparisons more interpretable. The extensive repeated evaluation required pretraining and saving checkpoints; the original CPU timings do not represent universal model speed. A high complete-data score does not guarantee robustness. Feature-based SVMs remain competitive and should not be dismissed.

### Limitations
Only nine independent test participants are available; overlapping windows are correlated. Missingness is simulated after filtering, removes all channels together and is independent of activity. The clean-trained availability indicator is constant during training, so augmentation changes exposure to both gaps and indicator variation. Parameter matching does not equalize representational capacity. Bootstrap intervals condition on models and masks. No actual sensor failures, new missingness mechanisms, interpolation or GRU-D were evaluated directly.

### Future work
Compare imputation and GRU-D under matched protocols, ablate the availability flag, investigate individual sensor failure and pre-filtering interruptions, and validate on additional datasets. Formal interaction and relative-loss uncertainty analyses are potential supplementary work. The present results provide a foundation for Research Day / GradCon 2027, not a validated medical or real-time monitoring product.''')
    link('archive','Original results and trained model archive'); link('references','References and reproducibility')


VIEWS = dict(zip([p[0] for p in CHAPTERS],[overview,background,questions,dataset,preprocessing,models,methodology,rq1,rq2,rq3,comparison,conclusions]))
