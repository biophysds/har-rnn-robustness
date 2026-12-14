from pathlib import Path
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import research as r
from src.layout import heading, table_details

CFG = r.metadata('experiment_config')
QC = r.metadata('quality_control')
SEEDS = CFG['settings']['train_seeds']
RATES = [0] + CFG['settings']['rates']
LABEL = {'clean': 'Clean-trained', 'augmented': 'Gap-trained'}


def chart(fig, height=390):
    fig.update_layout(height=height, margin=dict(l=25, r=25, t=90, b=45),
                      legend_title_text='', font=dict(size=13),
                      title=dict(x=0.02, xanchor='left'),
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0, xanchor='left'),
                      colorway=['#4477AA', '#228833', '#AA3377', '#CC8844'])
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True)


def show_table(frame):
    st.dataframe(frame, hide_index=True, use_container_width=True)


def percent(frame, cols):
    out = frame.copy()
    for col in cols:
        if col in out:
            out[col] = (100 * out[col]).round(2)
    return out


def header(title, desc):
    heading(title, desc)


def signal_plot(z, mask):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=['Body acceleration', 'Angular velocity', 'Total acceleration'])
    t = np.arange(128) / 50
    for group in range(3):
        for axis, color in enumerate(['#4477AA', '#228833', '#AA3377']):
            y = np.where(mask, z[:, group * 3 + axis], np.nan)
            fig.add_trace(go.Scatter(x=t, y=y, mode='lines+markers', marker_size=3, line_color=color, name='XYZ'[axis], legendgroup='XYZ'[axis], showlegend=group==0, connectgaps=False), row=group+1, col=1)
        fig.update_yaxes(title_text='Standardized', row=group+1, col=1)
    edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
    for a, b in edges.reshape(-1, 2):
        fig.add_vrect(x0=(a-.5)/50, x1=(b-.5)/50, fillcolor='#E6A23C', opacity=.22, line_width=0, row='all', col=1)
    fig.update_xaxes(title_text='Time (s)', row=3, col=1)
    chart(fig, 620)
    st.caption('Orange shading indicates removed time steps; displayed traces show only observations supplied to the model.')


def overview():
    header('Robustness of Recurrent Neural Networks for Human Activity Recognition Under Missing Sensor Data', 'Research & Innovation Showcase')
    st.write('Brandon Imhof and Michael Odemena · CS 6120 Data Analytics II · SUNY Old Westbury · Fall 2026')
    st.subheader('Study summary')
    st.write('Smartphone activity recognition depends on the availability of motion measurements. This study compares three recurrent architectures under random loss and continuous gaps and evaluates whether training with incomplete sequences improves classification on unseen participants. The interactive results and saved models originate from the completed Jupyter notebook experiment.')
    cols = st.columns(4)
    for c, label, value in zip(cols, ['Sensor windows', 'Held-out participants', 'Trained RNNs', 'RNN evaluations'], [10299, QC['independent_test_participants'], QC['rnn_training_runs'], QC['rnn_evaluations']]):
        c.metric(label, f'{value:,}')
    st.subheader('Research questions')
    st.markdown('''1. Which of SimpleRNN, LSTM and GRU loses the least performance as sensor data becomes missing?
2. Are continuous gaps more harmful than random loss at equal missing rates?
3. Does training with missing sensor data improve activity recognition on unseen participants?''')
    p = r.table('primary_contrasts', 'statistical_analysis')
    q = p[p.category == 'RQ3'].iloc[0]
    st.subheader('Principal findings')
    a,b,c = st.columns(3)
    a.metric('Augmentation benefit', f'{q.estimate*100:+.2f} pp')
    a.caption(f'95% participant bootstrap interval: {q.ci95_low*100:.2f} to {q.ci95_high*100:.2f} pp')
    s = r.table('performance_summary')
    severe = s[(s.architecture=='GRU') & (s.strategy=='augmented') & (s.pattern=='random') & (s.rate==75)].iloc[0]
    b.metric('Gap-trained GRU at 75% random loss', f'{severe.macro_f1*100:.2f}%')
    b.caption('Macro F1, averaged over seeds and masks')
    v = s[(s.architecture=='GRU') & (s.strategy=='clean') & (s.pattern=='random') & (s.rate==75)].iloc[0]
    c.metric('Clean-trained GRU, same condition', f'{v.macro_f1*100:.2f}%')
    st.write('Without augmentation, the three RNNs exhibited similar absolute degradation; the primary architecture confidence intervals all included zero. With augmentation, LSTM and GRU retained more performance than SimpleRNN. Averaged across the three clean-trained architectures, continuous gaps were more harmful at low missingness, but random loss was more harmful at high missingness.')
    st.caption('The model laboratory illustrates individual held-out sequences; aggregate comparisons are reported in the research chapters and statistical analysis.')
    st.subheader('Experimental protocol')
    st.markdown('''- 128 time steps, nine filtered motion channels, 50 Hz, six activities; 50% overlapping windows.
- 21 development participants (16 training and five validation during tuning), nine held-out test participants.
- Standardization fitted on training participants; all nine channels removed together at selected time steps.
- Zero-fill after standardization and append an availability indicator (128 × 10 input).
- Three approximately parameter-matched architectures, two training strategies, five seeds and five masks per corrupted condition.
- Macro F1 is primary; uncertainty uses paired participant-level bootstrap resampling.''')
    table_details('Model configuration table', r.table('model_configurations'), show_table)


def data_page():
    header('Dataset explorer', 'UCI Human Activity Recognition Using Smartphones · original subject-independent split')
    a,b = st.columns(2)
    with a:
        t=r.table('activity_distribution').melt(id_vars='activity', value_vars=['development','test'], var_name='partition', value_name='windows')
        chart(px.bar(t,x='activity',y='windows',color='partition',title='Activity counts', barmode='stack'))
    with b:
        t=r.table('participant_distribution')
        chart(px.bar(t,x='participant',y='windows',color='partition',title='Participant partitions',category_orders={'participant':list(range(1,31))}))
    table_details('Dataset summary', r.table('dataset_summary'), show_table)
    st.subheader('Inspect an original processed sensor window')
    seq = r.sequences()
    left, middle, right = st.columns(3)
    part = left.selectbox('Partition', ['test','development'])
    subject = middle.selectbox('Participant', sorted(np.unique(seq[f'{part}_subjects']).tolist()))
    act = right.selectbox('Activity', r.CLASSES, key='data_act')
    indices = np.flatnonzero((seq[f'{part}_subjects']==subject) & (seq[f'{part}_labels']==r.CLASSES.index(act)))
    if len(indices):
        idx=st.selectbox('Window index (zero-based)', indices.tolist())
        z=seq[part][idx]
        signal_plot(z,np.ones(128,bool))
        st.download_button('Download standardized window CSV',pd.DataFrame(z,columns=r.CHANNELS).to_csv(index=False),f'{part}_window_{idx}_standardized.csv','text/csv')
        p=r.preprocessing(); restored=z*p['final_std']+p['final_mean']
        st.download_button('Download lab-compatible CSV',pd.DataFrame(restored,columns=r.CHANNELS).to_csv(index=False),f'{part}_window_{idx}_preprocessed.csv','text/csv')
        st.caption('The lab-compatible CSV contains preprocessed signals in their original units, reconstructed from the standardized values (subject to rounding).')
    else:
        st.warning('No matching windows in this partition.')
    st.subheader('Channel statistics (development data)')
    table_details('Sensor statistics table', r.table('sensor_statistics'), show_table)
    st.caption('Dataset: Reyes-Ortiz et al. (2013), UCI Machine Learning Repository, CC BY 4.0. The displayed signals are standardized using the development partition statistics.')
    st.markdown('[Official dataset and documentation](https://doi.org/10.24432/C54S4K)')


def results():
    header('Research results', 'Classification performance under random loss and continuous gaps, averaged across training seeds and test masks.')
    s=r.table('performance_summary'); intervals=r.table('bootstrap_intervals','statistical_analysis')
    tab1,tab2,tab4=st.tabs(['Robustness curves','Research questions','SVM benchmarks'])
    with tab1:
        strategy=st.radio('Training strategy',r.STRATEGIES,format_func=LABEL.get,horizontal=True,key='result_strategy')
        metric=st.radio('Metric',['macro_f1','accuracy'],format_func=lambda x:{'macro_f1':'Macro F1','accuracy':'Accuracy'}[x],horizontal=True)
        cols=st.columns(2)
        for col,pattern in zip(cols,['random','continuous']):
            with col:
                fig=go.Figure()
                for a in r.ARCHS:
                    d=s[(s.architecture==a)&(s.strategy==strategy)&s.pattern.isin(['clean',pattern])].sort_values('rate')
                    fig.add_trace(go.Scatter(x=d.rate,y=d[metric]*100,mode='lines+markers',name=a,line_color=r.COLORS[a]))
                    if metric=='macro_f1':
                        b=intervals[(intervals.architecture==a)&(intervals.strategy==strategy)&intervals.pattern.isin(['clean',pattern])].sort_values('rate')
                        fig.add_trace(go.Scatter(x=list(b.rate)+list(b.rate[::-1]),y=list(b.ci95_high*100)+list(b.ci95_low[::-1]*100),fill='toself',fillcolor={'SimpleRNN':'rgba(68,119,170,.13)','LSTM':'rgba(34,136,51,.13)','GRU':'rgba(170,51,119,.13)'}[a],line=dict(width=0),hoverinfo='skip',showlegend=False))
                fig.update_layout(title=pattern.title()+' loss',xaxis_title='Missing steps (%)',yaxis_title=metric.replace('_',' ').title()+' (%)',yaxis_range=[0,100]); chart(fig)
        st.caption('Bands are 95% participant-bootstrap intervals conditional on the trained models and masks; accuracy has no band.')
    with tab2:
        st.subheader('RQ1 · Architecture degradation')
        d=percent(r.table('architecture_average_degradation'),['average_degradation','average_corrupted_f1','clean_f1'])
        chart(px.bar(d,x='architecture',y='average_degradation',color='strategy',barmode='group',labels={'average_degradation':'Average loss (pp)'})); show_table(d)
        st.caption('SimpleRNN loses slightly fewer absolute points in clean training but starts from lower performance. None of the primary architecture contrasts exclude zero.')
        st.subheader('RQ2 · Missingness pattern')
        d=percent(r.table('missingness_pattern_comparison'),['random_minus_continuous']); d['Training']=d.strategy.map(LABEL)
        fig=px.line(d,x='rate',y='random_minus_continuous',color='architecture',facet_col='Training',markers=True,color_discrete_map=r.COLORS,labels={'random_minus_continuous':'Random − continuous (pp)','rate':'Missing steps (%)'}); fig.add_hline(y=0,line_dash='dash'); chart(fig,420)
        st.caption('Negative values indicate random loss is more damaging. The reversal in clean-trained models is descriptive at each rate.')
        st.subheader('RQ3 · Augmentation benefit')
        d=percent(r.table('augmentation_comparison'),['augmented_minus_clean']); d=d[d.rate>0]
        fig=px.line(d,x='rate',y='augmented_minus_clean',color='architecture',facet_col='pattern',markers=True,color_discrete_map=r.COLORS,labels={'augmented_minus_clean':'Gap-trained − clean-trained (pp)','rate':'Missing steps (%)'}); fig.add_hline(y=0,line_dash='dash'); chart(fig,420)
        st.caption('Positive values indicate improved macro F1 with augmentation. All 24 architecture-specific corrupted conditions improved on average.')
    with tab4:
        t=s[s.architecture.str.startswith('SVM') | (s.rate==0)]
        show_table(percent(t[['architecture','strategy','pattern','rate','macro_f1','accuracy']],['macro_f1','accuracy']))
        st.write('The original 561-feature SVM is a complete-data benchmark only. The gap-aware SVM uses observed-value summaries. Its performance is shown from saved results; the live prediction lab is restricted to recurrent models.')


def activity_errors():
    header('Activity classification errors', 'Pooled confusion matrices and class-specific performance from the original evaluations.')
    st.write('Rows represent true activities and columns represent predicted activities. Diagonal values are the percentage classified correctly within each true activity. Precision measures correctness among predicted labels; recall measures the fraction of each true class recovered. F1 balances both.')
    left, right = st.columns(2)
    arch=left.selectbox('Architecture',r.ARCHS+['SVM-original','SVM-gap'],key='err_arch')
    strategy=right.selectbox('Training', ['clean'] if arch=='SVM-original' else r.STRATEGIES, format_func=LABEL.get,key='err_strategy')
    rate=st.select_slider('Missing steps (%)',options=[0] if arch=='SVM-original' else RATES,value=0,key='err_rate') if arch!='SVM-original' else 0
    pattern='clean' if rate==0 else st.radio('Pattern',['random','continuous'],horizontal=True,key='err_pattern')
    t=r.table('confusion_matrices'); t=t[(t.architecture==arch)&(t.strategy==strategy)&(t.rate==rate)&(t.pattern==pattern)]
    m=t.pivot(index='true_activity',columns='predicted_activity',values='row_fraction').reindex(index=r.CLASSES,columns=r.CLASSES)*100
    st.subheader('Confusion matrix')
    chart(px.imshow(m,text_auto='.1f',zmin=0,zmax=100,color_continuous_scale='Blues',labels={'x':'Predicted','y':'True','color':'Row %'}),470)
    st.caption('Row-normalized confusion matrix pooled across the original repeated predictions; repeated windows are not independent participants.')
    st.subheader('Activity-specific precision, recall and F1')
    d=r.table('activity_performance'); d=d[(d.architecture==arch)&(d.strategy==strategy)&(d.rate==rate)&(d.pattern==pattern)].groupby('activity')[['precision','recall','f1']].mean().reindex(r.CLASSES).reset_index(); show_table(percent(d,['precision','recall','f1']))
    st.caption("Inspect sitting versus standing, or upstairs versus downstairs, to identify which activities the model confuses under each condition. Pooled matrices and mean per-run class metrics use different aggregation methods.")

def statistics():
    header('Statistical analysis', 'Paired participant-level bootstrap: 10,000 resamples of nine independent test participants.')
    st.write('Each point is an estimated difference in performance. Its interval shows uncertainty across held-out participants; an interval containing zero does not establish a difference. It does not prove equivalence.')
    t=r.table('primary_contrasts','statistical_analysis'); st.subheader('Primary contrasts')
    adj=st.checkbox('Use Bonferroni-adjusted intervals for RQ1',value=True)
    lo=t.ci95_low.copy(); hi=t.ci95_high.copy()
    if adj:
        lo= t.ci_adjusted_low.fillna(lo); hi=t.ci_adjusted_high.fillna(hi)
    names=['SimpleRNN − LSTM','SimpleRNN − GRU','LSTM − GRU','Random − continuous','Gap-trained − clean-trained']
    fig=go.Figure(go.Scatter(x=t.estimate*100,y=names,mode='markers',marker=dict(size=10,color='#4477AA'),error_x=dict(type='data',symmetric=False,array=(hi-t.estimate)*100,arrayminus=(t.estimate-lo)*100)))
    fig.add_vline(x=0,line_dash='dash'); fig.update_layout(xaxis_title='Contrast (percentage points)',yaxis_autorange='reversed'); chart(fig,390)
    table_details('Primary contrast table', percent(t,['estimate','ci95_low','ci95_high','loo_min','loo_max','ci_adjusted_low','ci_adjusted_high']), show_table)
    st.caption('Primary RQ1 comparisons use clean-trained models. RQ2 averages clean-trained architectures and rates; RQ3 averages architectures and corrupted conditions. The intervals condition on saved models and masks.')
    st.subheader('Secondary contrasts')
    d=r.table('secondary_contrasts','statistical_analysis'); cat=st.selectbox('Contrast category',sorted(d.category.dropna().unique().tolist())); show_table(percent(d[d.category==cat],['estimate','ci95_low','ci95_high','loo_min','loo_max']))
    st.subheader('Leave-one-participant-out sensitivity')
    d=r.table('sensitivity_analysis'); table_details('Leave-one-participant-out results', percent(d,['estimate','loo_min','loo_max']), show_table)
    st.subheader('Participant-level performance')
    d=r.table('participant_performance'); arch=st.selectbox('Architecture',r.ARCHS,key='stats_arch'); strategy=st.radio('Training',r.STRATEGIES,format_func=LABEL.get,horizontal=True,key='stats_str'); rate=st.select_slider('Missing rate',options=RATES,value=75,key='stats_rate'); pat='clean' if rate==0 else st.radio('Pattern',['random','continuous'],horizontal=True,key='stats_pat')
    d=d[(d.architecture==arch)&(d.strategy==strategy)&(d.rate==rate)&(d.pattern==pat)].groupby('participant',as_index=False).macro_f1.mean(); chart(px.bar(d,x='participant',y=d.macro_f1*100,labels={'y':'Mean macro F1 (%)'},range_y=[0,100]))
    st.write('Nine held-out participants limit population-level inference. Repeated masks and seeds are not treated as additional independent people.')


def training():
    header('Training and efficiency', 'Model sizes, tuning, training histories and original CPU benchmarks.')
    st.subheader('Model selection')
    table_details('Model configurations', r.table('model_configurations'), show_table)
    table_details('Hyperparameter search results', r.table('hyperparameter_results'), show_table)
    st.subheader('Training convergence')
    arch=st.selectbox('Architecture',r.ARCHS,key='train_arch'); seed=st.selectbox('Training seed',SEEDS,key='train_seed')
    run=CFG['run_id']; fig=go.Figure()
    for strategy in r.STRATEGIES:
        d=pd.read_csv(io.BytesIO(r.read_member(f'outputs/training_history/{run}/{arch}_{strategy}_{seed}.csv')))
        fig.add_trace(go.Scatter(x=d.epoch,y=d.train_loss,name=LABEL[strategy],mode='lines'))
    fig.update_layout(title='Training cross-entropy',xaxis_title='Epoch',yaxis_title='Loss'); chart(fig)
    st.subheader('CPU training and inference benchmarks')
    d=r.table('computational_summary'); chart(px.bar(d,x='architecture',y='training_seconds',color='strategy',barmode='group',labels={'training_seconds':'Training seconds'})); show_table(d)
    st.caption('Training and inference benchmarks use the original CPU environment, not the deployed server. The deployed inference library may differ from the training version.')
    table_details('Detailed CPU measurements', r.table('computational_benchmarks'), show_table)


def archive():
    st.subheader('Original figures and tables')
    st.caption('Figures, numerical results, model parameters and experimental metadata.')
    figpaths=[n for n in r.members() if n.startswith('outputs/figures/') and n.endswith('.png')]
    name=st.selectbox('Original figure',figpaths,format_func=lambda n:Path(n).stem.replace('_',' ')); st.image(r.read_member(name),caption=Path(name).name); st.download_button('Download original PNG',r.read_member(name),Path(name).name,'image/png'); pdf=name[:-4]+'.pdf'
    if pdf in r.members(): st.download_button('Download original PDF figure',r.read_member(pdf),Path(pdf).name,'application/pdf')
    tables=[n for n in r.members() if n.endswith('.csv') and '/training_history/' not in n]; selected=st.selectbox('Original table',tables,format_func=lambda n:n.removeprefix('outputs/'))
    raw=r.read_member(selected); show_table(pd.read_csv(io.BytesIO(raw))); st.download_button('Download original CSV',raw,Path(selected).name,'text/csv')
    with st.expander('Experiment metadata'):
        st.json(QC,expanded=False)
        st.json(CFG,expanded=False)
    st.caption('The experiment records its configuration, dataset hash and artifact checksums. The code fingerprint records the protocol version rather than a hash of the executed notebook.')
    st.download_button('Download original outputs.zip',(r.ART/'outputs.zip').read_bytes(),'outputs.zip','application/zip')
    st.download_button('Download original checkpoints.zip',(r.ART/'checkpoints.zip').read_bytes(),'checkpoints.zip','application/zip')

