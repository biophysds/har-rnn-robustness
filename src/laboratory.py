import io
from functools import lru_cache
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import research as r
from src.explore import chart, show_table, signal_plot, percent, CFG, SEEDS, RATES, LABEL


@lru_cache(maxsize=1)
def demonstration_cases():
    masks=r.masks(); truth=r.sequences()['test_labels']
    a=r.saved_predictions('GRU_clean_11'); b=r.saved_predictions('GRU_augmented_11')
    random=int(np.flatnonzero((masks['pattern']=='random')&(masks['rate']==75)&(masks['mask_seed']==1021))[0])
    continuous=int(np.flatnonzero((masks['pattern']=='continuous')&(masks['rate']==75)&(masks['mask_seed']==1021))[0])
    success=np.flatnonzero((a[0]==truth)&(b[0]==truth)&(a[random]!=truth)&(b[random]==truth)&(a[continuous]==truth))
    failure=np.flatnonzero((b[0]==truth)&(b[random]!=truth))
    return int(success[0]),int(failure[0])


def scores(arch, strategy, seed, z, mask):
    return r.predict(arch,strategy,seed,z,mask)[0]


def compare(z, mask, seed, truth=None, j=None, idx=None):
    rows=[]; probabilities={}
    for a in r.ARCHS:
        for strategy in r.STRATEGIES:
            p=scores(a,strategy,seed,z,mask); pred=int(p.argmax()); probabilities[(a,strategy)]=p
            row={'Architecture':a,'Training':LABEL[strategy],'Prediction':r.CLASSES[pred],'Top softmax (%)':round(float(p[pred])*100,2)}
            if truth is not None: row['Correct']=pred==truth
            if j is not None:
                saved=int(r.saved_predictions(f'{a}_{strategy}_{seed}')[j,idx]); row['Saved prediction']=r.CLASSES[saved]; row['Matches saved']=pred==saved
            rows.append(row)
    return rows, probabilities


def display_comparison(rows, probabilities, arch, strategy):
    st.markdown('**Predicted activities across all six configurations**')
    show_table(pd.DataFrame(rows))
    if any(row.get('Matches saved') is False for row in rows):
        st.warning('A live prediction differs from the archived label. The original result remains unchanged. Library/CPU numerical differences may affect inference.')
    p=probabilities[(arch,strategy)]
    chart(px.bar(x=r.CLASSES,y=p*100,labels={'x':'Activity','y':'Softmax score (%)'},range_y=[0,100],title=f'{arch} · {LABEL[strategy]} · class scores'))
    st.caption('Softmax scores are not calibrated probabilities. A single example is not an estimate of test accuracy.')


def guided():
    st.title('Guided model demonstration')
    st.write('Use actual held-out sensor windows, original test masks and saved model weights to illustrate the research. The cases are deliberately selected from archived predictions, not a random sample or new statistical evidence.')
    good,bad=demonstration_cases(); seq=r.sequences(); m=r.masks()
    choices={
        '1 · Complete observations':(good,'clean',0),
        '2 · Mild random loss (10%)':(good,'random',10),
        '3 · Severe random loss (75%)':(good,'random',75),
        '4 · Same window, continuous gap (75%)':(good,'continuous',75),
        '5 · An augmented-model failure (75% random)':(bad,'random',75),
    }
    case=st.selectbox('Demonstration case',list(choices),key='guided_case')
    idx,pattern,rate=choices[case]; seed=11; mask_seed=1021
    j=0 if rate==0 else int(np.flatnonzero((m['pattern']==pattern)&(m['rate']==rate)&(m['mask_seed']==mask_seed))[0])
    z=seq['test'][idx]; truth=int(seq['test_labels'][idx]); mask=m['masks'][j,idx]
    a,b,c=st.columns(3); a.metric('True activity',r.CLASSES[truth]); b.metric('Observed steps',f'{mask.sum()}/128'); c.metric('Held-out participant',int(seq['test_subjects'][idx]))
    st.caption(f'Test window {idx} (zero-based), training seed {seed}, mask seed {mask_seed if rate else "not applicable"}.')
    st.subheader('Sensor observations')
    signal_plot(z,mask)
    st.write('Cases 1–4 use the same recording and training seed, changing only the availability mask. Case 5 demonstrates an incorrect augmented GRU prediction. The selected cases are illustrative; aggregate results appear in the research chapters.')
    st.subheader('Model predictions')
    signature=(idx,j,seed)
    if st.button('Run all six model configurations',key='guided_run',type='primary'):
        st.session_state['guided_result']=(signature,compare(z,mask,seed,truth,j,idx))
    stored=st.session_state.get('guided_result')
    if stored and stored[0]==signature:
        arch=st.selectbox('Inspect architecture',r.ARCHS,index=2,key='guided_arch'); strategy=st.radio('Inspect training strategy',r.STRATEGIES,format_func=LABEL.get,index=1,key='guided_strategy')
        display_comparison(*stored[1],arch,strategy)
    else: st.info('Select Run to obtain live predictions for this case.')
    st.markdown('[Aggregate RQ2 results](?chapter=rq2) · [Aggregate RQ3 results](?chapter=rq3) · [Custom prediction lab](?chapter=lab)')


def custom():
    st.title('Custom prediction laboratory')
    st.write('Experiment with real held-out sequences or supply a compatible CSV. The trained models are used for inference only; no training or changes to research files occur.')
    st.subheader('1. Select a sensor window')
    seq=r.sequences(); m=r.masks()
    mode=st.radio('Input source',['Held-out test recording','Upload compatible CSV'],horizontal=True,key='custom_mode')
    idx=None; truth=None; z=None; upload_id=None
    if mode=='Held-out test recording':
        a,b,c=st.columns(3)
        subject=a.selectbox('Participant',sorted(np.unique(seq['test_subjects']).tolist()),key='custom_subject')
        eligible=np.flatnonzero(seq['test_subjects']==subject)
        acts=[r.CLASSES[k] for k in sorted(np.unique(seq['test_labels'][eligible]).tolist())]
        act=b.selectbox('True activity',acts,key='custom_activity')
        indices=eligible[seq['test_labels'][eligible]==r.CLASSES.index(act)]
        idx=c.selectbox('Window index (zero-based)',indices.tolist(),key='custom_idx'); z=seq['test'][idx]; truth=int(seq['test_labels'][idx])
        mask_source=st.radio('Mask source',['Original experiment','New simulated mask'],horizontal=True,key='custom_mask_source')
    else:
        st.caption('CSV format: 128 rows × nine named columns, with the original UCI HAR-style filtering and signal units, before study standardization. Raw phone logs and missing or non-finite values are not compatible. The server processes the uploaded file temporarily in memory; do not upload confidential data.')
        st.code(','.join(r.CHANNELS),language=None)
        st.markdown('[Download a lab-compatible example from Dataset Explorer](?chapter=data-explorer)')
        upload=st.file_uploader('Sensor CSV',type=['csv'],key='custom_upload')
        if upload is None: return
        try:
            import hashlib
            raw=upload.getvalue()
            if len(raw)>1_000_000: raise ValueError('CSV must be under 1 MB.')
            z=r.standardize_uploaded(pd.read_csv(io.BytesIO(raw))); upload_id=hashlib.sha256(raw).hexdigest()
        except (ValueError,TypeError,OverflowError,pd.errors.ParserError) as e:
            st.error(str(e)); return
        mask_source='New simulated mask'
    st.subheader('2. Configure missingness')
    c1,c2,c3=st.columns(3)
    pattern=c1.radio('Missingness pattern',['random','continuous'],key='custom_pattern')
    if mask_source=='Original experiment':
        rate=c2.select_slider('Missing time steps (%)',options=RATES,value=25,key='custom_archive_rate')
        mask_seed=c3.selectbox('Mask seed',CFG['settings']['mask_seeds'],disabled=rate==0,key='custom_archive_seed')
        j=0 if rate==0 else int(np.flatnonzero((m['pattern']==pattern)&(m['rate']==rate)&(m['mask_seed']==mask_seed))[0]); mask=m['masks'][j,idx]
    else:
        rate=c2.slider('Missing time steps (%)',0,75,25,key='custom_new_rate'); mask_seed=c3.number_input('Mask seed',min_value=0,max_value=2147483647,value=1021,step=1,key='custom_new_seed'); j=None; mask=r.create_mask(pattern,rate,int(mask_seed))
    seed=st.selectbox('Training seed',SEEDS,key='custom_training_seed')
    st.write(f'Observed time steps: **{mask.sum()}/128** · Missing: **{(~mask).sum()}/128**')
    if truth is not None: st.write(f'True activity: **{r.CLASSES[truth]}** (not supplied to the model).')
    st.subheader('Sensor observations')
    signal_plot(z,mask)
    st.subheader('3. Run and compare models')
    signature=(idx,upload_id,j,pattern,rate,int(mask_seed),seed)
    if st.button('Run all six model configurations',key='custom_run',type='primary'):
        st.session_state['custom_result']=(signature,compare(z,mask,seed,truth,j,idx))
    stored=st.session_state.get('custom_result')
    if stored and stored[0]==signature:
        arch=st.selectbox('Inspect architecture',r.ARCHS,index=2,key='custom_arch'); strategy=st.radio('Inspect training strategy',r.STRATEGIES,format_func=LABEL.get,index=1,key='custom_strategy'); display_comparison(*stored[1],arch,strategy)
    else: st.info('Run the models to calculate predictions for the selected input and mask.')
    if j is not None:
        s=r.table('performance_summary'); q=s[(s.architecture.isin(r.ARCHS))&(s.rate==rate)&(s.pattern==('clean' if rate==0 else pattern))]; st.subheader('Aggregate experimental reference'); show_table(percent(q[['architecture','strategy','macro_f1','accuracy','repetitions']],['macro_f1','accuracy']).rename(columns={'macro_f1':'Macro F1 (%)','accuracy':'Accuracy (%)'})); st.caption('Averages across the original repeated evaluations, not the individual prediction above.')
