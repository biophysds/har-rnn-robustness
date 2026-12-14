from functools import lru_cache
from pathlib import Path
import hashlib
import io
import zipfile
import pandas as pd
import streamlit as st
import research as r
from src.explore import show_table, archive
from src.story import REFERENCES


@lru_cache(maxsize=1)
def verify():
    manifest=r.table('output_manifest','experimental_metadata')
    errors=[]
    with zipfile.ZipFile(r.ART/'outputs.zip') as output, zipfile.ZipFile(r.ART/'checkpoints.zip') as checkpoints:
        for row in manifest.itertuples(index=False):
            name=row.file.replace('\\','/')
            try:
                if name.startswith('outputs/'): raw=output.read(name)
                elif name.startswith('checkpoints/'): raw=checkpoints.read(name)
                elif name.startswith('data/processed/'): raw=(r.ART/Path(name).name).read_bytes()
                else: raise ValueError('Unexpected manifest path')
                if len(raw)!=row.bytes or hashlib.sha256(raw).hexdigest()!=row.sha256: errors.append(name)
            except (OSError,KeyError,ValueError,zipfile.BadZipFile): errors.append(name)
    return len(manifest), errors


def methods():
    st.title('Data, methods and code')
    st.write('This walkthrough describes the completed notebook experiment. Training was executed before deployment. The original executed notebook is submitted separately; the app uses its saved results and checkpoints.')
    for title,body in [
        ('1 · Setup and data validation','Import Python libraries; configure paths, seeds and output directories; load the official dataset; validate nine-channel sequences, six classes, participant independence and data dimensions.'),
        ('2 · Descriptive analysis and preprocessing','Summarize activity and participant distributions and sensor statistics. Fit standardization on training participants only; transform validation and test signals with those parameters.'),
        ('3 · Missingness and training augmentation','Generate masks without replacement for random loss or contiguous intervals for continuous loss. Zero-fill standardized values and append availability. Keep training epoch size fixed and use half complete and half corrupted sequences for augmented training.'),
        ('4 · Recurrent architectures and model selection','Construct SimpleRNN, LSTM and GRU with comparable parameter counts. Tune learning rates and dropout on development participants, use matched settings for both strategies, retrain on all 21 development participants and save model state dictionaries.'),
        ('5 · SVM and test evaluation','Fit standard RBF SVM on 561 features and gap-aware SVM on observed summaries. Evaluate each final model on the same archived held-out masks; record predictions and computational timings.'),
        ('6 · Statistical analysis','Calculate accuracy, macro precision, recall and F1, confusion matrices and per-participant results. Bootstrap participants jointly across conditions; calculate contrasts, intervals and leave-one-participant-out sensitivity.'),
        ('7 · Export and validation','Export tables, figures, predictions, histories, checkpoints and configuration. Validate the number of evaluation runs, split disjointness, shared masks and recorded file checksums.')]:
        st.subheader(title); st.write(body)
    st.subheader('Actual application inference code')
    import inspect
    for obj in [r.make_input,r.RecurrentClassifier,r.load_model,r.predict]:
        with st.expander(obj.__name__): st.code(inspect.getsource(obj),language='python')
    st.markdown('[Application source on GitHub](https://github.com/biophysds/har-rnn-robustness) · [Experimental protocol](?chapter=methodology)')


def references():
    st.title('References and reproducibility')
    st.markdown(REFERENCES)
    cfg=r.metadata('experiment_config'); qc=r.metadata('quality_control')
    st.subheader('Final research experiment'); st.write(f'Run ID: `{cfg["run_id"]}`. Dataset SHA-256: `{cfg["dataset_sha256"]}`.')
    st.caption('The code_hash field records the protocol version rather than the executed notebook hash. The archived outputs and final checkpoints are retained exactly.')
    with st.expander('Quality control results'):
        st.json(qc,expanded=False)
    with st.expander('Training environment and settings'): st.json(cfg,expanded=False)
    n,errors=verify(); st.metric('Manifest-listed files matching original checksums',f'{n-len(errors)}/{n}')
    if errors: st.error('Integrity mismatch: '+', '.join(errors))
    else: st.success('All manifest-listed research files pass size and SHA-256 verification.')
    st.markdown('''**Dataset attribution:** the current [UCI listing](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) specifies CC BY 4.0; the original dataset README contains earlier noncommercial-use wording. Both notices are preserved. This is an academic demonstration. The full original dataset and executed research notebook are maintained separately for training reproducibility.''')
    st.markdown('[Public GitHub repository](https://github.com/biophysds/har-rnn-robustness) · [Research artifact library](?chapter=archive)')


def library():
    st.title('Research artifact library')
    st.write('Browse original figures, tables, checkpoints and processed arrays from the completed experiment.')
    previews, files_tab = st.tabs(['Figures and tables', 'Complete file library'])
    with previews:
        archive()
    with files_tab:
        file_library()


def file_library():
    st.subheader('Original archive members')
    choice=st.radio('Archive',['outputs.zip','checkpoints.zip'],horizontal=True,key='library_archive')
    files=r.members(choice); selected=st.selectbox('Original file',files,key='library_member')
    raw=r.read_member(selected,choice); st.caption(f'{len(raw):,} bytes · SHA-256: {hashlib.sha256(raw).hexdigest()}')
    st.download_button('Download original file',raw,Path(selected).name,'application/octet-stream',key='library_download')
    st.subheader('Processed data')
    for name in ['preprocessing.npz','standardized_sequences.npz','README.txt','activity_labels.txt']:
        st.download_button(f'Download {name}',(r.ART/name).read_bytes(),name,'application/octet-stream',key='processed_'+name)
