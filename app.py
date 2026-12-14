import streamlit as st
import torch
from src import story, explore, laboratory, methods, layout

st.set_page_config(page_title='HAR Research | RNN Robustness', layout='wide', initial_sidebar_state='expanded')
torch.set_num_threads(2)

GROUPS = {
    'Introduction': [('overview', '01. Overview'), ('background', '02. Background'), ('questions', '03. Research questions')],
    'Data and methods': [('dataset', '04. Dataset and EDA'), ('preprocessing', '05. Preprocessing'), ('models', '06. Models'), ('methodology', '07. Experimental design')],
    'Research results': [('rq1', '08. Architecture robustness'), ('rq2', '09. Missingness patterns'), ('rq3', '10. Augmented training'), ('comparison', '11. Literature comparison'), ('conclusions', '12. Conclusions')],
    'Interactive exploration': [('data-explorer', 'Dataset explorer'), ('performance', 'Model performance'), ('errors', 'Classification errors'), ('statistics', 'Statistical analysis'), ('training', 'Training and efficiency')],
    'Model laboratory': [('guided-lab', 'Guided demonstration'), ('lab', 'Custom prediction')],
    'Documentation': [('methods', 'Data, methods and code'), ('archive', 'Research files'), ('references', 'References')],
}
VIEWS = {**story.VIEWS, 'data-explorer': explore.data_page, 'performance': explore.results,
         'errors': explore.activity_errors, 'statistics': explore.statistics, 'training': explore.training,
         'guided-lab': laboratory.guided, 'lab': laboratory.custom, 'methods': methods.methods,
         'archive': methods.library, 'references': methods.references}
CHAPTERS = list(story.VIEWS)
LABELS = dict(entry for entries in GROUPS.values() for entry in entries)

pages = {slug: st.Page(view, title=LABELS[slug], url_path=slug, default=slug == 'overview')
         for slug, view in VIEWS.items()}
nav = st.navigation({group: [pages[slug] for slug, _ in entries] for group, entries in GROUPS.items()},
                    position='sidebar', expanded=True)
current = nav.url_path or 'overview'
# Older presentation links used the chapter query parameter instead of a page path.
legacy = st.query_params.get('chapter')
if legacy is not None:
    del st.query_params['chapter']
    target = legacy if legacy in pages else 'overview'
    if target != current:
        st.switch_page(pages[target])

layout.apply_style()
with st.sidebar:
    st.divider()
    st.markdown('**HAR Research**')
    st.caption('Data Analytics II · Fall 2026')
    st.markdown('[Research repository](https://github.com/biophysds/har-rnn-robustness)')

_, errors = methods.verify()
if errors:
    st.error('Research artifact verification failed. Results are not displayed.')
    st.stop()

if current in CHAPTERS:
    index = CHAPTERS.index(current)
    st.caption(f'RESEARCH PRESENTATION · {index + 1:02d} / {len(CHAPTERS)}')
    st.progress((index + 1) / len(CHAPTERS))
else:
    group = next(group for group, entries in GROUPS.items() if current in dict(entries))
    st.caption(group.upper())

nav.run()
st.divider()
if current in CHAPTERS:
    index = CHAPTERS.index(current)
    left, right = st.columns(2)
    if index:
        previous = CHAPTERS[index - 1]
        left.page_link(pages[previous], label='← ' + LABELS[previous])
    following = CHAPTERS[index + 1] if index + 1 < len(CHAPTERS) else 'guided-lab'
    right.page_link(pages[following], label=LABELS[following] + ' →')
else:
    st.page_link(pages['overview'], label='← Research overview')
st.caption('UCI Human Activity Recognition Using Smartphones · SUNY Old Westbury · Fall 2026')
