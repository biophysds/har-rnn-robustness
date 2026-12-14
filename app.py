import streamlit as st
import torch
import research as r
from src import story, explore, laboratory, methods

st.set_page_config(page_title='HAR | Recurrent Network Robustness',page_icon='📈',layout='wide',initial_sidebar_state='expanded')
torch.set_num_threads(2)

CHAPTERS=story.CHAPTERS
GROUPS=[('Guided research presentation',CHAPTERS),('Interactive exploration',[
    ('data-explorer','Dataset explorer'),('performance','Model performance explorer'),('errors','Activity classification errors'),('statistics','Statistical analysis'),('training','Training and computational efficiency')]),('Experimental laboratory',[
    ('guided-lab','Guided model demonstration'),('lab','Custom prediction lab')]),('Research documentation',[
    ('methods','Data, methods and code'),('archive','Research artifact library'),('references','References and reproducibility')])]
VIEWS={**story.VIEWS,'data-explorer':explore.data_page,'performance':explore.results,'errors':explore.activity_errors,'statistics':explore.statistics,'training':explore.training,'guided-lab':laboratory.guided,'lab':laboratory.custom,'methods':methods.methods,'archive':methods.library,'references':methods.references}
PAGES=[slug for _,entries in GROUPS for slug,_ in entries]
LABELS={slug:label for _,entries in GROUPS for slug,label in entries}
GROUP_FOR={slug:group for group,entries in GROUPS for slug,_ in entries}


def navigate(slug):
    st.query_params['chapter']=slug
    st.session_state['chapter_menu']=slug


def menu_changed():
    st.query_params['chapter']=st.session_state['chapter_menu']


def label(slug):
    if slug in story.VIEWS: return f'{PAGES.index(slug)+1:02d}. {LABELS[slug]}'
    return LABELS[slug]


page=st.query_params.get('chapter','overview')
if page not in VIEWS: page='overview'
if st.session_state.get('chapter_menu')!=page: st.session_state['chapter_menu']=page
with st.sidebar:
    st.title('HAR / RNN')
    st.caption('Brandon Imhof and Michael Odemena · CS 6120 · SUNY Old Westbury')
    st.markdown('**Research navigation**')
    st.radio('Select a section',PAGES,format_func=lambda p:f'{GROUP_FOR[p]} / {label(p)}' if p==PAGES[0] or GROUP_FOR[p]!=GROUP_FOR[PAGES[PAGES.index(p)-1]] else label(p),key='chapter_menu',on_change=menu_changed,label_visibility='collapsed')
    st.caption('Use Previous / Next to follow the research. The URL links to the current section.')
    st.divider(); st.caption(f'Experiment {r.metadata("experiment_config")["run_id"]}')
    st.markdown('[GitHub repository](https://github.com/biophysds/har-rnn-robustness)')

n,errors=methods.verify()
if errors:
    st.error('Research artifact verification failed. Results are not displayed.'); st.stop()
if page in story.VIEWS:
    st.caption(f'Guided research · Chapter {PAGES.index(page)+1} of {len(CHAPTERS)}')
    st.progress((PAGES.index(page)+1)/len(CHAPTERS))
VIEWS[page]()
st.divider()
if page in story.VIEWS:
    i=PAGES.index(page); left,right=st.columns(2)
    if i>0: left.button('← Previous: '+LABELS[PAGES[i-1]],on_click=navigate,args=(PAGES[i-1],),key='prev_chapter')
    target=PAGES[i+1] if i+1<len(CHAPTERS) else 'guided-lab'
    right.button('Next: '+LABELS[target]+' →',on_click=navigate,args=(target,),type='primary',key='next_chapter')
else:
    st.button('Return to research overview',on_click=navigate,args=('overview',),key='return_overview')
st.caption('UCI Human Activity Recognition Using Smartphones · Research & Innovation Showcase · Fall 2026')
