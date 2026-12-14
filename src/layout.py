import streamlit as st


def apply_style():
    st.markdown('''<style>
    .block-container {max-width: 1200px; padding-top: 2.2rem; padding-bottom: 2.5rem;}
    h1 {font-size: clamp(1.8rem, 3vw, 2.5rem); line-height: 1.18;}
    h2 {font-size: 1.5rem;}
    h3 {font-size: 1.15rem;}
    [data-testid="stMetric"] {border: 1px solid #DCE5EA; border-radius: 8px; padding: 12px 14px; background: #F8FAFB;}
    [data-testid="stMetricValue"] {font-size: clamp(1.3rem, 2.3vw, 1.9rem);}
    [data-testid="stSidebarNav"] a {white-space: normal;}
    </style>''', unsafe_allow_html=True)


def heading(title, description):
    st.title(title)
    st.caption(description)


def takeaway(text):
    st.markdown('**Principal finding.** ' + text)


def table_details(label, frame, display):
    with st.expander(label):
        display(frame)
