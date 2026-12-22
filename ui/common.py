"""Shared plotting function for the interface."""

import matplotlib.pyplot as plt
import streamlit as st


def render_figure(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
