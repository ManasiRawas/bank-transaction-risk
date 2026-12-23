"""Shared look for the app: colour roles, chart layout and header."""
from __future__ import annotations

import streamlit as st

INK, MUTED, GRID = "#191919", "#666666", "#ececec"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GOOD, WARN, BAD, NEUTRAL = "#008a17", "#b36b00", "#c8322f", "#8a8a8a"


def style(fig, height: int = 340, x: str | None = None, y: str | None = None, legend: bool = True):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=8, r=8, t=44, b=8), colorway=SERIES,
                      font=dict(color=INK, size=13), title_font_size=15, showlegend=legend,
                      legend=dict(orientation="h", y=-0.22, x=0, title=None), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title=x)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y)
    return fig


def ref_line(fig, x: float, label: str):
    """Dotted reference line with its label above the plot, clear of the bars."""
    fig.add_vline(x=x, line_dash="dot", line_color=MUTED)
    fig.add_annotation(x=x, y=1.0, yref="paper", yanchor="bottom", text=label, showarrow=False, font=dict(color=MUTED, size=12))
    return fig


def show(fig, key: str | None = None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def header(title: str, subtitle: str, repo: str):
    st.markdown("<style>.block-container{padding-top:2.6rem;max-width:1240px}"
                "[data-testid=stMetricValue]{font-size:1.65rem}</style>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(subtitle)
    st.caption(f"Built by Manasi Rawas · [Code](https://github.com/ManasiRawas/{repo}) · "
               "[LinkedIn](https://linkedin.com/in/manasi-rawas-analytics)")
