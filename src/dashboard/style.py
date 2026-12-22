# src/dashboard/style.py
"""Colours for the charts and custom HTML, matched to the visitor's light or dark theme."""
from pathlib import Path

import streamlit as st

LIGHT = {
    "surface": "#ffffff",
    "on_primary": "#ffffff",   # Text on the Ask button
    "ink": "#1b1d2e",
    "muted": "#5d6178",
    "rule": "#dcdfee",
    "wash": "#f3f4fb",
    "indigo": "#3d48c4",       # Sales and money coming in
    "indigo_mid": "#a9b0ec",
    "indigo_soft": "#d9dcf6",
    "orange": "#f47230",       # Money going out
    "neutral": "#b9bdd0",
    "warning": "#b45309",
    "critical": "#c62f30",
    "good": "#0a7a1a",
}
DARK = {
    "surface": "#14151f",
    "on_primary": "#14151f",
    "ink": "#e8eaf6",
    "muted": "#a3a7bd",
    "rule": "#34384f",
    "wash": "#1f2130",
    "indigo": "#7f8cf5",
    "indigo_mid": "#4c5599",
    "indigo_soft": "#2f3560",
    "orange": "#e76624",
    "neutral": "#5b607a",
    "warning": "#f5b041",
    "critical": "#f07172",
    "good": "#53c556",
}


def colours() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def apply_style():
    """Adds style.css to the page, with the theme's colours as CSS variables."""
    variables = "".join(f"--{name.replace('_', '-')}: {value};" for name, value in colours().items())
    css = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>:root {{{variables}}}\n{css}</style>")
