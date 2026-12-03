"""UI helpers: premium styling and small layout components."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

NAVY = "#0b3d5c"
TEAL = "#1f7a8c"
FLOOD_RED = "#d73027"

LOGO_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "logo.png"


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
        .stApp { background: linear-gradient(135deg,#e0f2fe 0%, #ede9fe 45%, #fce7f3 100%);
            background-attachment: fixed; }
        #MainMenu, footer { visibility: hidden; }
        .flood-hero {
            background: linear-gradient(120deg,#0b3d5c 0%, #1f7a8c 45%, #7c3aed 100%);
            border-radius: 22px; padding: 26px 30px; margin-bottom: 18px;
            box-shadow: 0 12px 34px rgba(124,58,237,0.28);
        }
        .flood-hero h1 { color:#fff; font-size:2.4rem; font-weight:800; margin:0 0 6px 0; letter-spacing:-0.5px;}
        .flood-hero p { color:#e6f0ff; font-size:1.02rem; margin:0; max-width:900px;}
        .flood-title { font-size:1.9rem; font-weight:800; color:#0b3d5c; letter-spacing:-0.4px; margin:2px 0 2px 0;}
        .flood-sub { color:#5a7482; font-size:0.95rem; margin-bottom:14px;}
        .section-bar { background: linear-gradient(90deg,#0b3d5c,#1f7a8c,#7c3aed); color:#fff;
            padding:10px 16px; border-radius:13px; font-weight:700; margin:12px 0 12px 0; font-size:0.98rem;
            box-shadow:0 4px 14px rgba(31,122,140,0.25);}
        .metric-card { background:#fff; border:1px solid #e6eef5; border-left:6px solid #1f7a8c;
            border-radius:16px; padding:16px 18px; box-shadow:0 6px 20px rgba(11,61,92,0.10); height:100%;}
        .metric-card:nth-child(2) { border-left-color:#7c3aed; }
        .metric-card .label { color:#6b7c8a; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.7px;}
        .metric-card .value { color:#0b3d5c; font-size:1.65rem; font-weight:800; line-height:1.2;}
        .metric-card .note { color:#8a9aa6; font-size:0.72rem;}
        .tag { display:inline-block; padding:3px 11px; border-radius:999px; font-size:0.72rem;
            font-weight:700; color:#fff; margin-right:4px;}
        .stButton>button { border-radius:12px; font-weight:700; border:none;
            background:linear-gradient(90deg,#1f7a8c,#7c3aed); color:#fff; padding:0.5rem 1.1rem;
            box-shadow:0 4px 14px rgba(124,58,237,0.3);}
        .stButton>button:hover { filter:brightness(1.08); }
        div[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b3d5c,#3b1d6e); }
        div[data-testid="stSidebar"] * { color:#eaf2ff !important; }
        div[data-testid="stSidebar"] .stRadio label { color:#eaf2ff !important; }
        .block-container { padding-top:1.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str) -> None:
    inject_css()
    cols = st.columns([1, 6])
    if LOGO_PATH.exists():
        cols[0].image(str(LOGO_PATH), use_container_width=True)
    cols[1].markdown(
        f'<div class="flood-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "") -> None:
    inject_css()
    st.markdown(f'<div class="flood-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="flood-sub">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>{note_html}</div>',
        unsafe_allow_html=True,
    )


def section_bar(text: str) -> None:
    st.markdown(f'<div class="section-bar">{text}</div>', unsafe_allow_html=True)


def risk_legend() -> str:
    items = "".join(
        f'<span class="tag" style="background:{color}">{name}</span>'
        for name, color in {
            "Very Low": "#2ca25f",
            "Low": "#e0b400",
            "Medium": "#f46d43",
            "High": "#d73027",
        }.items()
    )
    return f'<div style="margin:8px 0">{items}</div>'


def add_place_labels(m) -> None:
    """Add a labels-only tile layer on top so city/place names stay visible
    above raster overlays (which otherwise hide the base map labels)."""
    import folium

    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_only_labels/{z}/{x}/{y}{r}.png",
        attr="© OpenStreetMap contributors © CARTO",
        name="Place labels",
        overlay=True,
        control=True,
    ).add_to(m)


ESRI_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
)


def render_map(m, height: int = 560) -> None:
    """Render a folium map reliably (full container width)."""
    from streamlit_folium import folium_static

    folium_static(m, height=height)