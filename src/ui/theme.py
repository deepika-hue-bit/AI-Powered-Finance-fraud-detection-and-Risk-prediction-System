"""Enterprise FinTech theme tokens and custom CSS for Streamlit."""

from __future__ import annotations

THEME = {
    "bg": "#061826",
    "bg_secondary": "#0B2447",
    "panel": "rgba(11, 36, 71, 0.72)",
    "panel_solid": "#0B2447",
    "accent": "#00E5FF",
    "highlight": "#4FC3F7",
    "success": "#00C853",
    "warning": "#FFB300",
    "danger": "#FF1744",
    "text": "#EAF6FF",
    "muted": "#8FB3C9",
    "border": "rgba(0, 229, 255, 0.22)",
    "glow": "rgba(0, 229, 255, 0.35)",
}


def inject_custom_css() -> str:
    """Return enterprise-grade CSS (glassmorphism, neon accents, motion)."""
    t = THEME
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {{
        --bg: {t['bg']};
        --panel: {t['panel']};
        --accent: {t['accent']};
        --highlight: {t['highlight']};
        --success: {t['success']};
        --warning: {t['warning']};
        --danger: {t['danger']};
        --text: {t['text']};
        --muted: {t['muted']};
        --border: {t['border']};
        --glow: {t['glow']};
    }}

    html, body, [class*="css"] {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--text);
    }}

    .stApp {{
        background:
            radial-gradient(1200px 600px at 10% -10%, rgba(0,229,255,0.16), transparent 55%),
            radial-gradient(900px 500px at 90% 0%, rgba(79,195,247,0.12), transparent 50%),
            radial-gradient(700px 400px at 50% 100%, rgba(255,23,68,0.08), transparent 55%),
            linear-gradient(160deg, #04101A 0%, {t['bg']} 40%, #071F33 100%);
        background-attachment: fixed;
    }}

    #MainMenu, footer, header {{ visibility: hidden; }}
    .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 2.4rem;
        max-width: 1400px;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #071B2E 0%, #0B2447 55%, #0A1E39 100%);
        border-right: 1px solid var(--border);
        box-shadow: 8px 0 40px rgba(0,0,0,0.35);
        min-width: 280px !important;
    }}
    section[data-testid="stSidebar"] > div {{
        padding-top: 0.75rem;
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--text) !important;
    }}

    /* Hide default Streamlit multipage nav when using custom buttons */
    [data-testid="stSidebarNav"] {{
        display: none !important;
    }}

    .brand-block {{
        padding: 0.35rem 0.15rem 1.1rem 0.15rem;
    }}
    .brand-logo-row {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }}
    .brand-mark {{
        width: 44px;
        height: 44px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        font-size: 0.85rem;
        color: #042033 !important;
        background: linear-gradient(135deg, #00E5FF, #4FC3F7);
        box-shadow: 0 0 22px rgba(0,229,255,0.35);
        flex-shrink: 0;
    }}
    .brand-kicker {{
        color: var(--accent) !important;
        font-size: 0.68rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        font-weight: 600;
    }}
    .brand-title {{
        font-family: 'Orbitron', sans-serif;
        font-size: 0.98rem;
        font-weight: 700;
        margin-top: 0.1rem;
        line-height: 1.2;
    }}
    .brand-sub {{
        color: var(--muted) !important;
        font-size: 0.8rem;
        margin-top: 0.55rem;
        padding-left: 0.1rem;
    }}

    .nav-divider-label {{
        font-size: 0.68rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted) !important;
        margin: 0.85rem 0 0.45rem 0.15rem;
        font-weight: 600;
    }}

    /* Premium page_link buttons */
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"],
    section[data-testid="stSidebar"] [data-testid="stPageLink"] > a {{
        display: flex !important;
        align-items: center;
        gap: 0.55rem;
        width: 100%;
        min-height: 48px;
        margin: 0 0 0.45rem 0 !important;
        padding: 0.7rem 0.9rem !important;
        border-radius: 14px !important;
        border: 1px solid rgba(0,229,255,0.14) !important;
        background: rgba(6, 24, 38, 0.55) !important;
        backdrop-filter: blur(10px);
        box-shadow: inset 0 0 20px rgba(0,229,255,0.03);
        text-decoration: none !important;
        transition: all 0.2s ease !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }}
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover,
    section[data-testid="stSidebar"] [data-testid="stPageLink"] > a:hover {{
        transform: translateY(-1px) translateX(2px);
        border-color: rgba(0,229,255,0.45) !important;
        background: rgba(0,229,255,0.10) !important;
        box-shadow: 0 0 20px rgba(0,229,255,0.16);
    }}
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
    section[data-testid="stSidebar"] [data-testid="stPageLink"] > a[aria-current="page"],
    section[data-testid="stSidebar"] a[aria-selected="true"] {{
        background: linear-gradient(110deg, rgba(0,229,255,0.28), rgba(11,36,71,0.95) 55%) !important;
        border-color: rgba(0,229,255,0.65) !important;
        box-shadow: 0 0 28px rgba(0,229,255,0.28), inset 0 0 18px rgba(0,229,255,0.08) !important;
        color: #FFFFFF !important;
    }}

    .sidebar-footer {{
        margin-top: 1.1rem;
        padding-top: 0.35rem;
    }}
    .status-line {{
        font-size: 0.84rem;
        margin-bottom: 0.25rem;
    }}
    .status-meta {{
        font-size: 0.75rem;
        color: var(--muted) !important;
        line-height: 1.45;
    }}

    /* Hero */
    .hero-shell {{
        position: relative;
        overflow: hidden;
        border-radius: 22px;
        border: 1px solid var(--border);
        background: linear-gradient(135deg, rgba(11,36,71,0.85), rgba(6,24,38,0.9));
        box-shadow: 0 20px 60px rgba(0,0,0,0.35), inset 0 0 40px rgba(0,229,255,0.05);
        padding: 1.8rem 1.8rem 1.5rem 1.8rem;
        margin-bottom: 1.1rem;
    }}
    .hero-shell::before {{
        content: "";
        position: absolute;
        inset: -40% auto auto -10%;
        width: 420px;
        height: 420px;
        background: radial-gradient(circle, rgba(0,229,255,0.22), transparent 65%);
        animation: drift 8s ease-in-out infinite alternate;
        pointer-events: none;
    }}
    .hero-shell::after {{
        content: "";
        position: absolute;
        right: -80px;
        top: -60px;
        width: 280px;
        height: 280px;
        border-radius: 50%;
        border: 1px solid rgba(0,229,255,0.25);
        box-shadow: 0 0 60px rgba(0,229,255,0.15), inset 0 0 40px rgba(79,195,247,0.08);
        animation: pulseRing 4.5s ease-in-out infinite;
        pointer-events: none;
    }}
    .hero-kicker {{
        color: var(--accent);
        letter-spacing: 0.22em;
        text-transform: uppercase;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.55rem;
    }}
    .hero-title {{
        font-family: 'Orbitron', sans-serif;
        font-size: clamp(1.45rem, 2.4vw, 2.15rem);
        font-weight: 700;
        line-height: 1.2;
        margin: 0;
        background: linear-gradient(90deg, #FFFFFF 10%, #00E5FF 55%, #4FC3F7 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }}
    .hero-subtitle {{
        color: var(--muted);
        font-size: 1.02rem;
        margin-top: 0.65rem;
        max-width: 720px;
    }}

    /* Cards */
    .glass-card {{
        background: var(--panel);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 12px 36px rgba(0,0,0,0.28);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        margin-bottom: 0.85rem;
    }}
    .glass-card:hover {{
        transform: translateY(-3px);
        border-color: rgba(0,229,255,0.45);
        box-shadow: 0 16px 42px rgba(0,0,0,0.35), 0 0 24px rgba(0,229,255,0.12);
    }}

    .kpi-card {{
        background: linear-gradient(160deg, rgba(0,229,255,0.10), rgba(11,36,71,0.85));
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem 1.05rem;
        min-height: 118px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        transition: all 0.22s ease;
        position: relative;
        overflow: hidden;
    }}
    .kpi-card::after {{
        content: "";
        position: absolute;
        right: -20px;
        top: -20px;
        width: 90px;
        height: 90px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(0,229,255,0.18), transparent 70%);
    }}
    .kpi-card:hover {{
        transform: translateY(-4px) scale(1.01);
        box-shadow: 0 0 28px rgba(0,229,255,0.18);
        border-color: rgba(0,229,255,0.5);
    }}
    .kpi-icon {{
        font-size: 1.15rem;
        margin-bottom: 0.35rem;
    }}
    .kpi-label {{
        color: var(--muted);
        font-size: 0.78rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        font-weight: 600;
    }}
    .kpi-value {{
        font-family: 'Orbitron', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--text);
        margin-top: 0.25rem;
        animation: kpiFade 0.7s ease-out;
    }}
    .kpi-delta {{
        font-size: 0.78rem;
        margin-top: 0.35rem;
        font-weight: 600;
    }}
    @keyframes kpiFade {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* Native multipage nav (fallback if ever shown) */
    [data-testid="stSidebarNav"] a {{
        border-radius: 14px !important;
        margin-bottom: 0.45rem;
        border: 1px solid rgba(0,229,255,0.14);
        transition: all 0.2s ease;
        padding: 0.7rem 0.9rem !important;
        background: rgba(6, 24, 38, 0.55);
    }}
    [data-testid="stSidebarNav"] a:hover {{
        background: rgba(0,229,255,0.10) !important;
        border-color: rgba(0,229,255,0.45) !important;
        transform: translateX(2px);
    }}
    [data-testid="stSidebarNav"] a[aria-current="page"] {{
        background: linear-gradient(110deg, rgba(0,229,255,0.28), rgba(11,36,71,0.95) 55%) !important;
        border-color: rgba(0,229,255,0.65) !important;
        box-shadow: 0 0 28px rgba(0,229,255,0.28);
    }}

    .alert-card {{
        border-radius: 16px;
        padding: 0.95rem 1rem;
        border: 1px solid var(--border);
        background: rgba(11,36,71,0.7);
        margin-bottom: 0.7rem;
        transition: all 0.2s ease;
    }}
    .alert-card:hover {{ transform: translateX(4px); }}
    .alert-critical {{
        border-left: 4px solid var(--danger);
        box-shadow: inset 0 0 30px rgba(255,23,68,0.08);
    }}
    .alert-medium {{
        border-left: 4px solid var(--warning);
        box-shadow: inset 0 0 30px rgba(255,179,0,0.08);
    }}
    .alert-low {{
        border-left: 4px solid var(--success);
        box-shadow: inset 0 0 30px rgba(0,200,83,0.08);
    }}
    .alert-title {{
        font-weight: 700;
        font-size: 0.95rem;
    }}
    .alert-meta {{
        color: var(--muted);
        font-size: 0.82rem;
        margin-top: 0.25rem;
    }}

    .insight-card {{
        border-radius: 16px;
        padding: 1rem 1.1rem;
        background: linear-gradient(135deg, rgba(0,229,255,0.08), rgba(11,36,71,0.8));
        border: 1px solid var(--border);
        margin-bottom: 0.75rem;
        box-shadow: 0 0 20px rgba(0,229,255,0.06);
    }}
    .insight-badge {{
        display: inline-block;
        font-size: 0.7rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--accent);
        border: 1px solid rgba(0,229,255,0.35);
        border-radius: 999px;
        padding: 0.15rem 0.55rem;
        margin-bottom: 0.45rem;
    }}

    .result-panel {{
        border-radius: 20px;
        padding: 1.2rem;
        border: 1px solid var(--border);
        background: linear-gradient(160deg, rgba(11,36,71,0.92), rgba(6,24,38,0.95));
        box-shadow: 0 0 40px rgba(0,229,255,0.08);
        min-height: 420px;
    }}
    .result-safe {{ box-shadow: 0 0 40px rgba(0,200,83,0.12); border-color: rgba(0,200,83,0.35); }}
    .result-medium {{ box-shadow: 0 0 40px rgba(255,179,0,0.12); border-color: rgba(255,179,0,0.35); }}
    .result-fraud {{ box-shadow: 0 0 40px rgba(255,23,68,0.16); border-color: rgba(255,23,68,0.45); }}
    .result-headline {{
        font-family: 'Orbitron', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0.35rem 0 0.8rem 0;
    }}
    .metric-chip {{
        display: inline-block;
        background: rgba(255,255,255,0.04);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.55rem 0.75rem;
        margin: 0.25rem 0.35rem 0.25rem 0;
        min-width: 140px;
    }}
    .metric-chip .label {{ color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; }}
    .metric-chip .value {{ font-family: 'Orbitron', sans-serif; font-size: 1.05rem; margin-top: 0.15rem; }}

    .section-label {{
        font-family: 'Orbitron', sans-serif;
        font-size: 0.95rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--highlight);
        margin: 0.3rem 0 0.85rem 0;
    }}

    .live-banner {{
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-top: 1rem;
    }}
    .live-pill {{
        background: rgba(0,229,255,0.08);
        border: 1px solid rgba(0,229,255,0.28);
        border-radius: 999px;
        padding: 0.35rem 0.8rem;
        font-size: 0.8rem;
        color: var(--text);
    }}
    .live-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--success);
        box-shadow: 0 0 10px var(--success);
        margin-right: 0.4rem;
        animation: blink 1.4s infinite;
    }}

    .stButton > button {{
        background: linear-gradient(90deg, #00E5FF, #4FC3F7);
        color: #042033 !important;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        letter-spacing: 0.03em;
        padding: 0.65rem 1.15rem;
        box-shadow: 0 0 22px rgba(0,229,255,0.25);
        transition: all 0.2s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 0 30px rgba(0,229,255,0.4);
    }}

    div[data-testid="stMetric"] {{
        background: rgba(11,36,71,0.65);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.7rem 0.85rem;
    }}

    @keyframes drift {{
        from {{ transform: translate(0,0); }}
        to {{ transform: translate(40px, 24px); }}
    }}
    @keyframes pulseRing {{
        0%, 100% {{ transform: scale(1); opacity: 0.55; }}
        50% {{ transform: scale(1.08); opacity: 0.9; }}
    }}
    @keyframes blink {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.35; }}
    }}

    @media (max-width: 900px) {{
        .hero-title {{ font-size: 1.35rem; }}
        .kpi-value {{ font-size: 1.2rem; }}
    }}
    </style>
    """
