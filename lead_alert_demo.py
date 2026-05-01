"""
╔══════════════════════════════════════════════════════════════════════╗
║   LEAD ALERT DEMO — Streamlit Dashboard                              ║
║   Carga modelos Pickle → Pronóstico del día → Alertas en vivo        ║
╚══════════════════════════════════════════════════════════════════════╝

REQUISITO PREVIO:
  Tener corrido model_trainer.py para generar la carpeta models/

EJECUCIÓN:
  streamlit run lead_alert_demo.py
"""

import io
import json
import logging
import pickle
import warnings
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import streamlit as st
try:
    from notifier import EmailNotifier, build_payload_from_alert
    NOTIFIER_AVAILABLE = True
except ImportError:
    NOTIFIER_AVAILABLE = False

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ── Constantes ─────────────────────────────────────────────────────────
BUSINESS_START = 8
BUSINESS_END   = 20
AVG_TICKET     = 850.0
AVG_CONV_RATE  = 0.18
FEATURE_COLS   = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                  "trend", "is_weekend", "hour_num", "weekday_num"]

MODEL_COLORS = {"Ridge": "#2563EB", "LightGBM": "#16A34A", "Prophet": "#7C3AED"}
LEVEL_META   = {
    "CRITICAL":    ("🔴", "#FEF2F2", "#DC2626", "CRÍTICO"),
    "WARNING":     ("⚠️",  "#FEFCE8", "#CA8A04", "ADVERTENCIA"),
    "OPPORTUNITY": ("🟢", "#F0FDF4", "#16A34A", "OPORTUNIDAD"),
    "INFO":        ("ℹ️",  "#EFF6FF", "#2563EB", "INFO"),
}

# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
    X["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
    X["dow_sin"]     = np.sin(2 * np.pi * df["weekday"] / 7)
    X["dow_cos"]     = np.cos(2 * np.pi * df["weekday"] / 7)
    X["trend"]       = df.get("day_idx", pd.Series(1.0, index=df.index)) / 90.0
    X["is_weekend"]  = (df["weekday"] >= 5).astype(int)
    X["hour_num"]    = df["hour"]
    X["weekday_num"] = df["weekday"]
    return X[FEATURE_COLS]


def generate_synthetic(n_days: int = 90) -> pd.DataFrame:
    HOURLY = {8: 0.06, 9: 0.10, 10: 0.12, 11: 0.11, 12: 0.08,
              13: 0.07, 14: 0.09, 15: 0.10, 16: 0.09, 17: 0.08,
              18: 0.07, 19: 0.05, 20: 0.02}
    WD_F   = {0: 1.10, 1: 1.15, 2: 1.05, 3: 1.20, 4: 1.08, 5: 0.60, 6: 0.35}
    np.random.seed(42)
    end   = datetime.now().replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=n_days)
    rows  = []
    for ts in pd.date_range(start=start, end=end, freq="h"):
        h, wd = ts.hour, ts.weekday()
        if h < 8 or h > 20:
            continue
        day_idx = (ts.date() - start.date()).days
        trend   = 1.0 + 0.15 * (day_idx / n_days)
        base    = 120 * HOURLY.get(h, 0) * WD_F.get(wd, 1.0) * trend
        event   = np.random.choice([0.55, 1.0, 1.0, 1.35], p=[0.03, 0.72, 0.15, 0.10])
        leads   = max(0, int(round(base * event * np.random.normal(1.0, 0.18))))
        conv    = np.random.beta(1.8, 10)
        sales   = max(0, int(round(leads * conv)))
        rows.append(dict(timestamp=ts, date=ts.date(), hour=h, weekday=wd,
                         day_idx=day_idx, leads=leads, sales=sales,
                         revenue=round(sales * np.random.normal(850, 120), 2)))
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_models(models_dir: str) -> dict:
    packages, metadata = {}, {}
    path = Path(models_dir)
    meta_path = path / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    for pkl in sorted(path.glob("*_model.pkl")):
        try:
            with open(pkl, "rb") as f:
                pkg = pickle.load(f)
            packages[pkg["name"]] = pkg
        except Exception as e:
            st.warning(f"No se pudo cargar {pkl.name}: {e}")
    return {"packages": packages, "metadata": metadata}


def predict_day(package: dict, target: date) -> pd.DataFrame:
    rows = []
    for h in range(BUSINESS_START, BUSINESS_END + 1):
        ts = datetime.combine(target, datetime.min.time()).replace(hour=h)
        rows.append(dict(timestamp=ts, date=target, hour=h,
                         weekday=ts.weekday(), day_idx=90))
    grid  = pd.DataFrame(rows)
    model = package["model"]
    name  = package["name"]
    if name == "Prophet":
        fc    = model.predict(pd.DataFrame({"ds": grid["timestamp"].values}))
        preds = np.maximum(0, fc["yhat"].values)
    else:
        preds = np.maximum(0, model.predict(build_features(grid)))
    ci = 1.5 * package.get("residuals_std", 2.0)
    return pd.DataFrame({
        "hour":         grid["hour"].values,
        "timestamp":    grid["timestamp"].values,
        "pred_leads":   np.round(preds, 1),
        "ci_lower":     np.maximum(0, np.round(preds - ci, 1)),
        "ci_upper":     np.round(preds + ci, 1),
        "pred_revenue": np.round(preds * AVG_CONV_RATE * AVG_TICKET, 2),
    })


def eval_alerts(forecast: pd.DataFrame, actuals: pd.DataFrame,
                warn_pct: float, crit_pct: float, opp_pct: float) -> pd.DataFrame:
    rows = []
    suppressed = set()
    fc_map  = forecast.set_index("hour")
    act_map = actuals.set_index("hora")
    for h in range(BUSINESS_START, BUSINESS_END + 1):
        if h not in act_map.index or h not in fc_map.index:
            continue
        al  = float(act_map.loc[h, "leads"])
        fl  = float(fc_map.loc[h, "pred_leads"])
        if fl <= 0:
            continue
        dev = (al - fl) / fl
        if dev <= -crit_pct:       lvl = "CRITICAL"
        elif dev <= -warn_pct:     lvl = "WARNING"
        elif dev >= opp_pct:       lvl = "OPPORTUNITY"
        elif abs(dev) >= 0.05:     lvl = "INFO"
        else:                      continue
        key = f"{h}"
        if lvl in ("WARNING", "CRITICAL", "OPPORTUNITY"):
            if key in suppressed:
                continue
            suppressed.add(key)
        rows.append({"hour": h, "level": lvl, "actual": al,
                     "forecast": fl, "deviation_pct": dev})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["hour", "level", "actual", "forecast", "deviation_pct"])


def make_chart(forecast: pd.DataFrame, actuals: Optional[pd.DataFrame],
               alerts_df: pd.DataFrame, model_name: str) -> plt.Figure:
    hours    = forecast["hour"].values
    fc_l     = forecast["pred_leads"].values
    ci_lo    = forecast["ci_lower"].values
    ci_hi    = forecast["ci_upper"].values
    line_col = MODEL_COLORS.get(model_name, "#2563EB")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    facecolor="#F8FAFC",
                                    gridspec_kw={"hspace": 0.45})
    for ax in (ax1, ax2):
        ax.set_facecolor("white")

    # ── Panel 1: Leads ────────────────────────────────────────────
    ax1.fill_between(hours, ci_lo, ci_hi, alpha=0.15, color=line_col, label="IC 80%")
    ax1.plot(hours, fc_l, "--", color=line_col, linewidth=2.5,
             label=f"Pronóstico ({model_name})", zorder=4)

    if actuals is not None and not actuals.empty:
        act_map = actuals.set_index("hora")
        act_l   = [float(act_map.loc[h, "leads"]) if h in act_map.index
                   else np.nan for h in hours]
        ax1.plot(hours, act_l, "o-", color="#F97316", linewidth=2.5,
                 markersize=7, label="Real", zorder=5)

        col_map = {"CRITICAL": "#DC2626", "WARNING": "#CA8A04",
                   "OPPORTUNITY": "#16A34A", "INFO": "#2563EB"}
        for _, row in alerts_df.iterrows():
            h   = int(row["hour"])
            col = col_map.get(row["level"], "#6B7280")
            ax1.axvspan(h - 0.45, h + 0.45, color=col + "22", zorder=1)
            hidx = np.where(hours == h)[0]
            if len(hidx) and not np.isnan(act_l[hidx[0]]):
                dev = row["deviation_pct"]
                ax1.annotate(f"{dev*100:+.0f}%",
                             xy=(h, act_l[hidx[0]]),
                             xytext=(0, 12 if dev > 0 else -18),
                             textcoords="offset points", ha="center",
                             fontsize=8, fontweight="bold", color=col)

    ax1.set_xticks(hours)
    ax1.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=30, fontsize=8)
    ax1.set_title("Leads por Hora: Pronóstico vs Real", fontsize=13,
                  fontweight="bold", pad=8)
    ax1.set_ylabel("Leads / hora")
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.22, linestyle="--")

    # ── Panel 2: Revenue acumulado ────────────────────────────────
    cum_fc = np.nancumsum(forecast["pred_revenue"].values)
    ax2.fill_between(hours, cum_fc * 0.80, cum_fc * 1.20,
                     alpha=0.10, color=line_col)
    ax2.plot(hours, cum_fc, "--", color=line_col, linewidth=2.5,
             label="Revenue proyectado")

    if actuals is not None and not actuals.empty:
        act_map = actuals.set_index("hora")
        act_rev = [float(act_map.loc[h, "revenue"]) if h in act_map.index
                   else np.nan for h in hours]
        ax2.plot(hours, np.nancumsum(act_rev), "D-", color="#F97316",
                 linewidth=2.5, markersize=5, label="Revenue real")

    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.set_xticks(hours)
    ax2.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=30, fontsize=8)
    ax2.set_title("Revenue Acumulado del Día ($)", fontsize=13, fontweight="bold", pad=8)
    ax2.set_ylabel("Revenue ($)")
    ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax2.grid(True, alpha=0.22, linestyle="--")

    fig.text(0.99, 0.005, "Attach Analytics · Lead Alert Demo",
             ha="right", va="bottom", fontsize=7.5, color="#CBD5E1")
    return fig


# ══════════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Lead Alert Demo",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""<style>
    div[data-testid="metric-container"] {
        background:white; border-radius:10px; padding:0.8rem;
        box-shadow:0 1px 4px rgba(0,0,0,0.07);
    }
    </style>""", unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────
    c1, c2 = st.columns([6, 2])
    with c1:
        st.title("🎯 Lead Alert System")
        st.caption("Pronóstico horario de leads · Motor de alertas en vivo · Attach Analytics")
    with c2:
        st.markdown(
            f"<br><p style='text-align:right;color:#6B7280;font-size:0.85rem'>"
            f"🕐 {datetime.now().strftime('%d/%m/%Y %H:%M')}</p>",
            unsafe_allow_html=True)
    st.divider()

    # ══════════════════════════════════════════════════════════════
    # SIDEBAR
    # ══════════════════════════════════════════════════════════════
    with st.sidebar:
        st.header("⚙️ Configuración")

        # 1. Modelos
        st.subheader("1. Carpeta de modelos")
        models_dir = st.text_input("Ruta (generada por model_trainer.py)",
                                   value="./models")
        if st.button("📦 Cargar modelos", type="primary", use_container_width=True):
            if not Path(models_dir).exists():
                st.error("Carpeta no encontrada. Ejecuta:\n```\npython model_trainer.py --synthetic\n```")
                st.stop()
            with st.spinner("Cargando..."):
                st.session_state["registry"] = load_models(models_dir)
            st.success(f"✅ {len(st.session_state['registry']['packages'])} modelos cargados")

        if "registry" not in st.session_state:
            # Intentar cargar automáticamente si existe ./models
            if Path("./models").exists() and list(Path("./models").glob("*_model.pkl")):
                with st.spinner("Cargando modelos automáticamente..."):
                    st.session_state["registry"] = load_models("./models")
            else:
                st.info("👆 Ingresa la ruta y presiona **Cargar modelos**\n\n"
                        "O ejecuta primero:\n```\npython model_trainer.py --synthetic\n```")
                st.stop()

        registry  = st.session_state["registry"]
        packages  = registry["packages"]
        metadata  = registry.get("metadata", {})
        best_name = metadata.get("best_model", list(packages.keys())[0])

        st.markdown("**Modelos disponibles:**")
        for name, pkg in packages.items():
            m    = pkg["metrics"]
            icon = {"Ridge": "🔵", "LightGBM": "🟢", "Prophet": "🟣"}.get(name, "⚪")
            star = "★ " if name == best_name else ""
            st.markdown(f"{icon} **{star}{name}** RMSE=`{m['rmse']:.3f}` MAPE=`{m['mape']:.1f}%`")

        st.divider()

        # 2. Modelo activo
        st.subheader("2. Modelo activo")
        names      = list(packages.keys())
        def_idx    = names.index(best_name) if best_name in names else 0
        sel_model  = st.selectbox("Seleccionar modelo", names, index=def_idx)
        active_pkg = packages[sel_model]

        st.divider()

        # 3. Fecha
        st.subheader("3. Fecha objetivo")
        target_date = st.date_input("Día a pronosticar", value=datetime.now().date())

        st.divider()

        # 4. Datos reales
        st.subheader("4. Datos reales del día")
        data_mode = st.radio("Fuente", ["Simular (demo)", "Cargar CSV", "Sin datos reales"])

        actuals_df = None

        if data_mode == "Cargar CSV":
            uploaded = st.file_uploader("CSV con hora, leads [, ventas, revenue]",
                                        type=["csv"])
            if uploaded:
                try:
                    raw = pd.read_csv(uploaded)
                    raw.columns = raw.columns.str.strip().str.lower()
                    cmap = {}
                    for std, aliases in [
                        ("hora",    ["hora", "hour", "hr"]),
                        ("leads",   ["leads", "lead", "captaciones"]),
                        ("ventas",  ["ventas", "sales"]),
                        ("revenue", ["revenue", "ingresos"]),
                    ]:
                        for a in aliases:
                            if a in raw.columns:
                                cmap[a] = std; break
                    raw = raw.rename(columns=cmap)
                    if "ventas"  not in raw.columns:
                        raw["ventas"]  = (raw["leads"] * AVG_CONV_RATE).round().astype(int)
                    if "revenue" not in raw.columns:
                        raw["revenue"] = raw["ventas"] * AVG_TICKET
                    actuals_df = raw[raw["hora"].between(BUSINESS_START, BUSINESS_END)].copy()
                    st.success(f"✅ {len(actuals_df)} horas cargadas")
                except Exception as e:
                    st.error(f"Error: {e}")

        st.divider()

        # 5. Umbrales
        st.subheader("5. Umbrales de alerta")
        warn_pct = st.slider("⚠️ WARNING (%)",     5,  40, 15, step=5) / 100
        crit_pct = st.slider("🔴 CRITICAL (%)",    10, 60, 30, step=5) / 100
        opp_pct  = st.slider("🟢 OPPORTUNITY (%)", 5,  50, 20, step=5) / 100

    # ══════════════════════════════════════════════════════════════
    # CUERPO PRINCIPAL
    # ══════════════════════════════════════════════════════════════

    # Pronóstico
    with st.spinner(f"Generando pronóstico con {sel_model}..."):
        forecast = predict_day(active_pkg, target_date)

    # Datos reales
    if data_mode == "Simular (demo)" and actuals_df is None:
        np.random.seed(99)
        rows = []
        for _, row in forecast.iterrows():
            h  = int(row["hour"])
            fc = row["pred_leads"]
            f  = (1.40 if h == 10 else 0.55 if h == 14
                  else 0.78 if h == 16 else np.random.normal(1.0, 0.12))
            al = max(0, int(round(fc * f)))
            av = max(0, int(round(al * AVG_CONV_RATE)))
            rows.append({"hora": h, "leads": al, "ventas": av,
                         "revenue": av * np.random.normal(AVG_TICKET, 80)})
        actuals_df = pd.DataFrame(rows)

    # Alertas
    alerts_df = pd.DataFrame(columns=["hour", "level", "actual",
                                       "forecast", "deviation_pct"])
    if actuals_df is not None and not actuals_df.empty:
        alerts_df = eval_alerts(forecast, actuals_df, warn_pct, crit_pct, opp_pct)

    # ── MÉTRICAS ──────────────────────────────────────────────────
    st.subheader(f"📊 Resumen — {target_date.strftime('%A %d/%m/%Y')}")

    fc_l = float(forecast["pred_leads"].sum())
    fc_r = float(forecast["pred_revenue"].sum())

    if actuals_df is not None and not actuals_df.empty:
        ac_l   = float(actuals_df["leads"].sum())
        ac_r   = float(actuals_df["revenue"].sum())
        ac_v   = float(actuals_df["ventas"].sum())
        dev_l  = (ac_l - fc_l) / max(fc_l, 1)
        dev_r  = (ac_r - fc_r) / max(fc_r, 1)
        conv   = ac_v / max(ac_l, 1) * 100
    else:
        ac_l = ac_r = dev_l = dev_r = conv = None

    cols = st.columns(5)
    cols[0].metric("🎯 Leads pron.", f"{fc_l:.0f}")
    cols[1].metric("📥 Leads reales",
                   f"{ac_l:.0f}" if ac_l is not None else "—",
                   delta=f"{dev_l*100:+.1f}%" if dev_l is not None else None)
    cols[2].metric("💰 Revenue pron.", f"${fc_r:,.0f}")
    cols[3].metric("💵 Revenue real",
                   f"${ac_r:,.0f}" if ac_r is not None else "—",
                   delta=f"{dev_r*100:+.1f}%" if dev_r is not None else None)
    cols[4].metric("🔄 Conv. Rate",
                   f"{conv:.1f}%" if conv is not None else f"{AVG_CONV_RATE*100:.0f}% est.")

    st.divider()

    # ── GRÁFICA + ALERTAS ─────────────────────────────────────────
    col_g, col_a = st.columns([3, 1])

    with col_g:
        st.subheader("📈 Pronóstico Horario")
        fig = make_chart(forecast, actuals_df, alerts_df, sel_model)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_a:
        st.subheader("🚨 Alertas")

        if alerts_df.empty:
            st.success("✅ Sin alertas\nComportamiento normal.")
        else:
            order = {"CRITICAL": 0, "WARNING": 1, "OPPORTUNITY": 2, "INFO": 3}
            for _, row in alerts_df.sort_values(
                "level", key=lambda x: x.map(order)
            ).iterrows():
                icon, bg, fc_col, label = LEVEL_META.get(
                    row["level"], ("❓", "#F3F4F6", "#6B7280", row["level"]))
                sign = "+" if row["deviation_pct"] > 0 else ""
                st.markdown(
                    f"<div style='background:{bg};border-left:4px solid {fc_col};"
                    f"border-radius:6px;padding:0.5rem 0.8rem;margin-bottom:0.4rem;'>"
                    f"<b style='color:{fc_col}'>{icon} {label} — {int(row['hour']):02d}:00</b><br>"
                    f"<span style='font-size:0.82rem;color:#374151'>"
                    f"Real: <b>{row['actual']:.0f}</b> · Pron: <b>{row['forecast']:.0f}</b> · "
                    f"Desv: <b>{sign}{row['deviation_pct']*100:.1f}%</b>"
                    f"</span></div>",
                    unsafe_allow_html=True,
                )

            # Mini resumen
            st.divider()
            counts = alerts_df["level"].value_counts()
            for lvl, icon, _, _, label in [
                ("CRITICAL",    "🔴", None, None, "Críticos"),
                ("WARNING",     "⚠️",  None, None, "Warnings"),
                ("OPPORTUNITY", "🟢", None, None, "Oportunidades"),
                ("INFO",        "ℹ️",  None, None, "Info"),
            ]:
                n = counts.get(lvl, 0)
                if n:
                    st.metric(f"{icon} {label}", n)

    st.divider()

    # ── TABLA DETALLADA ───────────────────────────────────────────
    st.subheader("📋 Detalle Hora a Hora")
    fc_map  = forecast.set_index("hour")
    act_map = actuals_df.set_index("hora") if actuals_df is not None else None
    al_map  = alerts_df.set_index("hour") if not alerts_df.empty else None

    rows = []
    for h in range(BUSINESS_START, BUSINESS_END + 1):
        if h not in fc_map.index:
            continue
        row = {
            "Hora":          f"{h:02d}:00",
            "Leads pron.":   f"{fc_map.loc[h,'pred_leads']:.0f}",
            "IC−":           f"{fc_map.loc[h,'ci_lower']:.0f}",
            "IC+":           f"{fc_map.loc[h,'ci_upper']:.0f}",
            "Revenue pron.": f"${fc_map.loc[h,'pred_revenue']:,.0f}",
            "Leads real":    "—",
            "Desviación":    "—",
            "Alerta":        "—",
        }
        if act_map is not None and h in act_map.index:
            al  = float(act_map.loc[h, "leads"])
            fl  = float(fc_map.loc[h, "pred_leads"])
            dev = (al - fl) / max(fl, 1)
            row["Leads real"] = f"{al:.0f}"
            row["Desviación"] = f"{dev*100:+.1f}%"
        if al_map is not None and h in al_map.index:
            lvl   = al_map.loc[h, "level"]
            icons = {"CRITICAL": "🔴", "WARNING": "⚠️",
                     "OPPORTUNITY": "🟢", "INFO": "ℹ️"}
            row["Alerta"] = f"{icons.get(lvl,'')} {lvl}"
        rows.append(row)

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── BENCHMARK ─────────────────────────────────────────────────
    st.divider()
    st.subheader("🏆 Benchmark de modelos cargados")
    bench = []
    for name, pkg in packages.items():
        m = pkg["metrics"]
        bench.append({
            "Modelo":    ("★ " if name == best_name else "") + name,
            "RMSE ↓":   m["rmse"],
            "MAE ↓":    m["mae"],
            "MAPE ↓":   f"{m['mape']:.1f}%",
            "R² ↑":     m["r2"],
            "Score":    f"{pkg.get('composite_score', 0):.4f}",
            "En uso":   "✅" if name == sel_model else "",
        })
    st.dataframe(pd.DataFrame(bench).sort_values("RMSE ↓"),
                 use_container_width=True, hide_index=True)

    # ── EXPORTAR ──────────────────────────────────────────────────
    st.divider()
    st.subheader("⬇️ Exportar")

    report = {
        "generated_at": datetime.now().isoformat(),
        "target_date":  str(target_date),
        "model_used":   sel_model,
        "forecast":     forecast[["hour", "pred_leads", "ci_lower",
                                   "ci_upper", "pred_revenue"]].to_dict("records"),
        "totals": {
            "pred_leads":    round(fc_l, 1),
            "actual_leads":  round(ac_l, 1) if ac_l else None,
            "pred_revenue":  round(fc_r, 2),
            "actual_revenue":round(ac_r, 2) if ac_r else None,
        },
        "alerts": alerts_df.to_dict("records") if not alerts_df.empty else [],
    }

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "📥 Descargar daily_report.json",
            data=json.dumps(report, indent=2, default=str),
            file_name=f"daily_report_{target_date}.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        fig2 = make_chart(forecast, actuals_df, alerts_df, sel_model)
        buf  = io.BytesIO()
        fig2.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig2)
        buf.seek(0)
        st.download_button(
            "🖼️ Descargar dashboard.png",
            data=buf,
            file_name=f"alert_dashboard_{target_date}.png",
            mime="image/png",
            use_container_width=True,
        )

        # ── PANEL DE NOTIFICACIONES ─────────────────────────────
    notify_enabled = False
    notifier_obj   = None
    if notify_enabled and notifier_obj is not None and not alerts_df.empty:
        st.divider()
        st.subheader('📧 Notificaciones por Email')

        fc_map_n  = forecast.set_index('hour')

        col_n1, col_n2 = st.columns([2, 1])
        with col_n1:
            st.markdown('**Alertas listas para notificar:**')
            order = {'CRITICAL': 0, 'WARNING': 1, 'OPPORTUNITY': 2, 'INFO': 3}
            for _, row in alerts_df.sort_values('level', key=lambda x: x.map(order)).iterrows():
                icon, bg, fc_col, label = LEVEL_META.get(
                    row['level'], ('❓', '#F3F4F6', '#6B7280', row['level']))
                rcpts = notifier_obj._get_recipients(row['level'])
                rcpt_str = ', '.join(rcpts) if rcpts else '⚠️ Sin destinatarios configurados'
                st.markdown(
                    f'<div style="background:{bg};border-left:4px solid {fc_col};'
                    f'border-radius:6px;padding:0.5rem 0.8rem;margin-bottom:0.4rem;">'
                    f'<b style="color:{fc_col}">{icon} {label} — {int(row["hour"]):02d}:00</b> '
                    f'<span style="font-size:0.8rem;color:#6B7280">→ {rcpt_str}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with col_n2:
            st.markdown('**Acciones:**')

            # Botón: enviar todas las alertas
            if st.button('📤 Enviar todas las alertas', type='primary', use_container_width=True):
                with st.spinner('Enviando emails...'):
                    sent_count, skip_count = 0, 0
                    for _, row in alerts_df.iterrows():
                        payload_email = build_payload_from_alert(
                            row.to_dict(), forecast,
                            actuals_df, sel_model, str(target_date))
                        res = notifier_obj.send(payload_email)
                        if res.get('sent'):
                            sent_count += 1
                        else:
                            skip_count += 1
                if sent_count:
                    st.success(f'✅ {sent_count} email(s) enviado(s)')
                if skip_count:
                    st.info(f'⏭ {skip_count} omitido(s) (sin dest. o rate limit)')

            # Botón: test de conexión
            if st.button('🔌 Probar conexión', use_container_width=True):
                with st.spinner('Probando...'):
                    result = notifier_obj.test_connection()
                if result.get('ok'):
                    st.success(f'✅ Conexión OK ({result["provider"]})')
                else:
                    st.error(f'❌ Error: {result.get("error", "desconocido")}')

            # Botón: enviar solo CRITICAL
            if st.button('🔴 Solo alertas CRITICAL', use_container_width=True):
                crit_alerts = alerts_df[alerts_df['level'] == 'CRITICAL']
                sent = 0
                for _, row in crit_alerts.iterrows():
                    payload_email = build_payload_from_alert(
                        row.to_dict(), forecast, actuals_df, sel_model, str(target_date))
                    res = notifier_obj.send(payload_email)
                    if res.get('sent'):
                        sent += 1
                st.success(f'✅ {sent} CRITICAL enviado(s)') if sent else st.info('Sin CRITICAL o sin dest.')

    st.caption('Lead Alert System v1.0 · Attach Analytics · Ejecuta model_trainer.py para re-entrenar con tus datos.')



if __name__ == "__main__":
    main()
