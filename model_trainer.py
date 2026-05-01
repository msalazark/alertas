"""
╔══════════════════════════════════════════════════════════════════════╗
║   MÓDULO 1 — MODEL TRAINER                                           ║
║   Carga dataset propio (CSV) → Entrena 3 modelos → Exporta Pickles  ║
╚══════════════════════════════════════════════════════════════════════╝

USO:
  # Con tu propio CSV
  python model_trainer.py --csv mi_dataset.csv \\
         --col-fecha fecha --col-hora hora --col-leads leads

  # Con datos sintéticos (para prueba)
  python model_trainer.py --synthetic

  # Especificar carpeta de salida de modelos
  python model_trainer.py --csv mi_dataset.csv --models-dir ./models

SALIDAS (en --models-dir, default: ./models/):
  ├── ridge_model.pkl       → Pipeline Ridge serializado
  ├── lgbm_model.pkl        → Pipeline LightGBM serializado
  ├── prophet_model.pkl     → Modelo Prophet serializado
  ├── model_metadata.json   → Métricas, columnas, config de cada modelo
  └── benchmark_report.png  → Gráfica comparativa del benchmark

FORMATO CSV ESPERADO (columnas mínimas obligatorias):
  - fecha     → str "YYYY-MM-DD"  (configurable con --col-fecha)
  - hora      → int 0-23          (configurable con --col-hora)
  - leads     → int >= 0          (configurable con --col-leads)

  Columnas opcionales:
  - ventas / sales → int  (si no existe, se estima con tasa histórica)
  - revenue        → float

SEPARACIÓN TRAIN / TEST:
  - Train: todos los registros excepto los últimos N días
  - Test:  últimos N días  (--test-days, default: 15)
"""

import argparse
import json
import logging
import os
import pickle
import sys
import warnings
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
from prophet import Prophet

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ModelTrainer")

# ── Paleta visual ──────────────────────────────────────────────────────
C = dict(
    bg="#F8FAFC", card="#FFFFFF", blue="#2563EB", blue_lt="#DBEAFE",
    orange="#F97316", green="#16A34A", green_lt="#DCFCE7",
    red="#DC2626", purple="#7C3AED", gray="#6B7280", dark="#1E293B",
    border="#E2E8F0",
)
MODEL_COLORS  = {"Ridge": C["blue"], "LightGBM": C["green"], "Prophet": C["purple"]}
MODEL_MARKERS = {"Ridge": "o", "LightGBM": "s", "Prophet": "^"}
RANDOM_SEED   = 42
np.random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════
# 1. INGESTA Y VALIDACIÓN DEL DATASET
# ══════════════════════════════════════════════════════════════════════

def load_and_validate(
    csv_path: str,
    col_fecha:  str = "fecha",
    col_hora:   str = "hora",
    col_leads:  str = "leads",
    col_ventas: Optional[str] = None,
    col_revenue: Optional[str] = None,
    business_start: int = 8,
    business_end:   int = 20,
) -> pd.DataFrame:
    """
    Carga el CSV del usuario y lo normaliza al schema interno.

    Schema interno resultante:
      timestamp, date, hour, weekday, day_idx, leads, sales, revenue
    """
    logger.info(f"📂 Cargando dataset: {csv_path}")

    # ── Lectura con detección automática de separador ──────────────
    for sep in [",", ";", "\t", "|"]:
        try:
            df_raw = pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig")
            if df_raw.shape[1] > 1:
                break
        except Exception:
            continue
    else:
        raise ValueError(f"No se pudo leer {csv_path}. Verifica el formato.")

    logger.info(f"   Filas raw: {len(df_raw):,} | Columnas: {list(df_raw.columns)}")

    # ── Validar columnas obligatorias ──────────────────────────────
    missing = [c for c in [col_fecha, col_hora, col_leads] if c not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Columnas faltantes en el CSV: {missing}\n"
            f"Columnas disponibles: {list(df_raw.columns)}\n"
            f"Usa --col-fecha, --col-hora, --col-leads para mapearlas."
        )

    # ── Normalizar tipos ───────────────────────────────────────────
    df_raw[col_fecha] = pd.to_datetime(df_raw[col_fecha], errors="coerce")
    df_raw[col_hora]  = pd.to_numeric(df_raw[col_hora],  errors="coerce")
    df_raw[col_leads] = pd.to_numeric(df_raw[col_leads], errors="coerce")

    df_raw = df_raw.dropna(subset=[col_fecha, col_hora, col_leads])
    df_raw[col_leads] = df_raw[col_leads].clip(lower=0).astype(int)
    df_raw[col_hora]  = df_raw[col_hora].astype(int)

    # ── Filtrar horario de negocio ─────────────────────────────────
    df_raw = df_raw[
        (df_raw[col_hora] >= business_start) &
        (df_raw[col_hora] <= business_end)
    ].copy()

    # ── Construir timestamp ────────────────────────────────────────
    df_raw["timestamp"] = df_raw[col_fecha] + pd.to_timedelta(df_raw[col_hora], unit="h")

    # ── Columnas derivadas ─────────────────────────────────────────
    df_raw["date"]    = df_raw[col_fecha].dt.date
    df_raw["hour"]    = df_raw[col_hora]
    df_raw["weekday"] = df_raw["timestamp"].dt.weekday

    min_date = df_raw["date"].min()
    df_raw["day_idx"] = (pd.to_datetime(df_raw["date"]) -
                          pd.to_datetime(min_date)).dt.days

    df_raw["leads"] = df_raw[col_leads]

    # ── Ventas (opcional) ──────────────────────────────────────────
    if col_ventas and col_ventas in df_raw.columns:
        df_raw["sales"] = pd.to_numeric(df_raw[col_ventas], errors="coerce").fillna(0).clip(0).astype(int)
        logger.info(f"   Columna ventas: '{col_ventas}' ✅")
    else:
        # Estimar con tasa histórica aproximada
        avg_conv = 0.18
        df_raw["sales"] = (df_raw["leads"] * avg_conv).round().astype(int)
        logger.info("   Columna ventas: no proporcionada → estimada con conv_rate=0.18")

    # ── Revenue (opcional) ─────────────────────────────────────────
    if col_revenue and col_revenue in df_raw.columns:
        df_raw["revenue"] = pd.to_numeric(df_raw[col_revenue], errors="coerce").fillna(0).clip(0)
        logger.info(f"   Columna revenue: '{col_revenue}' ✅")
    else:
        df_raw["revenue"] = df_raw["sales"] * 850.0
        logger.info("   Columna revenue: estimada con ticket_promedio=$850")

    # ── Schema final ───────────────────────────────────────────────
    df = df_raw[["timestamp", "date", "hour", "weekday",
                 "day_idx", "leads", "sales", "revenue"]].copy()
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    logger.info(f"   ✅ Dataset listo: {len(df):,} filas | "
                f"{df['date'].min()} → {df['date'].max()} | "
                f"Leads totales: {df['leads'].sum():,}")

    _validate_quality(df)
    return df


def _validate_quality(df: pd.DataFrame):
    """Verifica calidad mínima del dataset y emite advertencias."""
    n_days  = (pd.to_datetime(df["date"].max()) -
               pd.to_datetime(df["date"].min())).days + 1
    n_zeros = (df["leads"] == 0).sum()
    pct_zeros = n_zeros / len(df) * 100

    if n_days < 30:
        logger.warning(f"⚠️  Dataset de solo {n_days} días. "
                       "Se recomienda mínimo 30 días para un pronóstico confiable.")
    if pct_zeros > 30:
        logger.warning(f"⚠️  {pct_zeros:.1f}% de registros con leads=0. "
                       "Verifica si hay horas fuera del horario de negocio.")
    if df["leads"].std() / max(df["leads"].mean(), 1) > 2:
        logger.warning("⚠️  Alta variabilidad en leads (CV > 2). "
                       "Considera limpiar outliers antes de entrenar.")


# ══════════════════════════════════════════════════════════════════════
# 2. DATOS SINTÉTICOS (modo fallback / testing)
# ══════════════════════════════════════════════════════════════════════

def generate_synthetic(n_days: int = 90) -> pd.DataFrame:
    """Genera dataset sintético realista para modo --synthetic."""
    logger.info(f"🔬 Generando datos sintéticos ({n_days} días)...")
    HOURLY = {8: 0.06, 9: 0.10, 10: 0.12, 11: 0.11, 12: 0.08,
              13: 0.07, 14: 0.09, 15: 0.10, 16: 0.09, 17: 0.08,
              18: 0.07, 19: 0.05, 20: 0.02}
    WD_F   = {0: 1.10, 1: 1.15, 2: 1.05, 3: 1.20, 4: 1.08, 5: 0.60, 6: 0.35}

    end   = datetime.now().replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=n_days)

    records = []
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
        records.append(dict(
            timestamp=ts, date=ts.date(), hour=h, weekday=wd,
            day_idx=day_idx, leads=leads,
            sales=sales, revenue=round(sales * np.random.normal(850, 120), 2)
        ))
    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    logger.info(f"   ✅ Datos sintéticos: {len(df):,} filas")
    return df


# ══════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════

FEATURE_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "trend", "is_weekend", "hour_num", "weekday_num"]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
    X["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
    X["dow_sin"]     = np.sin(2 * np.pi * df["weekday"] / 7)
    X["dow_cos"]     = np.cos(2 * np.pi * df["weekday"] / 7)
    X["trend"]       = df["day_idx"] / max(df["day_idx"].max(), 1)
    X["is_weekend"]  = (df["weekday"] >= 5).astype(int)
    X["hour_num"]    = df["hour"]
    X["weekday_num"] = df["weekday"]
    return X[FEATURE_COLS]


# ══════════════════════════════════════════════════════════════════════
# 4. ENTRENAMIENTO DE MODELOS
# ══════════════════════════════════════════════════════════════════════

def split_data(df: pd.DataFrame, test_days: int = 15):
    cutoff = pd.to_datetime(df["date"].max()) - timedelta(days=test_days)
    train  = df[pd.to_datetime(df["date"]) <= cutoff].copy()
    test   = df[pd.to_datetime(df["date"]) >  cutoff].copy()
    logger.info(f"   Train: {len(train):,} registros ({train['date'].min()} → {train['date'].max()})")
    logger.info(f"   Test:  {len(test):,} registros ({test['date'].min()} → {test['date'].max()})")
    return train, test


# ── 4a. Ridge ──────────────────────────────────────────────────────────
def train_ridge(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    t0 = datetime.now()
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=10.0)),
    ])
    X_tr = build_features(train)
    X_te = build_features(test)
    pipeline.fit(X_tr, train["leads"])
    train_ms = (datetime.now() - t0).total_seconds() * 1000

    preds = np.maximum(0, pipeline.predict(X_te))
    actual = test["leads"].values
    metrics = _metrics(actual, preds)

    # Residuos para intervalos de confianza en inferencia
    train_preds = np.maximum(0, pipeline.predict(X_tr))
    residuals_std = float(np.std(train["leads"].values - train_preds))

    logger.info(f"   🔵 Ridge    → RMSE={metrics['rmse']:.3f} | MAE={metrics['mae']:.3f} | "
                f"MAPE={metrics['mape']:.1f}% | {train_ms:.0f}ms")

    return dict(
        model=pipeline, name="Ridge",
        preds_test=preds, metrics=metrics,
        residuals_std=residuals_std,
        train_ms=train_ms,
        feature_cols=FEATURE_COLS,
    )


# ── 4b. LightGBM ──────────────────────────────────────────────────────
def train_lightgbm(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    t0 = datetime.now()
    params = dict(
        objective="regression", metric="rmse",
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        verbose=-1, random_state=RANDOM_SEED,
    )
    X_tr = build_features(train)
    X_te = build_features(test)

    val_cut = int(len(X_tr) * 0.80)
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr.iloc[:val_cut], train["leads"].iloc[:val_cut],
        eval_set=[(X_tr.iloc[val_cut:], train["leads"].iloc[val_cut:])],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    )
    train_ms = (datetime.now() - t0).total_seconds() * 1000

    preds   = np.maximum(0, model.predict(X_te))
    actual  = test["leads"].values
    metrics = _metrics(actual, preds)

    # Residuos en validación interna
    val_preds = np.maximum(0, model.predict(X_tr.iloc[val_cut:]))
    residuals_std = float(np.std(train["leads"].iloc[val_cut:].values - val_preds))

    logger.info(f"   🟢 LightGBM → RMSE={metrics['rmse']:.3f} | MAE={metrics['mae']:.3f} | "
                f"MAPE={metrics['mape']:.1f}% | {train_ms:.0f}ms | "
                f"n_trees={model.best_iteration_}")

    return dict(
        model=model, name="LightGBM",
        preds_test=preds, metrics=metrics,
        residuals_std=residuals_std,
        train_ms=train_ms,
        feature_cols=FEATURE_COLS,
        feature_importance=dict(zip(FEATURE_COLS, model.feature_importances_.tolist())),
        best_iteration=int(model.best_iteration_),
    )


# ── 4c. Prophet ────────────────────────────────────────────────────────
def train_prophet(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    t0 = datetime.now()
    prophet_train = train[["timestamp", "leads"]].rename(
        columns={"timestamp": "ds", "leads": "y"}
    )
    model = Prophet(
        yearly_seasonality=False, weekly_seasonality=True,
        daily_seasonality=True, seasonality_mode="multiplicative",
        changepoint_prior_scale=0.15, seasonality_prior_scale=10.0,
        interval_width=0.80,
    )
    model.add_seasonality(name="business_day", period=1, fourier_order=8)
    model.fit(prophet_train)
    train_ms = (datetime.now() - t0).total_seconds() * 1000

    future_test = pd.DataFrame({"ds": test["timestamp"].values})
    fc = model.predict(future_test)
    preds  = np.maximum(0, fc["yhat"].values)
    actual = test["leads"].values
    metrics = _metrics(actual, preds)

    logger.info(f"   🟣 Prophet  → RMSE={metrics['rmse']:.3f} | MAE={metrics['mae']:.3f} | "
                f"MAPE={metrics['mape']:.1f}% | {train_ms:.0f}ms")

    return dict(
        model=model, name="Prophet",
        preds_test=preds, metrics=metrics,
        residuals_std=float(np.std(actual - preds)),
        train_ms=train_ms,
        feature_cols=None,  # Prophet no usa feature matrix
    )


def _metrics(actual: np.ndarray, preds: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(actual, preds)))
    mae  = float(mean_absolute_error(actual, preds))
    mape = float(np.mean(np.abs((actual - preds) / np.maximum(actual, 1))) * 100)
    r2   = float(1 - np.sum((actual - preds)**2) / np.sum((actual - actual.mean())**2))
    return dict(rmse=round(rmse, 4), mae=round(mae, 4),
                mape=round(mape, 2), r2=round(r2, 4))


# ══════════════════════════════════════════════════════════════════════
# 5. SELECCIÓN DEL MEJOR MODELO
# ══════════════════════════════════════════════════════════════════════

def select_best(results: list[dict]) -> dict:
    """
    Score compuesto normalizado: 50% RMSE + 30% MAE + 20% MAPE.
    Menor score = mejor.
    """
    arr = np.array([[r["metrics"]["rmse"],
                     r["metrics"]["mae"],
                     r["metrics"]["mape"]] for r in results])
    mins  = arr.min(axis=0)
    maxs  = arr.max(axis=0)
    denom = np.where(maxs - mins == 0, 1, maxs - mins)
    norm  = (arr - mins) / denom
    scores = norm @ np.array([0.50, 0.30, 0.20])

    best_idx = int(np.argmin(scores))
    logger.info(f"\n{'─'*55}")
    logger.info("🏆 RANKING DE MODELOS")
    for i, (r, s) in enumerate(zip(results, scores)):
        star = " ← GANADOR" if i == best_idx else ""
        logger.info(f"   {r['name']:<10} score={s:.4f}{star}")
    logger.info(f"{'─'*55}")

    # Agregar scores al resultado
    for r, s in zip(results, scores):
        r["composite_score"] = float(round(s, 6))
    results[best_idx]["is_best"] = True
    return results[best_idx]


# ══════════════════════════════════════════════════════════════════════
# 6. EXPORTAR PICKLES
# ══════════════════════════════════════════════════════════════════════

def export_models(results: list[dict], best: dict,
                  models_dir: str, df: pd.DataFrame, test_days: int):
    """Serializa cada modelo como pickle + genera metadata JSON."""
    Path(models_dir).mkdir(parents=True, exist_ok=True)

    metadata = {
        "exported_at":   datetime.now().isoformat(),
        "dataset_rows":  len(df),
        "date_range":    [str(df["date"].min()), str(df["date"].max())],
        "train_days":    int((pd.to_datetime(df["date"].max()) - pd.to_datetime(df["date"].min())).days - test_days),
        "test_days":     test_days,
        "business_hours":[8, 20],
        "feature_cols":  FEATURE_COLS,
        "best_model":    best["name"],
        "models": [],
    }

    for r in results:
        pkl_name = f"{r['name'].lower()}_model.pkl"
        pkl_path = Path(models_dir) / pkl_name

        # Empaquetar todo lo necesario para inferencia
        package = {
            "name":          r["name"],
            "model":         r["model"],
            "residuals_std": r["residuals_std"],
            "feature_cols":  r.get("feature_cols"),
            "metrics":       r["metrics"],
            "composite_score": r.get("composite_score"),
            "is_best":       r.get("is_best", False),
            "exported_at":   datetime.now().isoformat(),
            "extra": {k: v for k, v in r.items()
                      if k not in ["model", "preds_test", "metrics",
                                   "residuals_std", "feature_cols",
                                   "composite_score", "is_best", "name"]},
        }

        with open(pkl_path, "wb") as f:
            pickle.dump(package, f, protocol=pickle.HIGHEST_PROTOCOL)

        size_kb = pkl_path.stat().st_size / 1024
        logger.info(f"   💾 {pkl_name} → {size_kb:.1f} KB")

        metadata["models"].append({
            "name":            r["name"],
            "pickle_file":     pkl_name,
            "size_kb":         round(size_kb, 1),
            "is_best":         r.get("is_best", False),
            "composite_score": r.get("composite_score"),
            "metrics":         r["metrics"],
            "train_ms":        round(r.get("train_ms", 0), 1),
        })

    meta_path = Path(models_dir) / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"   📄 model_metadata.json guardado")

    return metadata


# ══════════════════════════════════════════════════════════════════════
# 7. VISUALIZACIÓN DEL BENCHMARK
# ══════════════════════════════════════════════════════════════════════

def plot_benchmark(results: list[dict], best: dict,
                   train: pd.DataFrame, test: pd.DataFrame,
                   models_dir: str):
    out_path = Path(models_dir) / "benchmark_report.png"
    actual   = test["leads"].values
    sample   = min(len(test), 100)
    idx      = np.arange(sample)
    x_act    = actual[-sample:]
    ts_lbl   = test["timestamp"].dt.strftime("%d/%m %H:00").values[-sample:]

    fig = plt.figure(figsize=(20, 13), facecolor=C["bg"])
    fig.suptitle("Benchmark de Modelos de Pronóstico — Evaluación sobre Período de Test",
                 fontsize=17, fontweight="bold", color=C["dark"], y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.50, wspace=0.33,
                           left=0.06, right=0.97, top=0.93, bottom=0.06)

    # ── Panel 1: Predicciones en test ─────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor(C["card"])
    ax1.plot(idx, x_act, color=C["orange"], linewidth=2.0,
             marker="D", markersize=3, label="Real", zorder=5)
    for r in results:
        p = r["preds_test"][-sample:]
        ax1.plot(idx, p, color=MODEL_COLORS[r["name"]], linewidth=1.8,
                 linestyle="--", marker=MODEL_MARKERS[r["name"]], markersize=3,
                 alpha=0.85, label=f"{r['name']} RMSE={r['metrics']['rmse']:.2f}", zorder=4)
    step = max(1, sample // 10)
    ax1.set_xticks(idx[::step])
    ax1.set_xticklabels(ts_lbl[::step], rotation=30, fontsize=8)
    ax1.set_title(f"Real vs Pronóstico — Período de Test ({len(test)} registros)",
                  fontsize=12, fontweight="bold", pad=8)
    ax1.set_ylabel("Leads / hora")
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.25, linestyle="--")

    # ── Panel 2: Scatter real vs predicho por modelo ───────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor(C["card"])
    for r in results:
        ax2.scatter(actual, r["preds_test"], color=MODEL_COLORS[r["name"]],
                    alpha=0.35, s=12, label=r["name"])
    mx = max(actual.max(), max(r["preds_test"].max() for r in results))
    ax2.plot([0, mx], [0, mx], "k--", alpha=0.4, linewidth=1, label="Ideal")
    ax2.set_xlabel("Real"); ax2.set_ylabel("Predicho")
    ax2.set_title("Scatter: Real vs Predicho", fontsize=11, fontweight="bold", pad=8)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.2)

    # ── Panel 3: Distribución de errores ──────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor(C["card"])
    for r in results:
        errs = r["preds_test"] - actual
        ax3.hist(errs, bins=25, alpha=0.55, color=MODEL_COLORS[r["name"]],
                 label=r["name"], edgecolor="white", linewidth=0.4)
    ax3.axvline(0, color=C["dark"], linewidth=1.2, linestyle="--")
    ax3.set_xlabel("Error (pred - real)")
    ax3.set_title("Distribución de Errores", fontsize=11, fontweight="bold", pad=8)
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.2, axis="y")

    # ── Panel 4: Error por hora del día ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor(C["card"])
    test_cp = test.copy()
    for r in results:
        test_cp[f"err_{r['name']}"] = np.abs(r["preds_test"] - actual)
    hourly_err = test_cp.groupby("hour")[
        [f"err_{r['name']}" for r in results]
    ].mean()
    for r in results:
        ax4.plot(hourly_err.index, hourly_err[f"err_{r['name']}"],
                 color=MODEL_COLORS[r["name"]], linewidth=2.0,
                 marker=MODEL_MARKERS[r["name"]], markersize=5, label=r["name"])
    ax4.set_xlabel("Hora del día"); ax4.set_ylabel("MAE promedio")
    ax4.set_title("Error Promedio por Hora", fontsize=11, fontweight="bold", pad=8)
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.2)

    # ── Panel 5: Barras de métricas comparativas ───────────────────
    ax5 = fig.add_subplot(gs[2, :2])
    ax5.set_facecolor(C["card"])
    names    = [r["name"] for r in results]
    x        = np.arange(len(names))
    w        = 0.25
    metrics_to_plot = [("RMSE", "rmse"), ("MAE", "mae")]
    colors_bars = [C["blue"], C["green"]]

    for mi, (label, key) in enumerate(metrics_to_plot):
        vals = [r["metrics"][key] for r in results]
        bars = ax5.bar(x + mi * w, vals, width=w, label=label,
                       color=[MODEL_COLORS[n] for n in names],
                       alpha=0.75 if mi == 0 else 0.5,
                       edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax5.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.03, f"{val:.2f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax5.set_xticks(x + w / 2)
    ax5.set_xticklabels(names, fontsize=11)
    ax5.set_title("RMSE y MAE por Modelo (menor = mejor)",
                  fontsize=11, fontweight="bold", pad=8)

    legend_patches = [
        mpatches.Patch(color=C["blue"],   alpha=0.75, label="RMSE"),
        mpatches.Patch(color=C["green"],  alpha=0.50, label="MAE"),
    ]
    ax5.legend(handles=legend_patches, fontsize=9)
    ax5.grid(True, alpha=0.2, axis="y")

    # ── Panel 6: Tabla resumen + ganador ──────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis("off"); ax6.set_facecolor(C["card"])
    ax6.text(0.5, 0.97, "Resumen de Métricas", ha="center", va="top",
             fontsize=12, fontweight="bold", color=C["dark"],
             transform=ax6.transAxes)

    headers = ["Modelo", "RMSE", "MAE", "MAPE", "R²", "Score"]
    col_x   = [0.02, 0.22, 0.38, 0.54, 0.70, 0.86]
    y_pos   = 0.84
    for i, h in enumerate(headers):
        ax6.text(col_x[i], y_pos, h, ha="left", va="center", fontsize=8.5,
                 fontweight="bold", color=C["gray"], transform=ax6.transAxes)
    y_pos -= 0.04
    line = plt.Line2D([0.02, 0.98], [y_pos, y_pos],
                      color=C["border"], linewidth=0.8,
                      transform=ax6.transAxes, clip_on=False)
    ax6.add_line(line)

    for ri, r in enumerate(sorted(results, key=lambda x: x.get("composite_score", 1))):
        y_pos -= 0.14
        is_b   = r.get("is_best", False)
        bg     = C["green_lt"] if is_b else (C["bg"] if ri % 2 == 0 else C["card"])
        rect   = mpatches.FancyBboxPatch((0.01, y_pos - 0.05), 0.98, 0.13,
                                          boxstyle="square,pad=0.0",
                                          facecolor=bg, edgecolor="none",
                                          transform=ax6.transAxes)
        ax6.add_patch(rect)
        m = r["metrics"]
        star = "★ " if is_b else ""
        vals = [
            star + r["name"],
            f"{m['rmse']:.3f}", f"{m['mae']:.3f}",
            f"{m['mape']:.1f}%", f"{m['r2']:.3f}",
            f"{r.get('composite_score', 0):.4f}",
        ]
        col = MODEL_COLORS[r["name"]] if is_b else C["dark"]
        for i, v in enumerate(vals):
            ax6.text(col_x[i], y_pos + 0.02, v, ha="left", va="center",
                     fontsize=8.5, fontweight="bold" if is_b else "normal",
                     color=col, transform=ax6.transAxes)

    fig.text(0.99, 0.01, "Attach Analytics | Lead Forecast Trainer v1.0",
             ha="right", va="bottom", fontsize=7.5, color=C["border"])

    plt.savefig(out_path, dpi=155, bbox_inches="tight",
                facecolor=C["bg"], edgecolor="none")
    plt.close()
    logger.info(f"   📊 benchmark_report.png → {out_path}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Model Trainer — Entrena y exporta modelos de pronóstico de leads",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Fuente de datos
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv",       type=str, help="Ruta al archivo CSV con datos históricos")
    src.add_argument("--synthetic", action="store_true", help="Usar datos sintéticos de prueba")

    # Mapeo de columnas
    parser.add_argument("--col-fecha",   default="fecha",   help="Nombre columna fecha (default: fecha)")
    parser.add_argument("--col-hora",    default="hora",    help="Nombre columna hora  (default: hora)")
    parser.add_argument("--col-leads",   default="leads",   help="Nombre columna leads (default: leads)")
    parser.add_argument("--col-ventas",  default=None,      help="Nombre columna ventas (opcional)")
    parser.add_argument("--col-revenue", default=None,      help="Nombre columna revenue (opcional)")

    # Configuración
    parser.add_argument("--test-days",   type=int, default=15,
                        help="Días para el set de evaluación (default: 15)")
    parser.add_argument("--models-dir",  default="./models",
                        help="Carpeta de salida para pickles (default: ./models)")
    parser.add_argument("--no-plot",     action="store_true",
                        help="No generar gráfica del benchmark")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("🚀 MODEL TRAINER — INICIO")
    logger.info("=" * 60)

    # 1. Cargar datos
    if args.synthetic:
        df = generate_synthetic()
    else:
        df = load_and_validate(
            csv_path=args.csv,
            col_fecha=args.col_fecha,
            col_hora=args.col_hora,
            col_leads=args.col_leads,
            col_ventas=args.col_ventas,
            col_revenue=args.col_revenue,
        )

    # 2. Split
    train, test = split_data(df, test_days=args.test_days)

    # 3. Entrenar los 3 modelos
    logger.info("\n📐 Entrenando modelos...")
    r_ridge   = train_ridge(train, test)
    r_lgbm    = train_lightgbm(train, test)
    r_prophet = train_prophet(train, test)
    results   = [r_ridge, r_lgbm, r_prophet]

    # 4. Seleccionar mejor
    best = select_best(results)

    # 5. Exportar pickles + metadata
    logger.info(f"\n💾 Exportando modelos → {args.models_dir}/")
    metadata = export_models(results, best, args.models_dir, df, args.test_days)

    # 6. Gráfica
    if not args.no_plot:
        logger.info("\n📊 Generando benchmark_report.png...")
        plot_benchmark(results, best, train, test, args.models_dir)

    # 7. Resumen final
    logger.info(f"\n{'='*60}")
    logger.info("RESUMEN FINAL")
    logger.info(f"{'─'*60}")
    logger.info(f"  {'Modelo':<12} {'RMSE':>7} {'MAE':>7} {'MAPE':>8} {'R²':>7} {'Score':>8}")
    logger.info(f"  {'─'*55}")
    for m in sorted(metadata["models"], key=lambda x: x["composite_score"]):
        flag = " ★" if m["is_best"] else ""
        me   = m["metrics"]
        logger.info(f"  {m['name']:<12} {me['rmse']:>7.3f} {me['mae']:>7.3f} "
                    f"{me['mape']:>7.1f}% {me['r2']:>7.3f} "
                    f"{m['composite_score']:>8.4f}{flag}")
    logger.info(f"{'='*60}")
    logger.info(f"\n✅ Modelos exportados en: {args.models_dir}/")
    logger.info(f"   Mejor modelo: {best['name']}")
    logger.info(f"   Archivos: ridge_model.pkl | lgbm_model.pkl | "
                f"prophet_model.pkl | model_metadata.json | benchmark_report.png")


if __name__ == "__main__":
    main()
