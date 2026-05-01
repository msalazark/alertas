# Lead Alert System

Sistema de pronóstico y alertas de demanda sobre Google Cloud Platform.
Detecta desviaciones hora a hora durante el día comercial y notifica automáticamente al equipo.

---

## Estructura del proyecto

```
lead-alert-system/
│
├── model_trainer.py          # Entrenamiento: Ridge / LightGBM / Prophet → pickles
├── lead_alert_app.py         # Inferencia horaria + motor de alertas (CLI)
├── lead_alert_demo.py        # Dashboard interactivo (Streamlit)
├── notifier.py               # Módulo de notificaciones por email
├── notifier.env              # Variables de entorno del notifier (NO subir a git)
├── notifier.env.example      # Plantilla de configuración (sí subir a git)
├── sample_leads_dataset.csv  # Dataset de ejemplo con el formato esperado
│
├── models/                   # Generado por model_trainer.py
│   ├── ridge_model.pkl
│   ├── lightgbm_model.pkl
│   ├── prophet_model.pkl
│   ├── model_metadata.json
│   └── benchmark_report.png
│
└── README.md
```

---

## Arquitectura GCP — diseño cost-optimized

El sistema opera en cuatro ciclos independientes con `min-instances=0` en todos
los componentes. Cold starts de 5–7 s son aceptables dado que ningún ciclo
responde a usuarios en tiempo real.

```
INGESTA CONTINUA
──────────────────────────────────────────────────────────────
  Web / App
    │  gtag.js — evento de compra/lead
    ▼
  sGTM (Cloud Run · scale-to-0)
    │  BigQuery Tag nativa — streaming insert directo
    │  Sin intermediarios: no Pub/Sub, no Cloud Function
    ▼
  BQ: raw_events  (particionado por fecha · clustering: event_name)
    │
    └─► Vista materializada: vw_leads_horario
         Agrega leads/hora, revenue/hora
         Refresh automático cada 30 min

CICLO HORARIO — 07:00 a 22:00 (L–S)
──────────────────────────────────────────────────────────────
  Cloud Scheduler  (cron: 0 7-22 * * 1-6)
    ▼
  CF forecast-runner  (Gen2 · 512 MB · min-instances=0)
    │  Descarga pkl desde GCS/production/ (cache en /tmp/)
    │  Lee actuals de BQ: vw_leads_horario (horas transcurridas)
    │  Genera pronóstico para horas restantes del día
    │  Escribe en BQ: hourly_forecast
    │  Publica en Pub/Sub topic: forecast-ready
    ▼
  CF alert-evaluator  (Gen2 · 256 MB · Pub/Sub push trigger)
    │  Evalúa desviación real vs pronóstico por hora
    │  Clasifica: CRITICO / WARNING / OPORTUNIDAD / INFO
    │  Verifica cooldown en alerts_log (evita spam)
    │  Envía email si umbral superado
    └─► BQ: alerts_log

ENTRENAMIENTO — on-demand (manual)
──────────────────────────────────────────────────────────────
  Streamlit Dashboard  (botón "Entrenar ahora")
    │  ó  gcloud run jobs execute train-job  (CLI)
    ▼
  Cloud Run Job: train-job  (2 vCPU · 4 GB · timeout 60 min)
    │  Lee BQ: últimos 90 días de vw_leads_horario
    │  Entrena los 3 modelos en paralelo
    │  Evalúa en test set (últimos 15 días)
    │  Score compuesto: 50% RMSE + 30% MAE + 20% MAPE
    │  Sube pkl a GCS/staging/
    │  Compara RMSE vs GCS/production/
    │  Si mejora → promueve staging → production
    └─► BQ: model_runs (historial de métricas por run)

CICLO SEMANAL — lunes 08:00
──────────────────────────────────────────────────────────────
  Cloud Scheduler  (cron: 0 8 * * 1)
    ▼
  CF reconcile-job  (Gen2 · 512 MB · timeout 9 min)
    │  Calidad de ingesta: hits sGTM vs filas BQ (pérdida < 2%)
    │  Rendimiento del modelo: RMSE semanal vs baseline
    │  Detección de drift: PSI por franja horaria
    │  Flag retrain_needed si PSI > 0.20 o RMSE sube > 20%
    │  Escribe BQ: weekly_reconciliation
    └─► Email con reporte de semáforo R/A/V por métrica
```

### Costo mensual estimado

| Componente              | Configuración                     | USD/mes         |
|-------------------------|-----------------------------------|-----------------|
| sGTM Cloud Run          | scale-to-0, tráfico web diurno    | $5.00 – $8.00   |
| CF forecast-runner      | 330 ejecuciones × 45 s × 512 MB   | $0.15 – $0.35   |
| CF alert-evaluator      | 330 ejecuciones × 15 s × 256 MB   | $0.04 – $0.08   |
| Cloud Scheduler         | 4 jobs activos                    | $0.10           |
| BigQuery storage+queries| ~10 GB almacenado, ~50 GB queries | $0.45           |
| Cloud Storage pkl       | ~500 MB artefactos                | $0.02           |
| Pub/Sub                 | ~400 mensajes/mes                 | $0.00 free tier |
| Secret Manager          | 5 secretos activos                | $0.30           |
| Cloud Run Job (train)   | ~6 runs × 15 min × 2 vCPU × 4 GB | $0.30           |
| CF reconcile            | 4 runs/mes × 9 min × 512 MB       | $0.02           |
| **Total estimado**      |                                   | **$6.50–$9.50** |

### Versionado de modelos en Cloud Storage

```
gs://leads-model-artifacts/
├── production/          ← versión activa (forecast-runner la lee cada hora)
│     ├── lgbm_model.pkl
│     ├── ridge_model.pkl
│     ├── prophet_model.pkl
│     └── model_metadata.json
│           { "version": "20260424-143022",
│             "best_model": "LightGBM",
│             "rmse": 2.74, "mape": 23.1 }
├── staging/             ← candidato post-entrenamiento (en evaluación)
└── archive/             ← últimas 5 versiones · TTL 90 días
      └── 20260401-080000/
```

**Rollback en < 2 minutos** (sin redeploy de ninguna función):
```bash
gsutil cp -r gs://bucket/archive/20260401-080000/* gs://bucket/production/
# La siguiente ejecución horaria de forecast-runner usa la versión restaurada.
```

---

## Instalación local

```bash
pip install pandas numpy scikit-learn lightgbm prophet matplotlib streamlit
```

Versiones recomendadas: Python 3.10+, scikit-learn 1.3+, lightgbm 4.x, prophet 1.1+

---

## Uso local

### Paso 1 — Entrenar los modelos

Con tu propio CSV:
```bash
python model_trainer.py \
  --csv mi_dataset.csv \
  --col-fecha fecha \
  --col-hora  hora \
  --col-leads leads \
  --col-ventas ventas \
  --col-revenue revenue_usd
```

Con datos sintéticos (para probar sin dataset real):
```bash
python model_trainer.py --synthetic
```

Opciones adicionales:
```bash
--models-dir ./mis_modelos    # carpeta de salida (default: ./models)
--test-days  20               # días reservados para evaluación (default: 15)
--no-plot                     # omitir la gráfica del benchmark
```

### Paso 2 — Abrir el dashboard Streamlit

```bash
streamlit run lead_alert_demo.py
```

El dashboard carga los pickles de `./models/` automáticamente.
Desde la sidebar puedes cambiar el modelo activo, cargar actuals en CSV
y configurar las notificaciones por email sin tocar código.

### Paso 3 — Ejecutar alertas desde CLI

```bash
# Simulación completa del día
python lead_alert_app.py --models-dir ./models

# Con datos reales del día en curso
python lead_alert_app.py \
  --models-dir  ./models \
  --actuals-csv actuals_hoy.csv \
  --date        2026-04-24

# Con notificaciones email activadas
python lead_alert_app.py \
  --models-dir       ./models \
  --notify \
  --notify-provider  gmail \
  --notify-critical  "gerente@empresa.com,mkt@empresa.com" \
  --notify-warning   "mkt@empresa.com"
```

### Paso 4 — Configurar y verificar notificaciones

```bash
# 1. Copiar la plantilla
cp notifier.env.example notifier.env

# 2. Editar con tus credenciales (ver sección Notificaciones)
nano notifier.env

# 3. Probar sin enviar nada
python notifier.py --provider dry --level CRITICAL --to tu@email.com

# 4. Probar conexión real
python notifier.py --provider gmail --level CRITICAL --to tu@email.com
```

---

## Formato del CSV de entrada

### Dataset histórico (`model_trainer.py`)

Columnas mínimas obligatorias:

| Columna | Tipo   | Ejemplo      | Descripción                  |
|---------|--------|--------------|------------------------------|
| `fecha` | string | `2026-03-15` | Fecha en formato YYYY-MM-DD  |
| `hora`  | int    | `10`         | Hora del día (0–23)          |
| `leads` | int    | `14`         | Leads captados en esa hora   |

Columnas opcionales:

| Columna       | Tipo  | Descripción                                     |
|---------------|-------|-------------------------------------------------|
| `ventas`      | int   | Conversiones cerradas (se estima si no existe)  |
| `revenue_usd` | float | Ingreso generado (se estima si no existe)        |
| `canal`       | str   | Fuente: organic, paid, email, referral           |

Los nombres de columna son configurables con `--col-fecha`, `--col-hora`, `--col-leads`.
El separador del CSV se detecta automáticamente: `,` `;` `\t` `|`

### Actuals del día (`--actuals-csv`)

```csv
hora,leads,ventas,revenue
8,6,1,850.0
9,14,2,1700.0
10,22,4,3400.0
```

Solo `hora` y `leads` son obligatorios.

---

## Modelos disponibles

| Modelo     | Train aprox. | Precisión | Mejor para                              |
|------------|-------------|-----------|------------------------------------------|
| `Ridge`    | ~15 ms      | Base      | Interpretabilidad, datasets pequeños     |
| `LightGBM` | ~400 ms     | Alta      | Patrones no lineales, suficientes datos  |
| `Prophet`  | ~300 ms     | Alta      | Feriados, estacionalidad semanal marcada |

Score compuesto de selección: `50% RMSE + 30% MAE + 20% MAPE` (menor = mejor).

---

## Niveles de alerta

| Nivel         | Condición               | Acción recomendada                                |
|---------------|-------------------------|---------------------------------------------------|
| `CRITICAL`    | Real < pronóstico −30%  | Activar campaña de respaldo · Escalar a marketing |
| `WARNING`     | Real < pronóstico −15%  | Revisar adquisición · Validar tracking            |
| `OPPORTUNITY` | Real > pronóstico +20%  | Escalar inversión en canales activos              |
| `INFO`        | Dentro del rango ±15%   | Sin acción requerida (no notifica por email)      |

Cooldown por defecto: 1 email por nivel/hora (configurable en `notifier.env`).

---

## Notificaciones por email

El módulo `notifier.py` soporta Gmail SMTP y SendGrid. No depende de ningún
otro componente del sistema — puede usarse de forma independiente.

| Proveedor  | Costo/mes | Recomendado para     | Requisito                              |
|------------|-----------|----------------------|----------------------------------------|
| Gmail SMTP | $0        | Desarrollo / equipos pequeños | App Password en myaccount.google.com |
| SendGrid   | $0–$15    | Producción / volumen | API Key en sendgrid.com               |

### Configurar Gmail (opción más rápida)

1. Verificación en dos pasos activa en tu cuenta Google.
2. `myaccount.google.com` → Seguridad → Contraseñas de aplicación.
3. Crear contraseña para "Correo" → copiar el código de 16 caracteres.
4. Pegarlo en `notifier.env` como `GMAIL_APP_PWD`.

### Archivo `notifier.env`

Ver `notifier.env.example` para la plantilla completa con todos los campos.
Los campos mínimos para empezar son:

```ini
EMAIL_PROVIDER=gmail
GMAIL_USER=tucuenta@gmail.com
GMAIL_APP_PWD=xxxx xxxx xxxx xxxx
EMAIL_FROM=tucuenta@gmail.com
RECIPIENTS_CRITICAL=gerente@empresa.com,mkt@empresa.com
RECIPIENTS_WARNING=mkt@empresa.com
RECIPIENTS_OPPORTUNITY=ventas@empresa.com
DRY_RUN=false
```

---

## Validación de datos — conciliación semanal

Cada lunes a las 08:00 el sistema genera un reporte de calidad con:

- Tasa de pérdida sGTM → BigQuery (umbral: < 2%)
- RMSE y MAPE semanal vs baseline del modelo en producción
- PSI por franja horaria para detectar data drift
- Distribución de leads/hora: comparación vs últimas 4 semanas

**Umbrales de acción por PSI:**

| PSI promedio | Interpretación       | Acción automática              |
|-------------|----------------------|--------------------------------|
| < 0.10      | Estable              | Sin acción                     |
| 0.10 – 0.20 | Cambio moderado      | Email de monitoreo al equipo   |
| > 0.20      | Drift significativo  | Flag retrain + email urgente   |

---

## Salidas generadas

### `model_trainer.py` → carpeta `models/`

| Archivo                | Descripción                                       |
|------------------------|---------------------------------------------------|
| `ridge_model.pkl`      | Pipeline Ridge (scaler + modelo) serializado      |
| `lightgbm_model.pkl`   | LightGBM + residuos para intervalos de confianza  |
| `prophet_model.pkl`    | Modelo Prophet serializado                        |
| `model_metadata.json`  | Métricas, ranking y modelo ganador                |
| `benchmark_report.png` | Scatter, distribución de errores, MAE por hora    |

### `lead_alert_app.py` → carpeta `--out-dir`

| Archivo               | Descripción                                         |
|-----------------------|-----------------------------------------------------|
| `alert_dashboard.png` | Pronóstico vs real, revenue acumulado, KPIs, alertas |
| `daily_report.json`   | Pronóstico completo + alertas + totales del día      |

---

## Requisitos mínimos de datos

| Parámetro             | Mínimo recomendado            |
|-----------------------|-------------------------------|
| Días de historia      | 30 días (óptimo: 90 días)     |
| Horas activas por día | 8 o más horas con registros   |
| Horario de negocio    | 07:00–22:00 (configurable)    |
| Leads promedio/hora   | > 2 (menos reduce precisión)  |

---

## Créditos

Attach Analytics · Tribe Lead Data & Cloud · v1.1 · Mayo 2026
