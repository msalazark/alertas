"""
╔══════════════════════════════════════════════════════════════════════╗
║   NOTIFIER — Módulo de Alertas por Email                             ║
║   SendGrid API  ·  Gmail SMTP  ·  Plantillas HTML por nivel          ║
╚══════════════════════════════════════════════════════════════════════╝

CONFIGURACIÓN (variables de entorno o config dict):

  Opción A — Gmail SMTP (sin costo):
    EMAIL_PROVIDER   = "gmail"
    GMAIL_USER       = "tucuenta@gmail.com"
    GMAIL_APP_PWD    = "xxxx xxxx xxxx xxxx"   # App Password de Google
    EMAIL_FROM       = "tucuenta@gmail.com"

  Opción B — SendGrid (recomendado para producción):
    EMAIL_PROVIDER   = "sendgrid"
    SENDGRID_API_KEY = "SG.xxxx..."
    EMAIL_FROM       = "alertas@tudominio.com"

  Destinatarios por nivel:
    RECIPIENTS_CRITICAL    = "gerente@empresa.com,marketing@empresa.com"
    RECIPIENTS_WARNING     = "marketing@empresa.com"
    RECIPIENTS_OPPORTUNITY = "ventas@empresa.com,marketing@empresa.com"
    RECIPIENTS_INFO        = ""   # vacío = no enviar INFO por email

  Rate limiting (evitar spam):
    EMAIL_COOLDOWN_MINUTES = 60   # mínimo entre emails del mismo nivel/hora

USO DIRECTO:
  from notifier import EmailNotifier, AlertPayload, AlertLevel
  notifier = EmailNotifier.from_env()       # lee variables de entorno
  notifier = EmailNotifier.from_dict(cfg)   # o desde un dict de config

  payload = AlertPayload(
      level="CRITICAL", hour=14,
      metric="Leads", actual=6, forecast=18,
      deviation_pct=-0.66, date="2026-04-24",
      model_name="LightGBM",
      action="Activar campaña de respaldo",
      forecast_table=[...],   # opcional: lista de dicts hora→pred
  )
  result = notifier.send(payload)
  print(result)  # {"sent": True, "provider": "gmail", "recipients": [...]}
"""

import json
import logging
import os
import smtplib
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime, date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

logger = logging.getLogger("Notifier")

# ── Paleta de colores por nivel ────────────────────────────────────────
LEVEL_STYLE = {
    "CRITICAL":    {"bg": "#FEF2F2", "border": "#DC2626", "badge_bg": "#DC2626",
                    "badge_text": "#FFFFFF", "icon": "🔴", "label": "CRÍTICO",
                    "subject_prefix": "🔴 ALERTA CRÍTICA"},
    "WARNING":     {"bg": "#FEFCE8", "border": "#CA8A04", "badge_bg": "#CA8A04",
                    "badge_text": "#FFFFFF", "icon": "⚠️",  "label": "ADVERTENCIA",
                    "subject_prefix": "⚠️ Advertencia"},
    "OPPORTUNITY": {"bg": "#F0FDF4", "border": "#16A34A", "badge_bg": "#16A34A",
                    "badge_text": "#FFFFFF", "icon": "🟢", "label": "OPORTUNIDAD",
                    "subject_prefix": "🟢 Oportunidad detectada"},
    "INFO":        {"bg": "#EFF6FF", "border": "#2563EB", "badge_bg": "#2563EB",
                    "badge_text": "#FFFFFF", "icon": "ℹ️",  "label": "INFO",
                    "subject_prefix": "ℹ️ Información"},
}

DEFAULT_RECIPIENTS = {
    "CRITICAL":    [],
    "WARNING":     [],
    "OPPORTUNITY": [],
    "INFO":        [],
}


# ══════════════════════════════════════════════════════════════════════
# PAYLOAD DE ALERTA
# ══════════════════════════════════════════════════════════════════════

@dataclass
class AlertPayload:
    """Datos de una alerta lista para notificar."""
    level:          str           # CRITICAL | WARNING | OPPORTUNITY | INFO
    hour:           int           # Hora del día (8–20)
    metric:         str           # "Leads" | "Ventas"
    actual:         float         # Valor real observado
    forecast:       float         # Valor pronosticado
    deviation_pct:  float         # Desviación relativa (ej: -0.35 = -35%)
    date:           str           # "YYYY-MM-DD"
    model_name:     str           # Modelo que generó el pronóstico
    action:         str = ""      # Acción recomendada
    forecast_table: list = field(default_factory=list)  # Tabla completa del día
    actuals_table:  list = field(default_factory=list)  # Reales hasta ahora
    extra_context:  str = ""      # Texto libre adicional

    @property
    def deviation_str(self) -> str:
        sign = "+" if self.deviation_pct >= 0 else ""
        return f"{sign}{self.deviation_pct * 100:.1f}%"

    @property
    def style(self) -> dict:
        return LEVEL_STYLE.get(self.level, LEVEL_STYLE["INFO"])


# ══════════════════════════════════════════════════════════════════════
# PLANTILLA HTML DEL EMAIL
# ══════════════════════════════════════════════════════════════════════

def build_html(payload: AlertPayload, company_name: str = "Attach Analytics") -> str:
    """Genera el cuerpo HTML del email."""
    s = payload.style

    # ── Tabla de pronóstico del día ──────────────────────────────
    table_rows_html = ""
    if payload.forecast_table:
        actuals_map = {r["hora"]: r for r in payload.actuals_table} if payload.actuals_table else {}
        for row in payload.forecast_table:
            h       = row.get("hour", row.get("hora", ""))
            pred    = row.get("pred_leads", row.get("leads_pron", "—"))
            ci_lo   = row.get("ci_lower", "—")
            ci_hi   = row.get("ci_upper", "—")
            rev     = row.get("pred_revenue", "—")
            is_curr = int(h) == int(payload.hour) if str(h).isdigit() else False
            bg_row  = s["bg"] if is_curr else "#FFFFFF"
            weight  = "font-weight:700;" if is_curr else ""

            # Real si disponible
            act_row  = actuals_map.get(int(h), {})
            real_l   = act_row.get("leads", "—")
            real_dev = ""
            if real_l != "—" and str(pred).replace(".", "").isdigit():
                d = (float(real_l) - float(pred)) / max(float(pred), 1)
                sign = "+" if d >= 0 else ""
                clr  = "#16A34A" if d > 0.15 else "#DC2626" if d < -0.15 else "#374151"
                real_dev = (f"<span style='color:{clr};font-weight:600'>"
                            f"{sign}{d*100:.0f}%</span>")

            table_rows_html += f"""
            <tr style='background:{bg_row};{weight}'>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;'>{h:02d}:00</td>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:center'>{pred:.0f}</td>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:center;color:#6B7280'>{ci_lo:.0f} – {ci_hi:.0f}</td>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:center'>{real_l}</td>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:center'>{real_dev}</td>
              <td style='padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:right;color:#6B7280'>${float(rev):,.0f}</td>
            </tr>"""

        table_section = f"""
        <h3 style='color:#1E293B;font-size:15px;margin:24px 0 8px'>
          📋 Pronóstico del Día — {payload.date}
        </h3>
        <table style='width:100%;border-collapse:collapse;font-size:13px;font-family:Arial,sans-serif'>
          <thead>
            <tr style='background:#1E3A5F;color:#FFFFFF'>
              <th style='padding:8px 10px;text-align:left'>Hora</th>
              <th style='padding:8px 10px'>Leads pron.</th>
              <th style='padding:8px 10px'>IC 80%</th>
              <th style='padding:8px 10px'>Leads real</th>
              <th style='padding:8px 10px'>Desviación</th>
              <th style='padding:8px 10px;text-align:right'>Revenue pron.</th>
            </tr>
          </thead>
          <tbody>{table_rows_html}</tbody>
        </table>"""
    else:
        table_section = ""

    # ── Acción recomendada ───────────────────────────────────────
    action_html = ""
    if payload.action:
        actions = [a.strip() for a in payload.action.split("|") if a.strip()]
        action_items = "".join(
            f"<li style='margin-bottom:6px'>{a}</li>" for a in actions
        )
        action_html = f"""
        <div style='background:{s["bg"]};border-left:4px solid {s["border"]};
                    border-radius:6px;padding:14px 18px;margin:20px 0'>
          <p style='color:#1E293B;font-weight:700;margin:0 0 8px;font-size:14px'>
            ➡️ Acciones recomendadas
          </p>
          <ul style='color:#374151;margin:0;padding-left:18px;font-size:13px'>
            {action_items}
          </ul>
        </div>"""

    # ── Extra context ────────────────────────────────────────────
    extra_html = (f"<p style='color:#6B7280;font-size:12px;margin-top:12px'>"
                  f"{payload.extra_context}</p>"
                  if payload.extra_context else "")

    html = f"""
<!DOCTYPE html>
<html lang="es">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style='margin:0;padding:0;background:#F1F5F9;font-family:Arial,sans-serif'>

  <!-- Wrapper -->
  <table width='100%' cellpadding='0' cellspacing='0' style='background:#F1F5F9;padding:30px 0'>
    <tr><td align='center'>
      <table width='620' cellpadding='0' cellspacing='0'
             style='background:#FFFFFF;border-radius:12px;
                    box-shadow:0 2px 12px rgba(0,0,0,0.08);overflow:hidden'>

        <!-- Header con color de nivel -->
        <tr>
          <td style='background:{s["border"]};padding:22px 30px'>
            <table width='100%'><tr>
              <td>
                <p style='color:rgba(255,255,255,0.8);font-size:12px;margin:0 0 4px'>
                  {company_name} · Sistema de Alertas de Leads
                </p>
                <h1 style='color:#FFFFFF;font-size:22px;margin:0'>
                  {s["icon"]} Alerta {s["label"]}
                </h1>
              </td>
              <td align='right'>
                <span style='background:rgba(255,255,255,0.2);color:#FFFFFF;
                             padding:6px 14px;border-radius:20px;font-size:12px;
                             font-weight:700;letter-spacing:1px'>
                  {s["label"]}
                </span>
              </td>
            </tr></table>
          </td>
        </tr>

        <!-- Cuerpo -->
        <tr>
          <td style='padding:28px 30px'>

            <!-- Resumen del evento -->
            <table width='100%' style='background:{s["bg"]};border:1px solid {s["border"]};
                          border-radius:10px;overflow:hidden;margin-bottom:20px'>
              <tr>
                <td style='padding:14px 18px;border-right:1px solid {s["border"]};
                           text-align:center;width:25%'>
                  <p style='color:#6B7280;font-size:11px;margin:0 0 4px;text-transform:uppercase;
                             letter-spacing:0.5px'>Hora</p>
                  <p style='color:#1E293B;font-size:22px;font-weight:700;margin:0'>
                    {payload.hour:02d}:00
                  </p>
                </td>
                <td style='padding:14px 18px;border-right:1px solid {s["border"]};
                           text-align:center;width:25%'>
                  <p style='color:#6B7280;font-size:11px;margin:0 0 4px;text-transform:uppercase;
                             letter-spacing:0.5px'>Real</p>
                  <p style='color:#1E293B;font-size:22px;font-weight:700;margin:0'>
                    {payload.actual:.0f}
                  </p>
                </td>
                <td style='padding:14px 18px;border-right:1px solid {s["border"]};
                           text-align:center;width:25%'>
                  <p style='color:#6B7280;font-size:11px;margin:0 0 4px;text-transform:uppercase;
                             letter-spacing:0.5px'>Pronóstico</p>
                  <p style='color:#1E293B;font-size:22px;font-weight:700;margin:0'>
                    {payload.forecast:.0f}
                  </p>
                </td>
                <td style='padding:14px 18px;text-align:center;width:25%'>
                  <p style='color:#6B7280;font-size:11px;margin:0 0 4px;text-transform:uppercase;
                             letter-spacing:0.5px'>Desviación</p>
                  <p style='color:{s["border"]};font-size:22px;font-weight:700;margin:0'>
                    {payload.deviation_str}
                  </p>
                </td>
              </tr>
            </table>

            <!-- Contexto -->
            <p style='color:#374151;font-size:14px;line-height:1.6;margin:0 0 6px'>
              <b>Métrica:</b> {payload.metric} &nbsp;·&nbsp;
              <b>Fecha:</b> {payload.date} &nbsp;·&nbsp;
              <b>Modelo:</b> {payload.model_name}
            </p>

            {action_html}
            {table_section}
            {extra_html}

          </td>
        </tr>

        <!-- Footer -->
        <tr>
          <td style='background:#F8FAFC;padding:16px 30px;
                     border-top:1px solid #E2E8F0'>
            <p style='color:#94A3B8;font-size:11px;margin:0;text-align:center'>
              {company_name} · Lead Alert System v1.0 ·
              Generado el {datetime.now().strftime("%d/%m/%Y %H:%M")} ·
              Este es un mensaje automático, no responder.
            </p>
          </td>
        </tr>

      </table>
    </td></tr>
  </table>
</body>
</html>"""
    return html


def build_subject(payload: AlertPayload) -> str:
    s    = payload.style
    sign = "+" if payload.deviation_pct >= 0 else ""
    return (f"{s['subject_prefix']} | {payload.metric} {payload.hour:02d}:00 "
            f"— Desv. {sign}{payload.deviation_pct*100:.0f}% | {payload.date}")


# ══════════════════════════════════════════════════════════════════════
# NOTIFIER PRINCIPAL
# ══════════════════════════════════════════════════════════════════════

class EmailNotifier:
    """
    Envía emails de alerta usando Gmail SMTP o SendGrid.

    Características:
    - Destinatarios configurables por nivel de alerta
    - Rate limiting: no repite el mismo nivel/hora en N minutos
    - Plantilla HTML profesional con colores por nivel
    - Fallback automático a texto plano si el HTML falla
    - Modo dry_run: simula el envío sin mandar nada
    """

    def __init__(self, config: dict):
        self.provider     = config.get("EMAIL_PROVIDER", "gmail").lower()
        self.from_email   = config.get("EMAIL_FROM", "")
        self.company_name = config.get("COMPANY_NAME", "Attach Analytics")
        self.dry_run      = config.get("DRY_RUN", False)
        self.cooldown_min = int(config.get("EMAIL_COOLDOWN_MINUTES", 60))

        # Destinatarios por nivel
        self.recipients = {
            lvl: [r.strip() for r in config.get(f"RECIPIENTS_{lvl}", "").split(",")
                  if r.strip()]
            for lvl in ("CRITICAL", "WARNING", "OPPORTUNITY", "INFO")
        }

        # Credenciales
        if self.provider == "sendgrid":
            self.api_key = config.get("SENDGRID_API_KEY", "")
        else:  # gmail
            self.gmail_user = config.get("GMAIL_USER", "")
            self.gmail_pwd  = config.get("GMAIL_APP_PWD", "")

        # Rate limiting: {(level, hour): last_sent_timestamp}
        self._sent_log: dict[tuple, float] = {}

        if self.dry_run:
            logger.info("📧 EmailNotifier iniciado en modo DRY_RUN (sin envíos reales)")

    # ── Constructores alternativos ─────────────────────────────────

    @classmethod
    def from_env(cls, env_file: str = "notifier.env") -> "EmailNotifier":
        """
        Lee configuración desde variables de entorno.
        Si existe notifier.env en el directorio actual o junto al script,
        lo carga primero. Las variables del sistema tienen prioridad.
        """
        # Buscar archivo .env
        env_path = Path(env_file)
        if not env_path.exists():
            env_path = Path(__file__).parent / env_file

        if env_path.exists():
            with open(env_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key, value = key.strip(), value.strip()
                    if key and key not in os.environ:
                        os.environ[key] = value
            logger.info(f"Configuracion cargada desde {env_path}")
        else:
            logger.info("notifier.env no encontrado — usando variables del sistema")

        keys = [
            "EMAIL_PROVIDER", "EMAIL_FROM", "COMPANY_NAME",
            "GMAIL_USER", "GMAIL_APP_PWD", "SENDGRID_API_KEY",
            "EMAIL_COOLDOWN_MINUTES", "DRY_RUN",
            "RECIPIENTS_CRITICAL", "RECIPIENTS_WARNING",
            "RECIPIENTS_OPPORTUNITY", "RECIPIENTS_INFO",
        ]
        config = {k: os.environ.get(k, "") for k in keys}
        config["DRY_RUN"] = os.environ.get("DRY_RUN", "false").lower() == "true"
        return cls(config)

    @classmethod
    def from_dict(cls, config: dict) -> "EmailNotifier":
        """Inicializa directamente desde un diccionario."""
        return cls(config)

    # ── Validaciones ───────────────────────────────────────────────

    def _get_recipients(self, level: str) -> list[str]:
        return self.recipients.get(level, [])

    def _is_cooled_down(self, level: str, hour: int) -> bool:
        """True si ya pasó el cooldown desde el último envío de este nivel/hora."""
        key      = (level, hour)
        last     = self._sent_log.get(key)
        if last is None:
            return True
        elapsed  = (time.time() - last) / 60
        if elapsed < self.cooldown_min:
            logger.info(f"   ⏳ Rate limit: {level} hora {hour:02d} "
                        f"ya enviado hace {elapsed:.0f} min "
                        f"(cooldown: {self.cooldown_min} min)")
            return False
        return True

    def _mark_sent(self, level: str, hour: int):
        self._sent_log[(level, hour)] = time.time()

    # ── Envío ──────────────────────────────────────────────────────

    def send(self, payload: AlertPayload) -> dict:
        """
        Envía la alerta por email.
        Retorna dict con resultado: {sent, provider, recipients, error}
        """
        recipients = self._get_recipients(payload.level)
        if not recipients:
            logger.info(f"   📧 Sin destinatarios para nivel {payload.level} — omitido")
            return {"sent": False, "reason": "no_recipients", "recipients": []}

        if not self._is_cooled_down(payload.level, payload.hour):
            return {"sent": False, "reason": "rate_limited",
                    "recipients": recipients}

        subject  = build_subject(payload)
        html_body = build_html(payload, self.company_name)
        text_body = self._build_plain(payload)

        if self.dry_run:
            logger.info(f"   📧 [DRY_RUN] Simularía envío → {recipients}")
            logger.info(f"      Asunto: {subject}")
            self._mark_sent(payload.level, payload.hour)
            return {"sent": True, "dry_run": True,
                    "provider": self.provider, "recipients": recipients,
                    "subject": subject}

        # ── Envío real ─────────────────────────────────────────────
        try:
            if self.provider == "sendgrid":
                result = self._send_sendgrid(recipients, subject,
                                             html_body, text_body)
            else:
                result = self._send_gmail(recipients, subject,
                                          html_body, text_body)

            self._mark_sent(payload.level, payload.hour)
            logger.info(f"   ✅ Email enviado ({self.provider}) → {recipients}")
            return {**result, "recipients": recipients, "subject": subject}

        except Exception as e:
            logger.error(f"   ❌ Error enviando email: {e}")
            return {"sent": False, "error": str(e), "recipients": recipients}

    def send_batch(self, payloads: list[AlertPayload]) -> list[dict]:
        """Envía múltiples alertas respetando el rate limiting."""
        return [self.send(p) for p in payloads]

    # ── Backends ───────────────────────────────────────────────────

    def _send_gmail(self, recipients: list[str], subject: str,
                    html_body: str, text_body: str) -> dict:
        """Envía via Gmail SMTP con TLS."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"{self.company_name} <{self.gmail_user}>"
        msg["To"]      = ", ".join(recipients)
        msg["X-Mailer"] = "LeadAlertSystem/1.0"

        msg.attach(MIMEText(text_body, "plain", "utf-8"))
        msg.attach(MIMEText(html_body, "html",  "utf-8"))

        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(self.gmail_user, self.gmail_pwd)
            server.sendmail(self.gmail_user, recipients, msg.as_string())

        return {"sent": True, "provider": "gmail"}

    def _send_sendgrid(self, recipients: list[str], subject: str,
                       html_body: str, text_body: str) -> dict:
        """Envía via SendGrid REST API (sin SDK, solo requests)."""
        try:
            import requests
        except ImportError:
            raise RuntimeError("pip install requests para usar SendGrid")

        payload_sg = {
            "personalizations": [{"to": [{"email": r} for r in recipients]}],
            "from":    {"email": self.from_email, "name": self.company_name},
            "subject": subject,
            "content": [
                {"type": "text/plain", "value": text_body},
                {"type": "text/html",  "value": html_body},
            ],
        }
        resp = requests.post(
            "https://api.sendgrid.com/v3/mail/send",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json=payload_sg,
            timeout=10,
        )
        if resp.status_code not in (200, 202):
            raise RuntimeError(f"SendGrid error {resp.status_code}: {resp.text}")
        return {"sent": True, "provider": "sendgrid",
                "status_code": resp.status_code}

    def _build_plain(self, payload: AlertPayload) -> str:
        """Versión texto plano del email (fallback)."""
        sign = "+" if payload.deviation_pct >= 0 else ""
        lines = [
            f"ALERTA {payload.level} — {payload.style['label']}",
            f"{'='*50}",
            f"Fecha:       {payload.date}",
            f"Hora:        {payload.hour:02d}:00",
            f"Métrica:     {payload.metric}",
            f"Real:        {payload.actual:.0f}",
            f"Pronóstico:  {payload.forecast:.0f}",
            f"Desviación:  {sign}{payload.deviation_pct*100:.1f}%",
            f"Modelo:      {payload.model_name}",
        ]
        if payload.action:
            lines += ["", "Acciones recomendadas:"]
            for a in payload.action.split("|"):
                lines.append(f"  • {a.strip()}")
        lines += ["", f"— {self.company_name} · Lead Alert System"]
        return "\n".join(lines)

    # ── Diagnóstico ────────────────────────────────────────────────

    def test_connection(self) -> dict:
        """
        Verifica la conectividad sin enviar un email real.
        Retorna {ok, provider, error}.
        """
        try:
            if self.provider == "gmail":
                context = ssl.create_default_context()
                with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as s:
                    s.login(self.gmail_user, self.gmail_pwd)
                return {"ok": True, "provider": "gmail",
                        "user": self.gmail_user}

            elif self.provider == "sendgrid":
                import requests
                resp = requests.get(
                    "https://api.sendgrid.com/v3/user/profile",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=8,
                )
                return {"ok": resp.status_code == 200,
                        "provider": "sendgrid",
                        "status_code": resp.status_code}
        except Exception as e:
            return {"ok": False, "provider": self.provider, "error": str(e)}

    def status(self) -> dict:
        """Estado actual del notifier (sin credenciales)."""
        return {
            "provider":       self.provider,
            "from":           self.from_email,
            "dry_run":        self.dry_run,
            "cooldown_min":   self.cooldown_min,
            "recipients":     {k: v for k, v in self.recipients.items() if v},
            "emails_sent":    len(self._sent_log),
        }


# ══════════════════════════════════════════════════════════════════════
# BUILDER: construye AlertPayload desde lo que ya genera el sistema
# ══════════════════════════════════════════════════════════════════════

def build_payload_from_alert(
    alert_row: dict,
    forecast_df,           # pd.DataFrame con pred_leads, ci_lower, ci_upper, pred_revenue
    actuals_df=None,       # pd.DataFrame con hora, leads
    model_name: str = "Modelo",
    target_date: str = "",
) -> AlertPayload:
    """
    Convierte una fila del DataFrame de alertas en un AlertPayload completo.
    Compatible con la salida de eval_alerts() en lead_alert_app.py y lead_alert_demo.py.
    """
    import pandas as pd

    actions_map = {
        "CRITICAL":    "Activar campaña de respaldo | Revisar landing pages | Escalar a marketing",
        "WARNING":     "Revisar métricas de adquisición | Validar tracking | Monitorear próxima hora",
        "OPPORTUNITY": "Aumentar presupuesto en canales activos | Notificar al equipo de ventas",
        "INFO":        "Sin acción requerida",
    }

    # Tabla de pronóstico como lista de dicts
    fc_table = []
    if forecast_df is not None:
        for _, r in forecast_df.iterrows():
            fc_table.append({
                "hour":        int(r["hour"]),
                "pred_leads":  float(r["pred_leads"]),
                "ci_lower":    float(r["ci_lower"]),
                "ci_upper":    float(r["ci_upper"]),
                "pred_revenue":float(r["pred_revenue"]),
            })

    # Tabla de reales como lista de dicts
    act_table = []
    if actuals_df is not None:
        col_hora = "hora" if "hora" in actuals_df.columns else "hour"
        for _, r in actuals_df.iterrows():
            act_table.append({
                "hora":  int(r[col_hora]),
                "leads": float(r["leads"]),
            })

    level = alert_row.get("level", "INFO")
    return AlertPayload(
        level=level,
        hour=int(alert_row.get("hour", 0)),
        metric=alert_row.get("metric", "Leads"),
        actual=float(alert_row.get("actual", 0)),
        forecast=float(alert_row.get("forecast", 0)),
        deviation_pct=float(alert_row.get("deviation_pct", 0)),
        date=target_date or str(date.today()),
        model_name=model_name,
        action=alert_row.get("action", actions_map.get(level, "")),
        forecast_table=fc_table,
        actuals_table=act_table,
    )


# ══════════════════════════════════════════════════════════════════════
# TEST / DEMO STANDALONE
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test del módulo de notificaciones")
    parser.add_argument("--provider", choices=["gmail", "sendgrid", "dry"],
                        default="dry")
    parser.add_argument("--to",      default="", help="Email destino de prueba")
    parser.add_argument("--level",   default="CRITICAL",
                        choices=["CRITICAL", "WARNING", "OPPORTUNITY", "INFO"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Config de ejemplo
    cfg = {
        "EMAIL_PROVIDER":        args.provider if args.provider != "dry" else "gmail",
        "EMAIL_FROM":            "alertas@attachanalytics.com",
        "GMAIL_USER":            os.environ.get("GMAIL_USER", "test@gmail.com"),
        "GMAIL_APP_PWD":         os.environ.get("GMAIL_APP_PWD", ""),
        "SENDGRID_API_KEY":      os.environ.get("SENDGRID_API_KEY", ""),
        "COMPANY_NAME":          "Attach Analytics",
        "DRY_RUN":               args.provider == "dry",
        "EMAIL_COOLDOWN_MINUTES": 0,   # sin cooldown para prueba
        f"RECIPIENTS_{args.level}": args.to or "demo@ejemplo.com",
    }

    notifier = EmailNotifier.from_dict(cfg)
    print("\n📊 Estado del notifier:")
    print(json.dumps(notifier.status(), indent=2))

    # Payload de prueba con tabla completa
    import random
    random.seed(42)
    fc_table = [
        {"hour": h, "pred_leads": random.randint(5, 20),
         "ci_lower": 3.0, "ci_upper": 25.0, "pred_revenue": random.randint(3000, 15000)}
        for h in range(8, 21)
    ]
    act_table = [
        {"hora": h, "leads": random.randint(2, 22)}
        for h in range(8, 15)
    ]

    payload = AlertPayload(
        level=args.level, hour=14,
        metric="Leads", actual=6, forecast=18,
        deviation_pct=-0.667,
        date=str(date.today()),
        model_name="LightGBM",
        action="Activar campaña de respaldo | Revisar landing pages",
        forecast_table=fc_table,
        actuals_table=act_table,
        extra_context="Posible causa: caída de tráfico orgánico detectada en las últimas 2 horas.",
    )

    print(f"\n📧 Enviando alerta de prueba ({args.level}) → {args.to or 'demo@ejemplo.com'}")
    result = notifier.send(payload)
    print(f"\n✅ Resultado: {json.dumps(result, indent=2)}")
