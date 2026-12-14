"""Auditoría de marketing digital a partir de una URL pública.

Descarga una página (sitio web o perfil social) y calcula señales reales y
medibles (SEO, mobile, conversión, analítica, presencia social, rendimiento)
para producir un diagnóstico y recomendaciones. No usa el modelo de conversión
tabular: es una auditoría heurística independiente y explicable.
"""

from __future__ import annotations

import html as html_lib
import ipaddress
import logging
import re
import socket
import time
from contextlib import suppress
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

try:
    import requests
except Exception:  # pragma: no cover
    requests = None


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 MarketingAudit/1.0"
)

CTA_KEYWORDS = [
    "compra",
    "comprar",
    "suscr",
    "registr",
    "contac",
    "reserv",
    "descarg",
    "empieza",
    "comienza",
    "solicit",
    "cotiz",
    "agenda",
    "pide",
    "unete",
    "únete",
    "prueba",
    "empezar",
    "ver más",
    "ver mas",
    "lo quiero",
    "buy",
    "shop",
    "order",
    "sign up",
    "signup",
    "subscribe",
    "contact",
    "download",
    "book",
    "get started",
    "start",
    "try",
    "learn more",
    "add to cart",
]

SOCIAL_PATTERNS = {
    "Instagram": ("instagram.com",),
    "Facebook": ("facebook.com", "fb.com"),
    "TikTok": ("tiktok.com",),
    "X/Twitter": ("twitter.com", "x.com"),
    "LinkedIn": ("linkedin.com",),
    "YouTube": ("youtube.com", "youtu.be"),
    "Pinterest": ("pinterest.com",),
    "WhatsApp": ("wa.me", "api.whatsapp.com", "whatsapp.com"),
}

TRACKING_PATTERNS = {
    "Google Analytics / GTM": ("googletagmanager.com", "google-analytics.com", "gtag(", "ga("),
    "Meta Pixel": ("connect.facebook.net", "fbq("),
    "Hotjar": ("hotjar",),
    "Microsoft Clarity": ("clarity.ms",),
    "TikTok Pixel": ("analytics.tiktok.com",),
    "LinkedIn Insight": ("snap.licdn.com", "linkedin.com/px"),
    "Twitter/X Pixel": ("static.ads-twitter.com", "twq("),
}

logger = logging.getLogger(__name__)

MAX_REDIRECTS = 5
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class _AuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self.html_lang: str | None = None
        self.metas: list[dict[str, str]] = []
        self.links: list[dict[str, str]] = []
        self.images: list[dict[str, str]] = []
        self.anchors: list[dict[str, str]] = []
        self.inputs: list[dict[str, str]] = []
        self.buttons: list[dict[str, str]] = []
        self.scripts: list[str] = []
        self.script_blob: list[str] = []
        self.h1 = 0
        self.h2 = 0
        self.forms = 0
        self._a_href: str | None = None
        self._a_text: list[str] = []
        self._in_a = False
        self._in_script = False
        self._in_style = False
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "html":
            self.html_lang = a.get("lang") or self.html_lang
        elif tag == "title":
            self._in_title = True
        elif tag == "meta":
            self.metas.append(a)
        elif tag == "link":
            self.links.append(a)
        elif tag == "img":
            self.images.append(a)
        elif tag == "a":
            self._in_a = True
            self._a_href = a.get("href")
            self._a_text = []
        elif tag == "h1":
            self.h1 += 1
        elif tag == "h2":
            self.h2 += 1
        elif tag == "form":
            self.forms += 1
        elif tag == "input":
            self.inputs.append(a)
        elif tag == "button":
            self.buttons.append(a)
        elif tag == "script":
            self._in_script = True
            src = a.get("src") or ""
            if src:
                self.scripts.append(src)
                self.script_blob.append(src)
        elif tag == "style":
            self._in_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "a" and self._in_a:
            self.anchors.append(
                {"href": self._a_href or "", "text": " ".join(self._a_text).strip()}
            )
            self._in_a = False
            self._a_href = None
        elif tag == "script":
            self._in_script = False
        elif tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_a:
            self._a_text.append(data)
        elif self._in_script:
            self.script_blob.append(data)
        elif not self._in_style:
            self._text_parts.append(data)

    @property
    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._text_parts)).strip()


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _parse_literal_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Interpreta literales IPv4/IPv6, incluidos decimal y hexadecimal."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(host)
    except OSError:
        return None
    return ipaddress.ip_address(packed)


def _resolved_ips(
    host: str, port: int | None
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resuelve el host y devuelve todas sus direcciones IP."""
    literal = _parse_literal_ip(host)
    if literal is not None:
        candidates = [literal]
    else:
        try:
            infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError("No se pudo resolver el dominio de la URL.") from exc
        candidates = []
        for info in infos:
            try:
                candidates.append(ipaddress.ip_address(info[4][0]))
            except ValueError as exc:
                raise ValueError("La URL no parece válida.") from exc
    if not candidates:
        raise ValueError("No se pudo resolver el dominio de la URL.")
    return candidates


def _normalize_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Convierte IPv6 con IPv4 embebida (::ffff:a.b.c.d) a IPv4."""
    if ip.version == 6 and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _validate_public_host(host: str, port: int | None) -> None:
    """Rechaza el host si cualquiera de sus IP resueltas no es pública."""
    for ip in _resolved_ips(host, port):
        if not _normalize_ip(ip).is_global:
            raise ValueError("Por seguridad no se permiten direcciones locales o privadas.")


def _validate_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        raise ValueError("Debes ingresar una URL.")
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("La URL debe usar http o https.")
    if not parsed.netloc:
        raise ValueError("La URL no parece válida.")
    if parsed.username or parsed.password:
        raise ValueError("La URL no puede incluir credenciales.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("La URL no parece válida.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("El puerto de la URL no es válido.") from exc
    _validate_public_host(host, port)
    return url


def _meta(parser: _AuditParser, *, name: str | None = None, prop: str | None = None) -> str | None:
    for m in parser.metas:
        if name and (m.get("name") or "").lower() == name.lower():
            return m.get("content", "")
        if prop and (m.get("property") or "").lower() == prop.lower():
            return m.get("content", "")
    return None


def _detect_social(anchors: list[dict[str, str]]) -> list[str]:
    found = set()
    for a in anchors:
        href = (a.get("href") or "").lower()
        for platform, patterns in SOCIAL_PATTERNS.items():
            if any(p in href for p in patterns):
                found.add(platform)
    return sorted(found)


def _detect_tracking(parser: _AuditParser, raw_lower: str) -> list[str]:
    blob = (raw_lower + " " + " ".join(parser.script_blob)).lower()
    found = []
    for name, patterns in TRACKING_PATTERNS.items():
        if any(p in blob for p in patterns):
            found.append(name)
    return found


def _cta_count(parser: _AuditParser) -> int:
    texts = [a.get("text", "").lower() for a in parser.anchors]
    texts += [(b.get("value") or b.get("aria-label") or "").lower() for b in parser.buttons]
    count = 0
    for t in texts:
        if t and any(k in t for k in CTA_KEYWORDS):
            count += 1
    return count


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _grade(score: float) -> str:
    if score >= 80:
        return "Excelente"
    if score >= 60:
        return "Bueno"
    if score >= 40:
        return "Mejorable"
    return "Crítico"


def audit_html(
    html_text: str,
    url: str,
    *,
    latency_s: float | None = None,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    parser = _AuditParser()
    with suppress(Exception):
        parser.feed(html_text)

    raw_lower = html_text.lower()
    host = _host(url)
    title = parser.title.strip()
    desc = (_meta(parser, name="description") or "").strip()
    viewport = _meta(parser, name="viewport")
    robots = (_meta(parser, name="robots") or "").lower()
    canonical = any((link.get("rel") or "").lower() == "canonical" for link in parser.links)
    og_title = _meta(parser, prop="og:title")
    og_image = _meta(parser, prop="og:image")
    schema_ld = (
        '"@context"' in raw_lower and '"@type"' in raw_lower
    ) or "application/ld+json" in raw_lower

    images_total = len(parser.images)
    images_alt = sum(1 for i in parser.images if (i.get("alt") or "").strip())
    alt_ratio = (images_alt / images_total) if images_total else 0.5

    anchors = parser.anchors
    internal = external = 0
    for a in anchors:
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        h = _host(href)
        if not h or h == host or h.endswith("." + host):
            internal += 1
        else:
            external += 1

    social = _detect_social(anchors)
    tracking = _detect_tracking(parser, raw_lower)
    ctas = _cta_count(parser)
    has_email_field = any((i.get("type") or "").lower() == "email" for i in parser.inputs)
    word_count = len(parser.text.split())
    is_https = urlparse(url).scheme == "https"
    page_kb = round((size_bytes or len(html_text.encode("utf-8", "ignore"))) / 1024.0, 1)
    load_ok = latency_s is not None and latency_s <= 3.0
    weight_ok = page_kb <= 2048

    netloc = host[4:] if host.startswith("www.") else host

    signals = {
        "title": title,
        "title_len": len(title),
        "meta_description_len": len(desc),
        "h1": parser.h1,
        "h2": parser.h2,
        "viewport": bool(viewport),
        "canonical": canonical,
        "lang": parser.html_lang or "",
        "og_title": bool(og_title),
        "og_image": bool(og_image),
        "schema": bool(schema_ld),
        "images_total": images_total,
        "images_alt_ratio": round(alt_ratio, 3),
        "internal_links": internal,
        "external_links": external,
        "forms": parser.forms,
        "email_field": has_email_field,
        "ctas": ctas,
        "social": social,
        "tracking": tracking,
        "word_count": word_count,
        "https": is_https,
        "noindex": "noindex" in robots,
        "latency_s": round(latency_s, 2) if latency_s is not None else None,
        "page_kb": page_kb,
    }

    recs: list[dict[str, str]] = []

    def fail(title_txt: str, action: str, priority: str, why: str) -> None:
        recs.append({"priority": priority, "title": title_txt, "action": action, "why": why})

    # --- SEO y metadatos ---
    seo = 0.0
    seo += 20 if 10 <= len(title) <= 60 else (10 if title else 0)
    if not title:
        fail(
            "Falta el título de la página",
            "Añade un <title> de 10-60 caracteres con la propuesta de valor y palabra clave principal.",
            "Alta",
            "El título es el primer factor SEO y lo que se ve en resultados de búsqueda.",
        )
    seo += 20 if 50 <= len(desc) <= 160 else (10 if desc else 0)
    if not desc:
        fail(
            "Falta meta descripción",
            "Agrega una meta description de 50-160 caracteres con un llamado a la acción.",
            "Alta",
            "Mejora el CTR desde buscadores y redes.",
        )
    seo += 15 if parser.h1 >= 1 else 0
    if parser.h1 == 0:
        fail(
            "No hay encabezado H1",
            "Incluye un H1 único que describa la oferta principal.",
            "Media",
            "El H1 estructura el contenido para SEO y accesibilidad.",
        )
    seo += 15 if canonical else 0
    if not canonical:
        fail(
            "Sin URL canónica",
            'Agrega <link rel="canonical"> para evitar contenido duplicado.',
            "Media",
            "La canónica consolida la autoridad SEO.",
        )
    seo += 10 if parser.html_lang else 0
    seo += 10 if schema_ld else 0
    if not schema_ld:
        fail(
            "Sin datos estructurados",
            "Añade schema.org (JSON-LD) de tipo Organization/Product para rich results.",
            "Baja",
            "Los datos estructurados mejoran la visibilidad en buscadores.",
        )
    seo += 10 * alt_ratio
    if images_total and alt_ratio < 0.5:
        fail(
            "Imágenes sin texto alternativo",
            "Completa el atributo alt descriptivo en las imágenes.",
            "Media",
            "Mejora accesibilidad y SEO de imágenes.",
        )

    # --- Mobile y rendimiento ---
    mobile = 0.0
    mobile += 30 if viewport else 0
    if not viewport:
        fail(
            "No es adaptable a móvil",
            'Agrega <meta name="viewport" content="width=device-width, initial-scale=1">.',
            "Alta",
            "La mayoría del tráfico de marketing es móvil.",
        )
    mobile += 25 if is_https else 0
    if not is_https:
        fail(
            "El sitio no usa HTTPS",
            "Instala un certificado SSL y fuerza HTTPS.",
            "Alta",
            "Sin HTTPS pierdes confianza y posicionamiento.",
        )
    mobile += 25 if load_ok else (15 if latency_s is not None and latency_s <= 5 else 0)
    if latency_s is not None and latency_s > 3:
        fail(
            "Carga lenta",
            "Optimiza imágenes, cachea y reduce scripts para bajar de 3 s.",
            "Alta",
            f"El tiempo de respuesta fue {latency_s:.2f} s.",
        )
    mobile += 20 if weight_ok else 10
    if not weight_ok:
        fail(
            "Página demasiado pesada",
            "Comprime imágenes y activa compresión (gzip/brotli).",
            "Media",
            f"El HTML pesa {page_kb} KB.",
        )

    # --- Conversión ---
    conv = 0.0
    conv += min(40, ctas * 10)
    if ctas == 0:
        fail(
            "Sin llamados a la acción claros",
            "Agrega botones visibles (Comprar, Suscribirse, Contáctanos) above-the-fold.",
            "Alta",
            "Sin CTA el visitante no sabe qué hacer.",
        )
    conv += 25 if (parser.forms >= 1 or has_email_field) else 0
    if parser.forms == 0 and not has_email_field:
        fail(
            "Sin formulario de captura",
            "Incluye un formulario de contacto o newsletter.",
            "Media",
            "Capturar leads es clave para nutrir prospectos.",
        )
    conv += min(20, internal * 2)
    conv += 15 if (parser.forms >= 1 and has_email_field) else (8 if has_email_field else 0)

    # --- Analítica y tracking ---
    analytics = min(100, len(tracking) * 35)
    if not tracking:
        fail(
            "Sin herramientas de analítica",
            "Instala Google Analytics/GTM y un pixel de conversión.",
            "Alta",
            "Sin medición no puedes optimizar campañas.",
        )

    # --- Presencia social ---
    social_score = 0.0
    social_score += min(60, len(social) * 20)
    social_score += 20 if og_title else 0
    social_score += 20 if og_image else 0
    if not social:
        fail(
            "Sin enlaces a redes sociales",
            "Enlaza tus perfiles sociales desde la página.",
            "Media",
            "Facilita seguimiento y amplificación social.",
        )
    if not (og_title and og_image):
        fail(
            "Open Graph incompleto",
            "Agrega og:title y og:image para compartir en redes.",
            "Baja",
            "Define cómo se ve el enlace al compartirse.",
        )

    categories = [
        {"name": "SEO y metadatos", "score": round(_clamp(seo), 1), "weight": 0.20},
        {"name": "Mobile y rendimiento", "score": round(_clamp(mobile), 1), "weight": 0.20},
        {"name": "Conversión", "score": round(_clamp(conv), 1), "weight": 0.25},
        {"name": "Analítica y tracking", "score": round(_clamp(analytics), 1), "weight": 0.20},
        {"name": "Presencia social", "score": round(_clamp(social_score), 1), "weight": 0.15},
    ]
    score = round(sum(c["score"] * c["weight"] for c in categories), 1)

    priority_order = {"Alta": 0, "Media": 1, "Baja": 2}
    recs.sort(key=lambda r: priority_order.get(r["priority"], 3))

    notes = []
    if netloc in (
        "instagram.com",
        "tiktok.com",
        "facebook.com",
        "x.com",
        "twitter.com",
        "linkedin.com",
    ):
        notes.append(
            "Es una red social: muchas métricas (alcance, engagement) requieren su API oficial "
            "o acceso autenticado; este análisis evalúa lo que la página pública expone."
        )
    if not title and len(html_text.strip()) < 2000:
        notes.append(
            "La página devolvió muy poco contenido; puede requerir JavaScript o bloquear el acceso automático."
        )

    return {
        "ok": True,
        "url": url,
        "platform": netloc,
        "score": score,
        "grade": _grade(score),
        "categories": categories,
        "signals": signals,
        "recommendations": recs,
        "notes": notes,
    }


def audit_url(url: str, timeout: float = 12.0, max_bytes: int = 3_000_000) -> dict[str, Any]:
    original = (url or "").strip()
    try:
        current = _validate_url(original)
    except ValueError as exc:
        return {"ok": False, "url": original, "error": str(exc)}

    if requests is None:
        return {"ok": False, "url": original, "error": "La librería 'requests' no está instalada."}

    started = time.perf_counter()
    resp = None
    try:
        for _ in range(MAX_REDIRECTS + 1):
            current = _validate_url(current)
            resp = requests.get(
                current,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "es-ES,es;q=0.9,en;q=0.8"},
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
            if resp.status_code in REDIRECT_STATUSES:
                location = resp.headers.get("Location")
                resp.close()
                resp = None
                if not location:
                    return {
                        "ok": False,
                        "url": original,
                        "error": "El servidor remoto devolvió una redirección inválida.",
                    }
                current = urljoin(current, location)
                continue
            break
        else:
            return {
                "ok": False,
                "url": original,
                "error": "Se superó el límite de redirecciones permitido.",
            }
    except ValueError as exc:
        return {"ok": False, "url": original, "error": str(exc)}
    except Exception:
        logger.exception("Error de red al auditar la URL %s", original)
        return {"ok": False, "url": original, "error": "No se pudo acceder a la URL."}

    if resp is None:
        return {"ok": False, "url": original, "error": "No se pudo acceder a la URL."}

    content_type = (resp.headers.get("Content-Type") or "").lower()
    if resp.status_code >= 400:
        resp.close()
        return {"ok": False, "url": original, "error": "El servidor remoto respondió con un error."}
    if content_type and "html" not in content_type and "xml" not in content_type:
        resp.close()
        return {"ok": False, "url": original, "error": "El contenido de la URL no es HTML."}

    chunks = []
    total = 0
    try:
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= max_bytes:
                break
    except Exception:
        logger.exception("Error leyendo el contenido de la URL %s", current)
        return {"ok": False, "url": original, "error": "No se pudo leer el contenido de la URL."}
    finally:
        resp.close()

    latency = time.perf_counter() - started
    encoding = resp.encoding or resp.apparent_encoding or "utf-8"
    text = b"".join(chunks).decode(encoding, errors="replace")
    return audit_html(text, resp.url or current, latency_s=latency, size_bytes=total)


def render_html(audit: dict[str, Any]) -> str:
    if not audit.get("ok"):
        return f"""
        <div style="background-color:#fee2e2;border-left:6px solid #dc2626;padding:16px;border-radius:8px;color:#991b1b;font-family:sans-serif;">
            <strong>⚠️ No se pudo analizar la URL:</strong> {html_lib.escape(str(audit.get("error", "error desconocido")))}
        </div>
        """

    score = audit["score"]
    grade = audit["grade"]
    if score >= 80:
        color, fondo = "#16a34a", "#dcfce7"
    elif score >= 60:
        color, fondo = "#0ea5e9", "#e0f2fe"
    elif score >= 40:
        color, fondo = "#ca8a04", "#fef9c3"
    else:
        color, fondo = "#dc2626", "#fee2e2"

    url = html_lib.escape(audit.get("url", ""))
    platform = html_lib.escape(audit.get("platform", ""))

    cat_rows = "".join(
        f"<tr><td style='padding:4px 8px;'>{html_lib.escape(c['name'])}</td>"
        f"<td style='padding:4px 8px;'>{c['score']}</td>"
        f"<td style='padding:4px 8px;color:#64748b;'>peso {int(c['weight'] * 100)}%</td></tr>"
        for c in audit["categories"]
    )

    rec_items = (
        "".join(
            f"<li style='margin:6px 0;'><strong>[{html_lib.escape(r['priority'])}]</strong> "
            f"{html_lib.escape(r['title'])} — {html_lib.escape(r['action'])} "
            f"<em style='color:#64748b;'>({html_lib.escape(r['why'])})</em></li>"
            for r in audit["recommendations"][:10]
        )
        or "<li>Sin acciones críticas: el sitio cumple buenas prácticas básicas.</li>"
    )

    notes = ""
    if audit.get("notes"):
        notes = (
            "<p style='margin:4px 0;color:#475569;'><strong>Notas:</strong> "
            + " ".join(html_lib.escape(n) for n in audit["notes"])
            + "</p>"
        )

    s = audit["signals"]
    return f"""
    <div style="background-color:{fondo};border-left:6px solid {color};padding:20px;border-radius:8px;font-family:sans-serif;color:#1f2937;">
        <h2 style="margin-top:0;color:{color};">Diagnóstico digital: {grade} ({score}/100)</h2>
        <p style="margin:4px 0;"><strong>URL:</strong> {url} {f"<span style='color:#64748b;'>({platform})</span>" if platform else ""}</p>
        <p style="margin:4px 0;"><strong>Señales:</strong> {s["ctas"]} CTA · {s["forms"]} formulario(s) · {s["social"] or "sin redes"} · tracking: {s["tracking"] or "ninguno"}</p>
        {notes}
        <hr style="border:0;border-top:1px solid #cbd5e1;margin:12px 0;">
        <h3 style="margin:6px 0;">Puntaje por categoría</h3>
        <table style="border-collapse:collapse;">
            <thead><tr><th style="text-align:left;padding:4px 8px;">Categoría</th><th style="text-align:left;padding:4px 8px;">Score</th><th></th></tr></thead>
            <tbody>{cat_rows}</tbody>
        </table>
        <h3 style="margin:12px 0 6px;">Recomendaciones priorizadas (Alta / Media / Baja)</h3>
        <ul style="margin:0;padding-left:20px;">{rec_items}</ul>
    </div>
    """
