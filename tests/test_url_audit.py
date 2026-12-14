import socket

import pytest
import url_audit
from url_audit import audit_html, audit_url, render_html

GOOD_HTML = """
<html lang="es"><head>
<title>Compra zapatos online con envío gratis</title>
<meta name="description" content="Tienda de zapatos con envío gratis. Compra ahora y recibe en 24h. Ofertas exclusivas cada semana para ti.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="canonical" href="https://tienda.com/">
<meta property="og:title" content="Tienda de zapatos">
<meta property="og:image" content="https://tienda.com/a.png">
<script src="https://www.googletagmanager.com/gtag/js"></script>
<script>fbq('init', '123');</script>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Store"}</script>
</head><body>
<h1>Zapatos</h1>
<img src="a.jpg" alt="zapato">
<img src="b.jpg" alt="bota">
<a href="/comprar">Comprar ahora</a>
<a href="/contacto">Contáctanos</a>
<a href="https://instagram.com/tienda">Instagram</a>
<a href="https://facebook.com/tienda">Facebook</a>
<form><input type="email" name="email"></form>
</body></html>
"""

BAD_HTML = """
<html><head><title></title></head><body>
<p>hola</p>
</body></html>
"""


def test_audit_html_estructura_basica():
    r = audit_html(GOOD_HTML, "https://tienda.com/", latency_s=1.0, size_bytes=len(GOOD_HTML))
    assert r["ok"] is True
    assert 0 <= r["score"] <= 100
    assert len(r["categories"]) == 5
    assert r["signals"]["https"] is True


def test_pagina_buena_puntua_mas_que_pagina_pobre():
    good = audit_html(GOOD_HTML, "https://tienda.com/", latency_s=1.0, size_bytes=len(GOOD_HTML))
    bad = audit_html(BAD_HTML, "http://ejemplo.com/", latency_s=8.0, size_bytes=len(BAD_HTML))
    assert good["score"] > bad["score"]


def test_pagina_pobre_genera_recomendaciones():
    bad = audit_html(BAD_HTML, "http://ejemplo.com/")
    titulos = " ".join(r["title"].lower() for r in bad["recommendations"])
    assert bad["recommendations"]
    assert "título" in titulos or "h1" in titulos
    assert "anal" in titulos


def test_detecta_tracking_y_redes():
    r = audit_html(GOOD_HTML, "https://tienda.com/")
    assert "Google Analytics / GTM" in r["signals"]["tracking"]
    assert "Meta Pixel" in r["signals"]["tracking"]
    assert "Instagram" in r["signals"]["social"]


def test_render_html_ok_y_error():
    r = audit_html(GOOD_HTML, "https://tienda.com/")
    assert "Diagnóstico digital" in render_html(r)
    err = render_html({"ok": False, "error": "boom"})
    assert "No se pudo analizar" in err and "boom" in err


def test_url_invalida_o_privada_se_rechaza():
    for url in ("", "http://localhost:8000", "http://192.168.0.10/admin", "ftp://x.com"):
        res = audit_url(url)
        assert res["ok"] is False


class FakeResponse:
    def __init__(self, status_code=200, headers=None, body=None, url="https://public.example/"):
        self.status_code = status_code
        self.headers = headers or {}
        self.url = url
        self.encoding = "utf-8"
        self.apparent_encoding = "utf-8"
        self._body = body or (
            b"<html><head><title>Pagina publica de prueba</title>"
            b'<meta name="viewport" content="width=device-width"></head>'
            b"<body><h1>Contenido</h1></body></html>"
        )

    @property
    def is_redirect(self):
        return self.status_code in url_audit.REDIRECT_STATUSES and "Location" in self.headers

    def iter_content(self, chunk_size=65536):
        yield self._body

    def close(self):
        pass


def _addrinfo(ip):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]


def _mock_public_dns(monkeypatch):
    monkeypatch.setattr(
        url_audit.socket,
        "getaddrinfo",
        lambda host, port, **kwargs: _addrinfo("93.184.216.34"),
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://100.64.0.1/",
        "http://169.254.169.254/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://017700000001/",
    ],
)
def test_rechaza_destinos_internos_y_ofuscados(url):
    res = audit_url(url)
    assert res["ok"] is False
    assert "seguridad" in res["error"].lower()


def test_dominio_que_resuelve_a_ip_privada(monkeypatch):
    monkeypatch.setattr(
        url_audit.socket,
        "getaddrinfo",
        lambda host, port, **kwargs: _addrinfo("10.1.2.3"),
    )

    def fail_get(*args, **kwargs):
        raise AssertionError("no debe hacerse la petición a una IP privada")

    monkeypatch.setattr(url_audit.requests, "get", fail_get)
    res = audit_url("https://interno.example/")
    assert res["ok"] is False
    assert "seguridad" in res["error"].lower()


def test_redirect_a_ip_interna_rechazado(monkeypatch):
    def fake_dns(host, port, **kwargs):
        if host.endswith("public.example"):
            return _addrinfo("93.184.216.34")
        return _addrinfo("10.0.0.7")

    monkeypatch.setattr(url_audit.socket, "getaddrinfo", fake_dns)
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(
            302,
            {"Location": "http://interno.example/admin"},
            url=url,
        )

    monkeypatch.setattr(url_audit.requests, "get", fake_get)
    res = audit_url("https://public.example/")
    assert res["ok"] is False
    assert "seguridad" in res["error"].lower()
    assert len(calls) == 1


def test_redirect_a_sitio_publico_aceptado(monkeypatch):
    _mock_public_dns(monkeypatch)
    responses = [
        FakeResponse(
            302, {"Location": "https://otro.example/final"}, url="https://public.example/"
        ),
        FakeResponse(200, {"Content-Type": "text/html"}, url="https://otro.example/final"),
    ]

    def fake_get(url, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(url_audit.requests, "get", fake_get)
    res = audit_url("https://public.example/")
    assert res["ok"] is True
    assert res["url"] == "https://otro.example/final"


def test_limite_de_redirecciones(monkeypatch):
    _mock_public_dns(monkeypatch)
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(302, {"Location": url}, url=url)

    monkeypatch.setattr(url_audit.requests, "get", fake_get)
    res = audit_url("https://public.example/")
    assert res["ok"] is False
    assert "límite" in res["error"].lower()
    assert len(calls) == url_audit.MAX_REDIRECTS + 1


def test_error_de_red_no_expone_detalle(monkeypatch):
    _mock_public_dns(monkeypatch)

    def fake_get(*args, **kwargs):
        raise OSError("detalle interno sensible")

    monkeypatch.setattr(url_audit.requests, "get", fake_get)
    res = audit_url("https://public.example/")
    assert res["ok"] is False
    assert "detalle interno" not in res["error"]
