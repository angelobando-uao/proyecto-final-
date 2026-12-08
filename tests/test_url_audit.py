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
