import logging

import pytest

from src.config.network import DEFAULT_HOST, get_bind_host, is_loopback, validate_host


def test_host_por_defecto(monkeypatch):
    monkeypatch.delenv("APP_HOST", raising=False)
    assert get_bind_host("APP_HOST") == DEFAULT_HOST


def test_localhost_se_normaliza():
    assert validate_host("localhost") == "127.0.0.1"
    assert is_loopback(validate_host("localhost"))


def test_ip_fija_valida():
    assert validate_host("192.168.1.50") == "192.168.1.50"
    assert not is_loopback("192.168.1.50")


def test_ip_invalida_falla_con_mensaje_claro():
    with pytest.raises(ValueError, match="no es una IP válida"):
        validate_host("no-es-una-ip")
    with pytest.raises(ValueError, match="no es una IP válida"):
        validate_host("999.1.1.1")


def test_variable_de_entorno(monkeypatch):
    monkeypatch.setenv("APP_HOST", "127.0.0.1")
    assert get_bind_host("APP_HOST") == "127.0.0.1"


def test_0000_advierte_pero_permite(caplog):
    with caplog.at_level(logging.WARNING):
        assert validate_host("0.0.0.0") == "0.0.0.0"
    assert "todas las interfaces" in caplog.text


def test_ip_no_loopback_advierte(caplog):
    with caplog.at_level(logging.WARNING):
        validate_host("10.0.0.20")
    assert "fuera de localhost" in caplog.text
