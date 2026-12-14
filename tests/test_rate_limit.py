from src.services.rate_limit import AttemptLimiter


def test_bloquea_al_alcanzar_el_maximo_y_expira():
    ahora = [0.0]
    limiter = AttemptLimiter(
        max_attempts=2, window_seconds=10, clock=lambda: ahora[0]
    )
    assert not limiter.is_limited("clave")
    limiter.register_failure("clave")
    limiter.register_failure("clave")
    assert limiter.is_limited("clave")
    assert limiter.retry_after("clave") >= 1

    ahora[0] = 11.0
    assert not limiter.is_limited("clave")
    assert limiter.retry_after("clave") == 0


def test_reset_elimina_intentos():
    limiter = AttemptLimiter(max_attempts=1)
    limiter.register_failure("clave")
    assert limiter.is_limited("clave")
    limiter.reset("clave")
    assert not limiter.is_limited("clave")


def test_claves_por_ip_y_usuario_son_independientes():
    limiter = AttemptLimiter(max_attempts=1)
    limiter.register_failure(limiter.build_key("10.0.0.1", "admin"))
    assert limiter.is_limited(limiter.build_key("10.0.0.1", "admin"))
    assert not limiter.is_limited(limiter.build_key("10.0.0.2", "admin"))
    assert not limiter.is_limited(limiter.build_key("10.0.0.1", "otro"))


def test_evita_crecimiento_ilimitado_de_claves():
    limiter = AttemptLimiter(max_attempts=5, max_keys=2)
    for i in range(5):
        limiter.register_failure(f"clave-{i}")
    assert len(limiter._attempts) <= 2
