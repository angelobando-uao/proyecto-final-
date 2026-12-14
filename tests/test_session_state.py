from src.services.session_state import SessionStateStore


def test_guarda_y_recupera_por_sesion():
    store = SessionStateStore()
    store.set("sid-a", "last_audit", {"score": 80})
    assert store.get("sid-a") == {"last_audit": {"score": 80}}
    assert store.get("sid-b") == {}


def test_clear_elimina_la_sesion():
    store = SessionStateStore()
    store.set("sid-a", "last_report", {"total": 1})
    store.clear("sid-a")
    assert store.get("sid-a") == {}


def test_expira_por_ttl():
    ahora = [0.0]
    store = SessionStateStore(ttl_seconds=10, clock=lambda: ahora[0])
    store.set("sid-a", "dato", 1)
    ahora[0] = 11.0
    assert store.get("sid-a") == {}
    assert len(store) == 0


def test_limita_el_numero_de_entradas():
    store = SessionStateStore(max_entries=2)
    for i in range(4):
        store.set(f"sid-{i}", "dato", i)
    assert len(store) <= 2
