from fastapi.testclient import TestClient

from app.api.main import app


client = TestClient(app)


def test_health_endpoint_reports_model_state():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "ml_model_ready" in body
    assert "currency_model_ready" in body
    assert "currency_model_status" in body


def test_currency_upload_rejects_empty_file():
    response = client.post(
        "/api/currency/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_currency_upload_rejects_unsupported_extension():
    response = client.post(
        "/api/currency/analyze",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code in (415, 400)
