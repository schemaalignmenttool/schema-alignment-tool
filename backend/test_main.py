from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from .main import app, read_example


def test_read_example():
    assert read_example() == {"message": "Hello from FastAPI"}


def test_cors_middleware_present():
    assert any(m.cls is CORSMiddleware for m in app.user_middleware)


def test_cors_allows_localhost_on_any_port():
    client = TestClient(app)
    response = client.options(
        "/align",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_align_rejects_unsupported_dataset_format():
    client = TestClient(app)
    files = {
        "source_dataset": ("source.txt", b"hello", "text/plain"),
        "target_dataset": ("target.csv", b"id\n1\n", "text/csv"),
    }

    response = client.post("/align", files=files)

    assert response.status_code == 400
    assert response.json() == {"detail": "Unsupported dataset format"}


def test_align_rejects_malformed_csv():
    client = TestClient(app)
    files = {
        "source_dataset": ("bad.csv", b'id,name\n1,"unterminated', "text/csv"),
        "target_dataset": ("target.csv", b"id,name\n1,X\n", "text/csv"),
    }

    response = client.post("/align", files=files)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail.startswith("Failed to parse CSV dataset 'bad.csv':")

