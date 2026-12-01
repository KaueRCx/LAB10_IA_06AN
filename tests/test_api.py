import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import HashEmbedder
from app.main import create_app


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, model_name="hash", chunk_size=100, chunk_overlap=10)
    app = create_app(settings=settings, embedder=HashEmbedder(64))
    with TestClient(app) as c:
        yield c


def test_full_flow(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200

    r = client.post("/api/collections", json={"name": "kb", "metric": "cosine"})
    assert r.status_code == 201
    assert client.post("/api/collections", json={"name": "kb"}).status_code == 409

    r = client.post(
        "/api/collections/kb/documents",
        json={
            "documents": [
                {"id": "py", "text": "python é uma linguagem de programação", "metadata": {"cat": "tec"}},
                {"id": "bolo", "text": "receita de bolo de chocolate", "metadata": {"cat": "culinaria"}},
            ]
        },
    )
    assert r.status_code == 201 and r.json()["added"] == 2

    r = client.post("/api/collections/kb/query", json={"query": "linguagem python", "k": 1})
    assert r.json()["results"][0]["id"] == "py"

    r = client.post("/api/collections/kb/query", json={"query": "python", "k": 5, "where": {"cat": "culinaria"}})
    assert [x["id"] for x in r.json()["results"]] == ["bolo"]

    files = {"file": ("notas.txt", ("Primeiro parágrafo sobre vetores.\n\n" * 20).encode(), "text/plain")}
    r = client.post("/api/collections/kb/upload", files=files)
    assert r.status_code == 201 and r.json()["chunks"] > 1

    docs = client.get("/api/collections/kb/documents?limit=100").json()
    assert docs["total"] == 2 + r.json()["chunks"]

    assert client.delete("/api/collections/kb/documents/py").status_code == 200
    assert client.delete("/api/collections/kb/documents/py").status_code == 404
    assert client.delete("/api/collections/kb").status_code == 200
    assert client.get("/api/collections/kb").status_code == 404


def test_errors(client):
    assert client.post("/api/collections", json={"name": "x y"}).status_code == 400
    assert client.post("/api/collections", json={"name": "a", "metric": "foo"}).status_code == 400
    assert client.post("/api/collections/nada/query", json={"query": "x"}).status_code == 404
    client.post("/api/collections", json={"name": "a"})
    files = {"file": ("img.png", b"\x89PNG", "image/png")}
    assert client.post("/api/collections/a/upload", files=files).status_code == 400
