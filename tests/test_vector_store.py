import numpy as np
import pytest

from app.chunking import chunk_text
from app.embeddings import HashEmbedder
from app.vector_store import CollectionExists, CollectionNotFound, VectorDB, VectorDBError


@pytest.fixture
def db(tmp_path):
    return VectorDB(tmp_path, HashEmbedder(64))


def test_create_and_list(db):
    db.create_collection("docs")
    names = [c["name"] for c in db.list_collections()]
    assert names == ["docs"]
    with pytest.raises(CollectionExists):
        db.create_collection("docs")
    with pytest.raises(VectorDBError):
        db.create_collection("nome inválido!")


def test_add_and_search(db):
    db.create_collection("docs")
    db.add_texts(
        "docs",
        ["gatos são felinos", "carros têm rodas", "cachorros latem alto"],
        ids=["a", "b", "c"],
        metadatas=[{"t": "animal"}, {"t": "veiculo"}, {"t": "animal"}],
    )
    res = db.search("docs", "carros rodas", k=1)
    assert res[0].id == "b"
    filtered = db.search("docs", "carros rodas", k=5, where={"t": "animal"})
    assert {r.id for r in filtered} == {"a", "c"}


def test_upsert_and_delete(db):
    col = db.create_collection("docs")
    db.add_texts("docs", ["um", "dois"], ids=["1", "2"])
    db.add_texts("docs", ["um atualizado"], ids=["1"])
    assert len(col) == 2
    assert col.get(ids=["1"])[0]["document"] == "um atualizado"
    assert col.delete(["1", "inexistente"]) == 1
    assert len(col) == 1


def test_persistence(tmp_path):
    emb = HashEmbedder(32)
    db1 = VectorDB(tmp_path, emb)
    db1.create_collection("p", metric="l2")
    db1.add_texts("p", ["alfa beta", "gama delta"], ids=["x", "y"], metadatas=[{"n": 1}, {"n": 2}])

    db2 = VectorDB(tmp_path, emb)
    col = db2.get_collection("p")
    assert len(col) == 2 and col.metric == "l2"
    assert db2.search("p", "gama delta", k=1)[0].id == "y"
    assert db2.search("p", "x", k=5, where={"n": {"$gte": 2}})[0].id == "y"


def test_metrics_exact():
    import tempfile
    from pathlib import Path

    from app.vector_store import Collection

    with tempfile.TemporaryDirectory() as d:
        for metric in ("cosine", "dot", "l2"):
            col = Collection(Path(d) / metric, metric, 2, metric, "m")
            col.upsert(np.array([[1, 0], [0, 1], [10, 10]], dtype=np.float32), ["x", "y", "z"], ids=["x", "y", "z"])
            top = col.query(np.array([1, 0.1]), k=1)[0].id
            assert top == {"cosine": "x", "dot": "z", "l2": "x"}[metric]


def test_missing_collection(db):
    with pytest.raises(CollectionNotFound):
        db.search("nao-existe", "x")


def test_dimension_mismatch(db):
    col = db.create_collection("d")
    with pytest.raises(VectorDBError):
        col.upsert(np.zeros((1, 3)), ["x"])


def test_chunking():
    text = ". ".join(f"Frase número {i}" for i in range(200))
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunk_text("curto", 100, 10) == ["curto"]
    assert chunk_text("   ", 100, 10) == []
