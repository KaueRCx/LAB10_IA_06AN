# LAB10_IA_06AN

Banco de dados vetorial **local** em Python, com embeddings gerados por modelos do **HuggingFace** (`sentence-transformers`).
Inclui API REST (FastAPI), interface web, CLI, persistência em disco, filtros por metadados, testes e Docker.

> Depois do primeiro download do modelo, tudo roda offline na sua máquina.

## Funcionalidades

- **Embeddings HuggingFace**: qualquer modelo `sentence-transformers` do Hub (padrão: `paraphrase-multilingual-MiniLM-L12-v2`, que entende português e mais de 50 idiomas, com 384 dimensões).
- **Banco vetorial próprio** (NumPy): coleções, *upsert*, busca top-k exata, exclusão e persistência atômica em disco.
- **Métricas**: `cosine`, `dot` (produto escalar) e `l2` (distância euclidiana).
- **Filtros por metadados**: igualdade, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`, `$lte`.
- **Ingestão de arquivos**: `.txt`, `.md`, `.csv`, `.json`, `.html`, `.pdf`, com divisão automática em *chunks* com sobreposição.
- **Interface web** em `http://127.0.0.1:8000` e **documentação Swagger** em `/docs`.
- **CLI** para indexar pastas e consultar pelo terminal.

## Arquitetura

```
texto/arquivo ──► chunking ──► HuggingFace (sentence-transformers) ──► vetor float32
                                                                         │
consulta ──► embedding ──► similaridade (NumPy) ◄── data/<colecao>/embeddings.npy
                                 │                  data/<colecao>/records.json
                                 ▼                  data/<colecao>/meta.json
                          top-k + metadados
```

```
app/
├── config.py         # configurações (variáveis de ambiente / .env)
├── embeddings.py     # HuggingFaceEmbedder (+ HashEmbedder para testes)
├── vector_store.py   # VectorDB e Collection (núcleo do banco vetorial)
├── chunking.py       # divisão de textos em pedaços
├── loaders.py        # extração de texto de arquivos (inclui PDF)
├── main.py           # API REST FastAPI
├── cli.py            # linha de comando
└── static/           # interface web (HTML/CSS/JS puro, sem build)
notebooks/            # notebook Jupyter com a demonstração passo a passo
tests/                # testes com pytest (não precisam baixar modelo)
examples/             # documentos de exemplo
```

## Instalação

Requisitos: **Python 3.10+**. Node.js não é necessário.

### Windows (PowerShell)

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
chmod +x setup.sh && ./setup.sh
source .venv/bin/activate
```

### Manual

```bash
python -m venv .venv
# ative o ambiente virtual e depois:
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch CPU (opcional, ~200 MB)
pip install -r requirements-dev.txt
cp .env.example .env
```

> Se você tiver GPU NVIDIA, instale o PyTorch com CUDA ([pytorch.org](https://pytorch.org/get-started/locally/)) e defina `VDB_DEVICE=cuda`.

## Uso

### Servidor + interface web

```bash
python -m app.cli serve
```

Abra **http://127.0.0.1:8000** para usar a interface ou **http://127.0.0.1:8000/docs** para a API interativa.
Na primeira execução que gera embeddings, o modelo (~470 MB) é baixado do HuggingFace Hub e fica em cache.

### CLI

```bash
python -m app.cli ingest demo examples/                       # cria a coleção e indexa a pasta
python -m app.cli list                                        # lista coleções
python -m app.cli query demo "receita mineira" -k 3           # busca semântica
python -m app.cli query demo "modelos" --where '{"source": "examples/huggingface.md"}'
python -m app.cli create artigos --metric l2
python -m app.cli delete artigos
```

### API REST

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | Status, versão e modelo |
| GET | `/api/collections` | Lista coleções |
| POST | `/api/collections` | Cria coleção `{"name", "metric"}` |
| GET | `/api/collections/{nome}` | Detalhes da coleção |
| DELETE | `/api/collections/{nome}` | Remove a coleção |
| POST | `/api/collections/{nome}/documents` | Adiciona/atualiza documentos |
| POST | `/api/collections/{nome}/upload` | Envia um arquivo (multipart) |
| GET | `/api/collections/{nome}/documents?limit=&offset=` | Lista documentos |
| DELETE | `/api/collections/{nome}/documents/{id}` | Remove um documento |
| POST | `/api/collections/{nome}/query` | Busca semântica |

Exemplo:

```bash
curl -X POST localhost:8000/api/collections -H "Content-Type: application/json" \
  -d '{"name": "kb"}'

curl -X POST localhost:8000/api/collections/kb/documents -H "Content-Type: application/json" \
  -d '{"documents": [{"id": "1", "text": "Python é uma linguagem de programação", "metadata": {"cat": "tec"}}]}'

curl -X POST localhost:8000/api/collections/kb/query -H "Content-Type: application/json" \
  -d '{"query": "linguagens de programação", "k": 3, "where": {"cat": "tec"}}'

curl -F "file=@examples/vector_databases.md" localhost:8000/api/collections/kb/upload
```

### Usando como biblioteca

```python
from app.embeddings import HuggingFaceEmbedder
from app.vector_store import VectorDB

db = VectorDB("./data", HuggingFaceEmbedder("sentence-transformers/all-MiniLM-L6-v2"))
db.get_or_create_collection("notas")
db.add_texts("notas", ["O céu é azul", "Gatos gostam de dormir"], metadatas=[{"t": 1}, {"t": 2}])

for r in db.search("notas", "animais de estimação", k=1):
    print(r.score, r.document)
```

### Notebook Jupyter

O notebook [notebooks/LAB10_IA_06AN.ipynb](notebooks/LAB10_IA_06AN.ipynb) demonstra o projeto passo a passo. Ele já está salvo com as saídas, então dá para ler direto no GitHub. O conteúdo:

- embeddings e mapa de similaridade entre frases;
- chunking;
- indexação e busca semântica, inclusive multilíngue;
- filtros por metadados;
- comparação entre as métricas cosine, dot e L2;
- persistência em disco;
- visualização dos vetores em 2D com PCA;
- montagem de prompt para RAG;
- uso da API REST;
- benchmark da busca.

Para executar localmente:

```bash
jupyter notebook notebooks/LAB10_IA_06AN.ipynb
```

O notebook grava seus dados em `data/notebook_*`, que é ignorado pelo git.

## Docker

```bash
docker compose up --build
```

O modelo é baixado durante o build, então o contêiner roda sem internet. Os dados ficam em `./data`.

## Configuração

Variáveis de ambiente (ou arquivo `.env`, veja [.env.example](.env.example)):

| Variável | Padrão | Descrição |
|---|---|---|
| `VDB_DATA_DIR` | `./data` | Pasta onde os vetores são salvos |
| `VDB_MODEL_NAME` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Modelo HuggingFace |
| `VDB_DEVICE` | automático | `cpu`, `cuda` ou `mps` |
| `VDB_HOST` / `VDB_PORT` | `127.0.0.1` / `8000` | Endereço do servidor |
| `VDB_CHUNK_SIZE` / `VDB_CHUNK_OVERLAP` | `500` / `50` | Tamanho e sobreposição dos chunks (caracteres) |

Cada coleção guarda o nome do modelo com que foi criada. Se você trocar `VDB_MODEL_NAME`, crie uma coleção nova, porque vetores de modelos diferentes não são comparáveis.

## Testes

```bash
pytest -q
ruff check .
```

Os testes usam um embedder determinístico leve (`HashEmbedder`), então rodam em segundos e sem baixar modelos. O GitHub Actions executa lint e testes a cada push.

## Limitações

A busca é exata (*brute force*), adequada até algumas centenas de milhares de vetores. Para volumes maiores, o próximo passo seria um índice aproximado (ANN), como HNSW ou FAISS IVF.

## Autores

- Bruno Machado
- Kauê Righetti
- Giovanny Lino
- Guilherme Carmo
- Henrique Lucila
- Henzo Braga

Projeto desenvolvido com auxílio do [Claude](https://claude.com/claude-code), da Anthropic.

## Licença

MIT
