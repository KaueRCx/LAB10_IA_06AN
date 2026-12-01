# Bancos de Dados Vetoriais

Um banco de dados vetorial armazena embeddings: vetores numéricos que representam o significado de textos, imagens ou áudios. Textos com sentidos parecidos geram vetores próximos no espaço.

A busca por similaridade encontra os vetores mais próximos de uma consulta usando métricas como similaridade de cosseno, produto escalar ou distância euclidiana (L2).

Exemplos de bancos vetoriais populares são FAISS, Chroma, Milvus, Qdrant, Weaviate e pgvector. Este projeto implementa um banco vetorial simples do zero com NumPy.

O padrão RAG (Retrieval-Augmented Generation) usa um banco vetorial para buscar trechos relevantes e enviá-los como contexto para um modelo de linguagem responder perguntas.
