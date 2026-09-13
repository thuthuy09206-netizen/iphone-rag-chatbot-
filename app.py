import os
import json
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="Assistente Virtual de Loja", page_icon="🛍️", layout="centered")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("A variável de ambiente GEMINI_API_KEY não foi encontrada.")
    st.stop()

client = genai.Client(api_key=api_key)

# 1. Carregamento do catálogo
@st.cache_data
def carregar_dados_produtos():
    with open("produtos.json", "r", encoding="utf-8") as f:
        return json.load(f)

produtos = carregar_dados_produtos()

# 2. Pipeline de RAG
def produto_para_texto(p: dict) -> str:
    status = f"Disponível ({p['estoque_total']} un.)" if p['estoque_total'] > 0 else "Esgotado (0 un.)"
    return (
        f"Produto: {p['nome']}\n"
        f"Categoria: {p['categoria']}\n"
        f"Preço: R$ {p['preco']:.2f}\n"
        f"Estoque: {status}\n"
        f"Tamanhos: {', '.join(p['tamanhos_disponiveis'])}\n"
        f"Cores: {', '.join(p['cores'])}\n"
        f"Descrição: {p['descricao']}"
    )

@st.cache_resource
def indexar_catalogo():
    corpus_textos = [produto_para_texto(p) for p in produtos]
    embeddings = []
    for texto in corpus_textos:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texto
        )
        embeddings.append(np.array(response.embeddings[0].values, dtype=np.float32))
    return corpus_textos, embeddings

textos_catalogo, embeddings_catalogo = indexar_catalogo()

def buscar_contexto(query: str, top_k: int = 2) -> str:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    )
    query_vector = np.array(res.embeddings[0].values, dtype=np.float32)

    similaridades = []
    for doc_vector in embeddings_catalogo:
        score = np.dot(query_vector, doc_vector) / (np.linalg.norm(query_vector) * np.linalg.norm(doc_vector))
        similaridades.append(score)

    indices_top = np.argsort(similaridades)[-top_k:][::-1]
    return "\n\n---\n\n".join([textos_catalogo[idx] for idx in indices_top])

# 3. Geração com Streaming (digitação em tempo real)
def stream_resposta(historico_chat: list, query_atual: str):
    contexto_rag = buscar_contexto(query_atual)

    prompt_sistema = f"""Você é o assistente virtual de vendas oficial da loja de roupas.
Seu objetivo é sanar dúvidas sobre catálogo, estoque, tamanhos, cores e preços.

DIRETRIZES:
1. Baseie-se ESTRITAMENTE nos produtos fornecidos no CONTEXTO.
2. Seja direto, educado e ágil nas respostas (evite rodeios desnecessários).
3. Informe sempre preços em R$, medidas e estoque exato.

CONTEXTO:
{contexto_rag}"""

    mensagens = [f"{msg['role'].upper()}: {msg['content']}" for msg in historico_chat]
    mensagens.append(f"USER: {query_atual}")
    conversa_formatada = "\n".join(mensagens)

    # Chamada com stream ativo
    response_stream = client.models.generate_content_stream(
        model="gemini-3.6-flash",
        contents=conversa_formatada,
        config=types.GenerateContentConfig(
            system_instruction=prompt_sistema,
            temperature=0.2,
        ),
    )

    for chunk in response_stream:
        if chunk.text:
            yield chunk.text

# 4. Interface Streamlit
st.title("🛒 Loja Virtual - Atendimento")
st.caption("Consulte nosso catálogo, confira medidas, preços e estoque em tempo real.")

if "mensagens" not in st.session_state:
    st.session_state.mensagens = [
        {"role": "assistant", "content": "Olá! Seja bem-vindo à nossa loja. Em que posso te ajudar hoje?"}
    ]

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ex: Tem jaqueta corta-vento tamanho G?"):
    st.session_state.mensagens.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        # Efeito de digitação imediata na tela
        resposta_completa = st.write_stream(stream_resposta(st.session_state.mensagens[:-1], user_input))

    st.session_state.mensagens.append({"role": "assistant", "content": resposta_completa})