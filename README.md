# 🛍️ Chatbot de E-Commerce com RAG, Gemini & Streamlit

Assistente conversacional inteligente para lojas virtuais focado no atendimento ao cliente. O chatbot responde dúvidas sobre catálogo de produtos, faixas de preço, tamanhos, variações de cores e disponibilidade de estoque em tempo real.

O projeto utiliza a arquitetura **RAG (Retrieval-Augmented Generation)** com busca por similaridade de cosseno sobre vetores semânticos, evitando alucinações e garantindo que o assistente responda estritamente com base nos dados reais do estoque.

---

## 🛠️ Tecnologias Utilizadas

- **Linguagem:** Python 3.10+
- **LLM de Geração:** Google Gemini (`gemini-3.6-flash`) com resposta em Streaming contínuo
- **Embeddings Vetoriais:** Google Embeddings (`gemini-embedding-001`)
- **Pipeline RAG:** Cálculo de Similaridade por Cosseno via **NumPy**
- **Interface Gráfica:** **Streamlit** (UI interativa de chat)
- **Gerenciamento de Segredos:** `python-dotenv`

---

## 🏗️ Arquitetura do RAG

1. **Ingestão e Indexação:** O catálogo em `produtos.json` é estruturado em blocos textuais informativos e vetorizado uma única vez na inicialização via `@st.cache_resource`.
2. **Busca Semântica:** A pergunta do cliente é transformada em um vetor de embedding e comparada contra os produtos indexados via cálculo matricial de similaridade por cosseno.
3. **Injeção de Contexto:** Os produtos com maior pontuação (`top_k`) são injetados diretamente na `system_instruction` do modelo de linguagem.
4. **Geração com Streaming:** O `gemini-3.6-flash` gera a resposta de vendas com baixa temperatura (`0.2`) e exibe o texto palavra por palavra em tempo real (`st.write_stream`).

---

## 📋 Pré-requisitos

1. **Python 3.10 ou superior** instalado.
2. **Chave de API do Google AI Studio** (obtenha gratuitamente em [aistudio.google.com](https://aistudio.google.com)).
3. **Git** instalado na máquina.

---

## 🚀 Como Executar o Projeto

Escolha as instruções de acordo com o seu sistema operacional:

### 🪟 Windows (PowerShell)

1. Clone o repositório e acesse a pasta:
```powershell
git clone [https://github.com/Edu24aa/ecommerce-rag-chatbot.git](https://github.com/Edu24aa/ecommerce-rag-chatbot.git)
cd ecommerce-rag-chatbot
## 🚀 Como Executar

Crie e ative o ambiente virtual: python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

Instale as dependências:  pip install -r requirements.txt

Configure sua chave de API e execute:  $env:GEMINI_API_KEY="SUA_CHAVE_AQUI"
streamlit run app.py

Linux (Ubuntu/Debian/Fedora)
Clone o repositório e acesse a pasta: git clone [https://github.com/Edu24aa/ecommerce-rag-chatbot.git](https://github.com/Edu24aa/ecommerce-rag-chatbot.git)
cd ecommerce-rag-chatbot
Certifique-se de ter o suporte a venv instalado e inicialize o ambiente: # Caso necessário: sudo apt install python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate

Instale as dependências: pip install -r requirements.txt
Configure a variável de ambiente e execute: export GEMINI_API_KEY="SUA_CHAVE_AQUI"
streamlit run app.py

🍎 macOS
Clone o repositório e acesse a pasta: git clone [https://github.com/Edu24aa/ecommerce-rag-chatbot.git](https://github.com/Edu24aa/ecommerce-rag-chatbot.git)
cd ecommerce-rag-chatbot
Crie e ative o ambiente virtual: python3 -m venv .venv
source .venv/bin/activate
Instale as dependências: pip install -r requirements.txt
Configure a variável de ambiente e inicie a aplicação: export GEMINI_API_KEY="SUA_CHAVE_AQUI"
streamlit run app.py

Estrutura do Diretório
ecommerce-rag-chatbot/
├── app.py              # Interface Streamlit, RAG e integração com Gemini
├── produtos.json       # Base de conhecimento (catálogo da loja e estoque)
├── requirements.txt    # Lista de dependências do Python
├── .gitignore          # Proteção de arquivos sensíveis (.env e ambientes virtuais)
├── README.md           # Documentação técnica do projeto
└── readme.txt          # Guia de inicialização em texto puro

🧪 Exemplos de Perguntas para Testar
"Vocês têm jaqueta corta-vento tamanho G?"

"Quais calçados têm disponíveis e quais são os tamanhos?"

"Tem alguma calça jeans? Quanto custa?"

"O que vocês têm em estoque abaixo de R$ 150?"
