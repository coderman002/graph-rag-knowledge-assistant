# GraphRAG Knowledge Assistant 🌐🔍

A production-grade **Local GraphRAG** query, retrieval, and ingestion assistant. This system builds a relational knowledge graph by extracting entities and connections from unstructured text, indexing them in SQLite and NetworkX, and performing hybrid graph-vector routing to resolve multi-hop questions where standard vector search fails.

---

## 🚀 Key Features

* **Entity-Relation Extraction Loop**: Automatic parsing of entities (e.g., People, Organizations, Technologies, Locations, Concepts) and their relationship edges from text.
* **Hybrid Graph-Vector Query Routing**: Matches user query terms with existing knowledge graph nodes, traverses the graph structure (up to 2-hop ego subgraphs), and feeds structured graph context to the LLM to generate precise, hallucination-free answers.
* **Dark-Mode Visual Dashboard**: A premium Streamlit dashboard to interactively type queries, ingest text source documents, inspect real-time processing logs, and visualize the active subgraphs with customized dark-themed Plotly or Matplotlib network layouts.
* **SQLite Persistence + NetworkX**: Dual-layer storage ensures high-speed in-memory graph operations (NetworkX) and persistent long-term storage (SQLite).
* **Fully Containerized & Tested**: Docker configuration, GitHub Actions CI pipeline, and modular pytest suite.

---

## 📐 System Architecture

The following diagram illustrates how text is processed, stored, retrieved, and summarized by the GraphRAG pipeline:

```mermaid
flowchart TD
    A[Unstructured Text Ingestion] --> B{LLM / Heuristic Extractor}
    B -->|Nodes & Edges| C[(SQLite Database)]
    B -->|InMemory Cache| D[NetworkX MultiDiGraph]
    
    E[User Query] --> F[Keyword Entity Matcher]
    F -->|Target Entities| G[Subgraph Traversal (2-Hop Ego)]
    G --> H[Graph Context Assembler]
    
    H --> I[LLM Prompt Consolidation]
    I --> J[Hallucination-Free Synthesis]
    J --> K[Streamlit UI Output & Graph Visualizer]
```

---

## 🛠️ Tech Stack

* **Core**: Python 3.11
* **Graph Engine**: NetworkX
* **Storage**: SQLite
* **Orchestration**: LangChain, OpenAI API
* **Web UI**: Streamlit, Matplotlib (Plotly rendering option)
* **DevOps**: Docker, docker-compose, GitHub Actions

---

## 📥 Getting Started

### 1. Prerequisites
Ensure you have Python 3.11 installed. You can also run the service inside a Docker container.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Setup
Copy the `.env.example` file to `.env` and set your credentials:
```bash
cp .env.example .env
```
Inside `.env`:
```env
OPENAI_API_KEY=your-openai-api-key
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_MODEL_NAME=gpt-4o-mini
GRAPH_DB_PATH=data/graphrag.db
```

### 4. Run the Dashboard
Start the Streamlit application locally:
```bash
streamlit run app.py --server.port 8506
```
Open [http://localhost:8506](http://localhost:8506) in your browser.

---

## 🐳 Docker Deployment

To launch the assistant inside a containerized setup:
```bash
# Build and run with docker-compose
docker-compose up --build -d
```
The application will be accessible at [http://localhost:8506](http://localhost:8506).

---

## 🧪 Running Tests & Lints

We maintain 100% test coverage for the core graph manager and pipeline functions.

```bash
# Run tests
python -m pytest -v

# Run lint checking
python -m ruff check .
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
