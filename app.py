import logging
import time
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

import config
from graph_manager import KnowledgeGraphManager
from graph_rag_pipeline import GraphRAGPipeline

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GraphApp")

# Page config
st.set_page_config(
    page_title="GraphRAG Knowledge Assistant — Knowledge Graph Workspace",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark-themed, glassmorphic layout
st.markdown("""
<style>
    /* Dark Theme Global Rules */
    .stApp {
        background-color: #0b0f19;
        color: #d1d5db;
    }
    
    /* Header Gradient Banner */
    .banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #0b0f19 100%);
        border: 1px solid #312e81;
        border-radius: 12px;
        padding: 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4);
    }
    .banner h1 {
        background: linear-gradient(90deg, #a78bfa 0%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .banner p {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-top: 0;
    }
    
    /* KPI Glassmorphic Cards */
    .kpi-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 1.5rem;
        flex-wrap: wrap;
    }
    .kpi-card {
        flex: 1;
        min-width: 220px;
        background: rgba(17, 24, 39, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: #a78bfa;
    }
    .kpi-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #a78bfa;
    }
    .kpi-lbl {
        font-size: 0.85rem;
        color: #9ca3af;
        text-transform: uppercase;
        margin-top: 0.2rem;
    }
    
    /* Log console container */
    .context-console {
        background-color: #030712;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 1rem;
        font-family: 'Courier New', Courier, monospace;
        color: #f472b6;
        max-height: 250px;
        overflow-y: auto;
        font-size: 0.85rem;
    }
    
    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
</style>
""", unsafe_allow_html=True)

# Render Banner
st.markdown("""
<div class="banner">
    <h1>🕸️ GraphRAG Knowledge Assistant</h1>
    <p>Construct local Knowledge Graphs from raw files and execute multi-hop query RAG with visual subgraph citation maps.</p>
</div>
""", unsafe_allow_html=True)

# Instantiates managers
if "graph_manager" not in st.session_state:
    st.session_state.graph_manager = KnowledgeGraphManager()

graph_manager = st.session_state.graph_manager

# Sidebar controls
st.sidebar.markdown("### 🎛️ GraphRAG Settings")

openai_key = st.sidebar.text_input(
    "OpenAI API Key",
    value=config.OPENAI_API_KEY,
    type="password",
    help="Overrides default API key for graph construction and hybrid completer."
)

st.sidebar.markdown("---")

# Seeding preset templates
presets = {
    "Select Template...": "",
    "Preset 1: TechCorp Team": (
        "Alice is an ML Engineer at TechCorp. Bob is a Product Manager at TechCorp. "
        "Alice collaborates with Bob on the Recommendation Engine. "
        "The Recommendation Engine uses Python and PyTorch. "
        "TechCorp is located in San Francisco."
    ),
    "Preset 2: Clinical trials": (
        "John is a patient diagnosed with Diabetes. John takes Metformin. "
        "Metformin is manufactured by PharmaCo. PharmaCo is based in Basel, Switzerland. "
        "Metformin regulates Glucose levels."
    )
}
selected_preset = st.sidebar.selectbox("Load Sample Raw Text", list(presets.keys()), index=0)
preset_text = presets[selected_preset]

# Sidebar actions
if st.sidebar.button("🗑️ Clear Knowledge Graph", use_container_width=True):
    graph_manager.clear_graph()
    st.sidebar.success("Knowledge Graph cleared from memory and database tables.")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 🚦 System Status")
if openai_key:
    st.sidebar.markdown("- **Planning engine**: Active (LLM-driven) 🟢")
else:
    st.sidebar.markdown("- **Planning engine**: Offline Heuristic Mode 🟡")
st.sidebar.markdown(f"- **Nodes loaded**: {len(graph_manager.graph.nodes)}")
st.sidebar.markdown(f"- **Edges loaded**: {len(graph_manager.graph.edges)}")

# Pipeline setup
pipeline = GraphRAGPipeline(graph_manager, api_key=openai_key)

# Global metrics calculations
total_nodes = len(graph_manager.graph.nodes)
total_edges = len(graph_manager.graph.edges)
nodes_list = graph_manager.get_all_nodes()
node_types = set([n["type"] for n in nodes_list])
dominant_type = pd.DataFrame(nodes_list)["type"].mode()[0] if nodes_list else "N/A"

st.markdown(f"""
<div class="kpi-row">
    <div class="kpi-card"><div class="kpi-val">{total_nodes}</div><div class="kpi-lbl">Total Graph Nodes</div></div>
    <div class="kpi-card"><div class="kpi-val">{total_edges}</div><div class="kpi-lbl">Total Relationships</div></div>
    <div class="kpi-card"><div class="kpi-val">{dominant_type}</div><div class="kpi-lbl">Dominant Entity Type</div></div>
</div>
""", unsafe_allow_html=True)

# Main layout tabs
tab_visual, tab_query, tab_ingest = st.tabs([
    "🎨 Graph Explorer & Visualization",
    "💬 Hybrid Query (GraphRAG QA)",
    "📄 Document Ingestion Console"
])

# Matplotlib helper to draw graph inside dark-themed backgrounds
def draw_graph_nodes(nodes_to_draw, edges_to_draw, title="Knowledge Graph Layout"):
    """Plot network nodes/edges using matplotlib with custom dark styles."""
    if not nodes_to_draw:
        st.warning("No nodes to render in the visualization plot.")
        return
        
    G = nx.MultiDiGraph()
    for n in nodes_to_draw:
        G.add_node(n["id"], name=n["name"], type=n["type"])
    for e in edges_to_draw:
        G.add_edge(e["source"], e["target"], key=e["relation"], relation=e["relation"])
        
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#0f172a')
    
    try:
        # Layout pos using spring algorithms
        pos = nx.spring_layout(G, k=0.7, seed=42)
        
        # Color coding by Node type
        type_colors = {
            "Person": "#a78bfa",
            "Organization": "#f472b6",
            "Technology": "#38bdf8",
            "Location": "#34d399",
            "Concept": "#fb7185"
        }
        
        colors = []
        for node in G.nodes():
            n_type = G.nodes[node].get("type", "Concept")
            colors.append(type_colors.get(n_type, "#94a3b8"))
            
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=colors,
            node_size=750,
            alpha=0.95
        )
        
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            edge_color='#475569',
            width=1.5,
            arrows=True,
            arrowsize=15,
            connectionstyle='arc3, rad = 0.1'
        )
        
        # Pull clean labels
        labels = {n: G.nodes[n].get("name", n) for n in G.nodes()}
        nx.draw_networkx_labels(
            G, pos, ax=ax,
            labels=labels,
            font_color='#f1f5f9',
            font_size=9,
            font_weight='bold'
        )
        
        ax.axis('off')
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Failed to render matplotlib canvas plot: {e}")
    finally:
        plt.close(fig)

with tab_visual:
    st.markdown("### 🗺️ Visual Network Layout")
    
    if total_nodes > 0:
        col_canvas, col_grids = st.columns([5, 4])
        
        with col_canvas:
            draw_graph_nodes(graph_manager.get_all_nodes(), graph_manager.get_all_edges())
            
        with col_grids:
            st.markdown("#### Nodes Registry")
            df_nodes = pd.DataFrame(graph_manager.get_all_nodes())
            st.dataframe(df_nodes[["name", "type", "description"]], use_container_width=True, hide_index=True)
            
            st.markdown("#### Relationships Registry")
            df_edges = pd.DataFrame(graph_manager.get_all_edges())
            if not df_edges.empty:
                st.dataframe(df_edges[["source", "relation", "target", "description"]], use_container_width=True, hide_index=True)
            else:
                st.info("No connections registered yet.")
    else:
        st.info("Knowledge Graph is currently empty. Ingest text or select a preset template in the sidebar to populate entities.")

with tab_query:
    st.markdown("### 💬 Graph-Augmented QA")
    st.write("Pose queries requiring relational/multi-hop reasoning. The agent will retrieve relevant subgraphs and synthesize answers.")
    
    question = st.text_input("Enter your search query...", "Who collaborates with Bob and what tools do they use?")
    
    query_btn = st.button("🔍 Execute Hybrid Search", use_container_width=True)
    
    if query_btn and question:
        with st.spinner("Searching vectors & traversing entity networks..."):
            ans, r_nodes, r_edges, context_str = pipeline.query_hybrid(question)
            
            c1, c2 = st.columns([3, 2])
            
            with c1:
                st.markdown("#### 💡 GraphRAG Response")
                st.write(ans)
                
                # Expandable semantic text context
                with st.expander("📄 View Compiled Graph Context (Prompts Feed)", expanded=False):
                    st.markdown(f'<div class="context-console">{context_str.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
                    
            with c2:
                st.markdown("#### 🗺️ Retrieved Citation Subgraph")
                if r_nodes:
                    draw_graph_nodes(r_nodes, r_edges, "Retrieved Subgraph Context")
                else:
                    st.warning("No citation subgraph node relationships retrieved matching query keywords.")

with tab_ingest:
    st.markdown("### 📄 Document Ingestion")
    st.write("Paste unstructured reports, text summaries, or documentation to construct node relationship graphs automatically.")
    
    # Pre-fills text from presets if selected
    text_input = st.text_area("Unstructured Text Document", value=preset_text, height=250)
    
    ingest_btn = st.button("🏗️ Extract Graph Entities", use_container_width=True)
    
    if ingest_btn and text_input:
        with st.spinner("Analyzing paragraphs and extracting entity-relation maps..."):
            result = pipeline.ingest_text(text_input)
            
            n_count = result.get("nodes_extracted", 0)
            e_count = result.get("edges_extracted", 0)
            
            st.success(f"Success! Extracted **{n_count}** nodes and **{e_count}** relationships successfully.")
            
            # Show previews
            data = result.get("data", {})
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Nodes Extracted")
                st.json(data.get("nodes", []))
            with col2:
                st.markdown("#### Edges Extracted")
                st.json(data.get("edges", []))
            
            # Delay to refresh cache
            time.sleep(1)
            st.rerun()
