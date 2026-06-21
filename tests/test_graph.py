from unittest.mock import MagicMock, patch

import config
from graph_manager import KnowledgeGraphManager
from graph_rag_pipeline import GraphRAGPipeline


def test_graph_manager_persistence(tmp_path):
    """Test adding nodes and edges, SQLite serialization, and loading from DB."""
    # Temporarily override database path
    test_db_path = tmp_path / "test_graphrag.db"
    
    with patch.object(config, "GRAPH_DB_PATH", test_db_path):
        gm = KnowledgeGraphManager()
        
        # Verify initial state is empty
        assert len(gm.graph.nodes) == 0
        
        # Add nodes
        gm.add_node("node1", "Node One", "Person", "A test person node.")
        gm.add_node("node2", "Node Two", "Organization", "A test company node.")
        
        # Add relationship
        gm.add_edge("node1", "node2", "works_at", "Node One works at Node Two.")
        
        # Assert in-memory graph contains them
        assert gm.graph.has_node("node1")
        assert gm.graph.has_node("node2")
        assert gm.graph.has_edge("node1", "node2", key="works_at")
        
        # Instantiate new manager and load from SQLite
        gm_new = KnowledgeGraphManager()
        assert len(gm_new.graph.nodes) == 2
        assert len(gm_new.graph.edges) == 1
        assert gm_new.graph.has_edge("node1", "node2", key="works_at")
        
        # Clear graph and verify tables are cleared
        gm_new.clear_graph()
        assert len(gm_new.graph.nodes) == 0


def test_graph_manager_ego_subgraph(tmp_path):
    """Test retrieving nodes/edges up to 2 hops away from an ego node."""
    test_db_path = tmp_path / "test_graphrag.db"
    
    with patch.object(config, "GRAPH_DB_PATH", test_db_path):
        gm = KnowledgeGraphManager()
        
        # Map: n1 -> n2 -> n3 -> n4
        gm.add_edge("n1", "n2", "links")
        gm.add_edge("n2", "n3", "links")
        gm.add_edge("n3", "n4", "links")
        
        # Get subgraph around n1 (2 hops -> should include n1, n2, n3)
        nodes, edges = gm.get_subgraph_around_node("n1", max_hops=2)
        node_ids = [n["id"] for n in nodes]
        
        assert "n1" in node_ids
        assert "n2" in node_ids
        assert "n3" in node_ids
        assert "n4" not in node_ids
        assert len(edges) == 2


def test_pipeline_extract_json():
    """Test pipeline JSON string extractor cleans markdown ticks."""
    pipeline = GraphRAGPipeline(MagicMock(), api_key="")
    
    json_text = """```json
{
  "nodes": [{"id": "a", "name": "A"}],
  "edges": [{"source": "a", "target": "b", "relation": "links"}]
}
```"""
    parsed = pipeline._parse_extraction_json(json_text)
    assert len(parsed["nodes"]) == 1
    assert parsed["nodes"][0]["id"] == "a"
    assert len(parsed["edges"]) == 1


def test_pipeline_mock_modes(tmp_path):
    """Test pipeline text ingestion and query runs in simulated offline mode."""
    test_db_path = tmp_path / "test_graphrag.db"
    
    with patch.object(config, "GRAPH_DB_PATH", test_db_path):
        gm = KnowledgeGraphManager()
        pipeline = GraphRAGPipeline(gm, api_key="")
        assert pipeline.has_llm is False
        
        # Ingest text containing keywords
        res = pipeline.ingest_text("Alice works at TechCorp and uses Playwright.")
        assert res["nodes_extracted"] == 3
        assert res["edges_extracted"] == 1
        
        # Run hybrid query
        ans, nodes, edges, context = pipeline.query_hybrid("Tell me about Alice")
        assert "Alice" in ans
        assert len(nodes) == 2
        assert "Retrieved Entities" in context


@patch("graph_rag_pipeline.ChatOpenAI")
def test_pipeline_llm_ingest(mock_chat_openai, tmp_path):
    """Test LLM-driven graph ingestion with mocked responses."""
    test_db_path = tmp_path / "test_graphrag.db"
    
    mock_llm_instance = MagicMock()
    mock_chat_openai.return_value = mock_llm_instance
    
    mock_response = MagicMock()
    mock_response.content = """```json
{
  "nodes": [
    {"id": "john", "name": "John Doe", "type": "Person", "description": "Subject"}
  ],
  "edges": []
}
```"""
    mock_llm_instance.invoke.return_value = mock_response
    mock_llm_instance.return_value = mock_response

    with patch.object(config, "GRAPH_DB_PATH", test_db_path):
        gm = KnowledgeGraphManager()
        pipeline = GraphRAGPipeline(gm, api_key="fake-key")
        assert pipeline.has_llm is True
        
        res = pipeline.ingest_text("Text about John Doe")
        
        assert res["nodes_extracted"] == 1
        assert gm.graph.has_node("john")
        assert gm.graph.nodes["john"]["name"] == "John Doe"
