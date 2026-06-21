import json
import logging
import re
from typing import Any, Dict, List, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

import config
from graph_manager import KnowledgeGraphManager

logger = logging.getLogger("GraphRAGPipeline")

class GraphRAGPipeline:
    def __init__(self, graph_manager: KnowledgeGraphManager, api_key: str = "", model_name: str = ""):
        self.graph_manager = graph_manager
        self.api_key = api_key or config.OPENAI_API_KEY
        self.model_name = model_name or config.OPENAI_MODEL_NAME
        self.has_llm = False
        
        if self.api_key:
            try:
                self.llm = ChatOpenAI(
                    model=self.model_name,
                    api_key=self.api_key,
                    temperature=0.1,
                    openai_api_base=config.OPENAI_API_BASE
                )
                self.has_llm = True
            except Exception as e:
                logger.error(f"Failed to initialize ChatOpenAI: {e}")
                
        if not self.has_llm:
            logger.warning("No OpenAI key found. Running in Offline heuristic extraction mode.")

    def ingest_text(self, text: str) -> Dict[str, Any]:
        """
        Ingest text by extracting entities and relationships using LLM or offline checkers.
        Saves extracted nodes/edges directly to the KnowledgeGraphManager.
        """
        if not self.has_llm:
            return self._run_mock_ingestion(text)
            
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an AI assistant that extracts entities and their relationships from unstructured text.\n\n"
                "Extract all important entities (People, Tech, Organizations, Concepts) and link them. "
                "You MUST output a single valid JSON block wrapped in ```json ... ``` tags containing:\n"
                "- 'nodes': A list of objects with fields:\n"
                "  - 'id': String (unique lowercase ID, no spaces, e.g. 'alice_smith')\n"
                "  - 'name': String (clean proper name, e.g. 'Alice Smith')\n"
                "  - 'type': String ('Person', 'Organization', 'Technology', 'Location', or 'Concept')\n"
                "  - 'description': String (brief context summary)\n"
                "- 'edges': A list of objects with fields:\n"
                "  - 'source': String (matches source node 'id')\n"
                "  - 'target': String (matches target node 'id')\n"
                "  - 'relation': String (short verb/relation phrase, e.g. 'works_at', 'collaborates_with', 'uses')\n"
                "  - 'description': String (brief context detail)\n"
            )),
            ("user", "Extract entities and relationships from this text:\n\n{text}")
        ])
        
        chain = prompt | self.llm
        
        try:
            logger.info("Sending text ingestion request to LLM...")
            response = chain.invoke({"text": text})
            extracted = self._parse_extraction_json(response.content)
            
            # Save to graph manager
            added_nodes = 0
            for node in extracted.get("nodes", []):
                self.graph_manager.add_node(
                    node.get("id"),
                    node.get("name"),
                    node.get("type"),
                    node.get("description", "")
                )
                added_nodes += 1
                
            added_edges = 0
            for edge in extracted.get("edges", []):
                self.graph_manager.add_edge(
                    edge.get("source"),
                    edge.get("target"),
                    edge.get("relation"),
                    edge.get("description", "")
                )
                added_edges += 1
                
            # Reload network from database to update in-memory cache
            self.graph_manager.load_from_db()
            
            return {
                "nodes_extracted": added_nodes,
                "edges_extracted": added_edges,
                "data": extracted
            }
            
        except Exception as e:
            logger.error(f"Text ingestion LLM query failed: {e}")
            return self._run_mock_ingestion(text)

    def query_hybrid(self, user_query: str) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str]:
        """
        Perform Graph-augmented Hybrid Retrieval:
        1. Identifies entities in user query.
        2. Retrieves neighboring subgraphs (multi-hop).
        3. Formulates LLM response based on retrieved graph context.
        """
        if not self.has_llm:
            return self._run_mock_query(user_query)
            
        # 1. Identify query nodes by matching keyword list in query
        all_nodes = self.graph_manager.get_all_nodes()
        matched_node_ids = []
        
        query_words = set(re.findall(r"\b\w+\b", user_query.lower()))
        for node in all_nodes:
            # Check if name or id matches words in query
            name_words = set(re.findall(r"\b\w+\b", node["name"].lower()))
            id_words = set(re.findall(r"\b\w+\b", node["id"].lower()))
            if (name_words & query_words) or (id_words & query_words):
                matched_node_ids.append(node["id"])
                
        # 2. Gather neighboring subgraph details (2 hops max)
        retrieved_nodes = []
        retrieved_edges = []
        visited = set()
        
        for nid in matched_node_ids:
            nodes, edges = self.graph_manager.get_subgraph_around_node(nid, max_hops=2)
            for n in nodes:
                if n["id"] not in visited:
                    retrieved_nodes.append(n)
                    visited.add(n["id"])
            for e in edges:
                edge_key = (e["source"], e["target"], e["relation"])
                if edge_key not in visited:
                    retrieved_edges.append(e)
                    visited.add(edge_key)

        # 3. Form context description
        context_lines = []
        if retrieved_nodes:
            context_lines.append("Retrieved Entities:")
            for n in retrieved_nodes:
                desc = f" ({n['description']})" if n['description'] else ""
                context_lines.append(f"- {n['name']} [{n['type']}]{desc}")
                
        if retrieved_edges:
            context_lines.append("\nRetrieved Relationships:")
            for e in retrieved_edges:
                desc = f" ({e['description']})" if e['description'] else ""
                context_lines.append(f"- {e['source']} --[{e['relation']}]--> {e['target']}{desc}")
                
        context = "\n".join(context_lines)
        if not context:
            context = "No relevant knowledge graph context discovered."

        # 4. Generate final answer based on context
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an intelligent knowledge assistant. You answer user queries using the "
                "provided Knowledge Graph entity and relationship details. Do not hallucinate relationships "
                "outside the provided graph context."
            )),
            ("user", (
                "Knowledge Graph Context:\n"
                "{context}\n\n"
                "User Query: {query}\n"
                "Provide detailed answer:"
            ))
        ])
        
        chain = prompt | self.llm
        
        try:
            logger.info("Requesting LLM hybrid completion...")
            response = chain.invoke({
                "context": context,
                "query": user_query
            })
            return response.content, retrieved_nodes, retrieved_edges, context
        except Exception as e:
            logger.error(f"LLM hybrid completion failed: {e}")
            return f"Error executing hybrid query: {e}", retrieved_nodes, retrieved_edges, context

    def _parse_extraction_json(self, text: str) -> Dict[str, Any]:
        """Parse entity extraction lists from JSON markdown blocks."""
        json_match = re.search(r"```json\s*({.*?})\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip())
            except Exception:
                pass
        try:
            return json.loads(text.strip())
        except Exception:
            return {"nodes": [], "edges": []}

    def _run_mock_ingestion(self, text: str) -> Dict[str, Any]:
        """Heuristics-based fallback/mock extraction for offline builds."""
        text_lower = text.lower()
        extracted = {"nodes": [], "edges": []}
        
        # Simulates node extraction on keywords
        if "alice" in text_lower:
            extracted["nodes"].append({
                "id": "alice",
                "name": "Alice",
                "type": "Person",
                "description": "ML Engineer working at TechCorp."
            })
        if "techcorp" in text_lower:
            extracted["nodes"].append({
                "id": "techcorp",
                "name": "TechCorp",
                "type": "Organization",
                "description": "E-commerce and AI technology firm."
            })
        if "playwright" in text_lower:
            extracted["nodes"].append({
                "id": "playwright",
                "name": "Playwright",
                "type": "Technology",
                "description": "Browser automation software."
            })
            
        if "alice" in text_lower and "techcorp" in text_lower:
            extracted["edges"].append({
                "source": "alice",
                "target": "techcorp",
                "relation": "works_at",
                "description": "Alice is hired as a Senior Machine Learning engineer."
            })
            
        # Save to database
        for n in extracted["nodes"]:
            self.graph_manager.add_node(n["id"], n["name"], n["type"], n["description"])
        for e in extracted["edges"]:
            self.graph_manager.add_edge(e["source"], e["target"], e["relation"], e["description"])
            
        self.graph_manager.load_from_db()
        return {
            "nodes_extracted": len(extracted["nodes"]),
            "edges_extracted": len(extracted["edges"]),
            "data": extracted
        }

    def _run_mock_query(self, user_query: str) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], str]:
        """Offline simulation handler matching questions to mock nodes."""
        all_nodes = self.graph_manager.get_all_nodes()
        
        # Return standard mock responses
        if not all_nodes:
            mock_ans = "Offline simulation mode active. Ingest some text containing 'Alice' or 'TechCorp' first to build a graph."
            return mock_ans, [], [], "Graph empty."
            
        matched_node = all_nodes[0]
        nodes, edges = self.graph_manager.get_subgraph_around_node(matched_node["id"], max_hops=2)
        
        context = f"Retrieved Entities:\n- {matched_node['name']} [{matched_node['type']}] ({matched_node['description']})"
        mock_ans = f"According to the mock graph: **{matched_node['name']}** is categorized as a **{matched_node['type']}**. Context: {matched_node['description']}."
        
        return mock_ans, nodes, edges, context
