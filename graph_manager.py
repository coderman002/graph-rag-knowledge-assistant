import sqlite3
import logging
from typing import Any, Dict, List, Tuple
import networkx as nx

import config

logger = logging.getLogger("GraphManager")

class KnowledgeGraphManager:
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._init_db()
        self.load_from_db()

    def _init_db(self) -> None:
        """Initialize the SQLite tables for persisting the knowledge graph."""
        conn = sqlite3.connect(str(config.GRAPH_DB_PATH))
        cursor = conn.cursor()
        try:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    description TEXT
                );
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    description TEXT,
                    PRIMARY KEY (source, target, relation),
                    FOREIGN KEY (source) REFERENCES nodes(id) ON DELETE CASCADE,
                    FOREIGN KEY (target) REFERENCES nodes(id) ON DELETE CASCADE
                );
            """)
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize SQLite graph tables: {e}")
            conn.rollback()
        finally:
            conn.close()

    def clear_graph(self) -> None:
        """Clear both in-memory networkx graph and persisted database tables."""
        self.graph.clear()
        conn = sqlite3.connect(str(config.GRAPH_DB_PATH))
        cursor = conn.cursor()
        try:
            cursor.execute("DELETE FROM edges;")
            cursor.execute("DELETE FROM nodes;")
            conn.commit()
            logger.info("Knowledge Graph tables cleared successfully.")
        except Exception as e:
            logger.error(f"Failed to clear SQLite graph: {e}")
            conn.rollback()
        finally:
            conn.close()

    def add_node(self, node_id: str, name: str, node_type: str, description: str = "") -> None:
        """Add a node to the NetworkX graph and SQLite database."""
        node_id = node_id.strip().lower()
        node_type = node_type.strip().title()
        
        # Add to NetworkX
        self.graph.add_node(
            node_id,
            name=name,
            type=node_type,
            description=description
        )
        
        # Save to SQLite (upsert style)
        conn = sqlite3.connect(str(config.GRAPH_DB_PATH))
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO nodes (id, name, type, description)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    type=excluded.type,
                    description=coalesce(excluded.description, description);
            """, (node_id, name, node_type, description))
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to save node {node_id} to DB: {e}")
            conn.rollback()
        finally:
            conn.close()

    def add_edge(self, source: str, target: str, relation: str, description: str = "") -> None:
        """Add a directed relationship edge between two nodes."""
        source = source.strip().lower()
        target = target.strip().lower()
        relation = relation.strip().lower()
        
        # Ensure source and target nodes exist in NetworkX first
        if not self.graph.has_node(source):
            self.add_node(source, source.title(), "Concept")
        if not self.graph.has_node(target):
            self.add_node(target, target.title(), "Concept")
            
        # Add to NetworkX
        self.graph.add_edge(
            source,
            target,
            key=relation,
            relation=relation,
            description=description
        )
        
        # Save to SQLite
        conn = sqlite3.connect(str(config.GRAPH_DB_PATH))
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO edges (source, target, relation, description)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source, target, relation) DO UPDATE SET
                    description=coalesce(excluded.description, description);
            """, (source, target, relation, description))
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to save edge {source} -> {target} to DB: {e}")
            conn.rollback()
        finally:
            conn.close()

    def get_subgraph_around_node(self, node_id: str, max_hops: int = 2) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Traverse graph up to max_hops from start node and return visible node/edge dictionaries.
        """
        node_id = node_id.strip().lower()
        if not self.graph.has_node(node_id):
            return [], []
            
        # Extract ego network using NetworkX
        # nx.single_source_shortest_path_length returns dict of {node: distance}
        lengths = nx.single_source_shortest_path_length(self.graph.to_undirected(), node_id, cutoff=max_hops)
        subgraph_nodes_ids = set(lengths.keys())
        
        subgraph_nodes = []
        for nid in subgraph_nodes_ids:
            data = self.graph.nodes[nid]
            subgraph_nodes.append({
                "id": nid,
                "name": data.get("name", nid),
                "type": data.get("type", "Concept"),
                "description": data.get("description", "")
            })
            
        subgraph_edges = []
        # Get edges between nodes in ego network
        for u, v, key, data in self.graph.subgraph(subgraph_nodes_ids).edges(keys=True, data=True):
            subgraph_edges.append({
                "source": u,
                "target": v,
                "relation": key,
                "description": data.get("description", "")
            })
            
        return subgraph_nodes, subgraph_edges

    def load_from_db(self) -> None:
        """Load nodes and edges from SQLite database into in-memory NetworkX."""
        conn = sqlite3.connect(str(config.GRAPH_DB_PATH))
        cursor = conn.cursor()
        try:
            # Clear current networkx state
            self.graph.clear()
            
            # Load nodes
            cursor.execute("SELECT id, name, type, description FROM nodes;")
            for row in cursor.fetchall():
                self.graph.add_node(
                    row[0],
                    name=row[1],
                    type=row[2],
                    description=row[3]
                )
                
            # Load edges
            cursor.execute("SELECT source, target, relation, description FROM edges;")
            for row in cursor.fetchall():
                self.graph.add_edge(
                    row[0],
                    row[1],
                    key=row[2],
                    relation=row[2],
                    description=row[3]
                )
            logger.info(f"Restored Knowledge Graph: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges.")
        except Exception as e:
            logger.error(f"Failed to load graph from SQLite: {e}")
        finally:
            conn.close()

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        """Return list of all nodes in graph."""
        nodes = []
        for nid, data in self.graph.nodes(data=True):
            nodes.append({
                "id": nid,
                "name": data.get("name", nid),
                "type": data.get("type", "Concept"),
                "description": data.get("description", "")
            })
        return nodes

    def get_all_edges(self) -> List[Dict[str, Any]]:
        """Return list of all edges in graph."""
        edges = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edges.append({
                "source": u,
                "target": v,
                "relation": key,
                "description": data.get("description", "")
            })
        return edges
