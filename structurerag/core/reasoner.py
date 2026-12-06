"""
Multi-hop Reasoning Module.

Enables reasoning through the HSF hierarchy:
- Traverse from sentence to paragraph to section
- Find related concepts across the hierarchy
- Aggregate evidence from multiple levels
- Support multi-hop queries (A implies B, B implies C, therefore A implies C)
"""

import re
from typing import List, Dict, Set, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict, deque

from .hsf import HolisticStructuralForm, CompositeFeature, ElementaryFeature


@dataclass
class ReasoningPath:
    """A path through the HSF hierarchy for reasoning."""
    start_feature_id: str
    end_feature_id: str
    hops: List[str]  # Feature IDs in the path
    relationship: str  # Type of relationship (e.g., "contains", "part_of", "related_to")
    confidence: float = 1.0


@dataclass
class ReasoningResult:
    """Result of multi-hop reasoning."""
    query: str
    found: bool
    evidence: List[Dict[str, Any]]
    paths: List[ReasoningPath]
    confidence: float
    explanation: str


class MultiHopReasoner:
    """
    Multi-hop reasoner that traverses HSF hierarchy.
    
    Capabilities:
    - Find related concepts across hierarchy levels
    - Aggregate evidence from multiple sentences/paragraphs
    - Support transitive reasoning
    - Build knowledge graphs from HSF structure
    """
    
    def __init__(self, hsf: HolisticStructuralForm):
        self.hsf = hsf
        self._relationship_graph: Dict[str, Set[str]] = defaultdict(set)
        self._concept_index: Dict[str, Set[str]] = defaultdict(set)  # concept -> feature IDs
        self._parent_of: Dict[str, str] = {}
        self._built = False

    def build(self):
        """Build relationship graph from HSF."""
        if self._built:
            return

        self._relationship_graph.clear()
        self._concept_index.clear()
        self._parent_of.clear()

        # Index concepts (elementary features)
        for feat_id, feature in self.hsf.elementary_features.items():
            # Index by value
            self._concept_index[feature.value.lower()].add(feat_id)
            
            # Index by type
            self._concept_index[f"type:{feature.feature_type}"].add(feat_id)
        
        # Build hierarchy relationships
        for parent_id, children in self.hsf.hierarchy.items():
            for child_id in children:
                self._relationship_graph[parent_id].add(child_id)
                self._relationship_graph[child_id].add(parent_id)  # Bidirectional
                self._parent_of[child_id] = parent_id

        # Build semantic relationships from composite features
        for feat_id, feature in self.hsf.composite_features.items():
            # Children are related to this feature
            for child in feature.children:
                self._relationship_graph[feat_id].add(child.id)
                self._relationship_graph[child.id].add(feat_id)
            
            # Siblings are related
            for child_id in feature.child_ids:
                siblings = [c for c in feature.child_ids if c != child_id]
                for sibling_id in siblings:
                    self._relationship_graph[child_id].add(sibling_id)
        
        self._built = True
    
    def find_related(self, feature_id: str, max_hops: int = 3,
                    relationship_type: str = None) -> List[Tuple[str, int, float]]:
        """
        Find features related to a given feature.
        
        Args:
            feature_id: Starting feature ID
            max_hops: Maximum hops to traverse
            relationship_type: Optional filter for relationship type
            
        Returns:
            List of (feature_id, hops, confidence) tuples
        """
        if not self._built:
            self.build()
        
        visited = {feature_id}
        queue = deque([(feature_id, 0, 1.0)])  # (feature_id, hops, confidence)
        results = []

        while queue:
            current_id, hops, confidence = queue.popleft()

            if hops >= max_hops:
                continue
            
            # Get related features
            related = self._relationship_graph.get(current_id, set())
            
            for related_id in related:
                if related_id in visited:
                    continue
                
                visited.add(related_id)
                new_confidence = confidence * 0.8  # Decay confidence with each hop
                
                if related_id != feature_id:
                    results.append((related_id, hops + 1, new_confidence))
                
                queue.append((related_id, hops + 1, new_confidence))
        
        return sorted(results, key=lambda x: x[2], reverse=True)
    
    def find_concept_locations(self, concept: str) -> List[Tuple[str, str]]:
        """
        Find all locations where a concept appears.
        
        Args:
            concept: The concept to search for
            
        Returns:
            List of (feature_id, feature_type) tuples
        """
        if not self._built:
            self.build()
        
        concept_lower = concept.lower()
        locations = []
        
        # Direct match
        if concept_lower in self._concept_index:
            for feat_id in self._concept_index[concept_lower]:
                feat = self.hsf.get_feature(feat_id)
                if feat:
                    feat_type = getattr(feat, 'feature_type', 'unknown')
                    locations.append((feat_id, feat_type))
        
        # Fuzzy match (contains)
        for concept_key, feat_ids in self._concept_index.items():
            if concept_lower in concept_key or concept_key in concept_lower:
                for feat_id in feat_ids:
                    feat = self.hsf.get_feature(feat_id)
                    if feat:
                        feat_type = getattr(feat, 'feature_type', 'unknown')
                        if (feat_id, feat_type) not in locations:
                            locations.append((feat_id, feat_type))
        
        return locations
    
    def reason_about(self, query: str, max_hops: int = 3) -> ReasoningResult:
        """
        Reason about a query using multi-hop traversal.
        
        Args:
            query: The query to reason about
            max_hops: Maximum hops for reasoning
            
        Returns:
            ReasoningResult with evidence and explanation
        """
        if not self._built:
            self.build()
        
        # Tokenize query. Regex word tokens: str.split keeps punctuation
        # attached, so 'scoring.' never matched the concept index.
        query_terms = re.findall(r'\b\w+\b', query.lower())
        
        # Find concept locations
        all_locations = []
        for term in query_terms:
            if len(term) > 2:  # Skip short words
                locations = self.find_concept_locations(term)
                all_locations.extend(locations)
        
        if not all_locations:
            return ReasoningResult(
                query=query,
                found=False,
                evidence=[],
                paths=[],
                confidence=0.0,
                explanation="No concepts found in knowledge base"
            )
        
        # Gather evidence through multi-hop reasoning
        evidence = []
        all_paths = []
        
        for start_id, start_type in all_locations[:5]:  # Limit to top 5 concepts
            related = self.find_related(start_id, max_hops=max_hops)
            
            for related_id, hops, confidence in related[:3]:  # Top 3 per concept
                related_feature = self.hsf.get_feature(related_id)
                if related_feature:
                    # Get content
                    if isinstance(related_feature, ElementaryFeature):
                        content = related_feature.value
                        feat_type = related_feature.feature_type
                    else:
                        content = self._get_feature_text(related_feature)
                        feat_type = related_feature.feature_type
                    
                    evidence.append({
                        'feature_id': related_id,
                        'type': feat_type,
                        'content': content[:200],
                        'hops': hops,
                        'confidence': confidence
                    })
                    
                    # Create path
                    path = ReasoningPath(
                        start_feature_id=start_id,
                        end_feature_id=related_id,
                        hops=[start_id, related_id],
                        relationship="related_to",
                        confidence=confidence
                    )
                    all_paths.append(path)
        
        # Aggregate confidence
        avg_confidence = sum(e['confidence'] for e in evidence) / len(evidence) if evidence else 0.0
        
        return ReasoningResult(
            query=query,
            found=len(evidence) > 0,
            evidence=evidence,
            paths=all_paths,
            confidence=avg_confidence,
            explanation=f"Found {len(evidence)} related concepts through {max_hops}-hop reasoning"
        )
    
    def _get_feature_text(self, feature: CompositeFeature) -> str:
        """Get text content of a feature."""
        if feature.feature_type == 'sentence':
            return " ".join(child.value for child in sorted(
                feature.children, key=lambda c: c.position
            ))
        else:
            parts = []
            for child_id in feature.child_ids:
                child = self.hsf.get_feature(child_id)
                if child:
                    if isinstance(child, CompositeFeature):
                        parts.append(self._get_feature_text(child))
                    elif isinstance(child, ElementaryFeature):
                        parts.append(child.value)
            return " ".join(parts)
    
    def get_hierarchy_path(self, feature_id: str) -> List[str]:
        """Get the full hierarchy path for a feature. O(depth), no scanning."""
        if not self._built:
            self.build()

        path = [feature_id]
        current_id = feature_id
        seen = {current_id}

        while True:
            parent_id = self._parent_of.get(current_id)
            if parent_id is None or parent_id in seen:
                break
            path.insert(0, parent_id)
            seen.add(parent_id)
            current_id = parent_id

        return path
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get reasoning statistics."""
        return {
            'total_concepts': len(self._concept_index),
            'total_relationships': sum(len(rels) for rels in self._relationship_graph.values()) // 2,
            'hierarchy_levels': len(set(
                len(self.get_hierarchy_path(fid)) 
                for fid in self.hsf.composite_features.keys()
            )),
            'built': self._built
        }
