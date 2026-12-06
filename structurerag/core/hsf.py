"""
Core data structures for Holistic Structural Form (HSF) representation.

This module defines the fundamental building blocks:
- ElementaryFeature: Basic units (words, tokens, characters)
- CompositeFeature: Hierarchical combinations of features
- HolisticStructuralForm: Container for the complete structure
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple, Any
from hashlib import sha256
import json


@dataclass(frozen=True)
class ElementaryFeature:
    """
    An elementary (atomic) feature representing a basic unit of knowledge.
    
    In text processing, these are typically tokens, words, or characters.
    Each feature has a unique identifier based on its content and context.
    """
    id: str
    value: str
    feature_type: str  # 'word', 'phrase', 'sentence', 'character', etc.
    position: int  # Position in the original sequence
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        # Generate deterministic ID if not provided
        if not self.id:
            content = f"{self.feature_type}:{self.value}:{self.position}"
            object.__setattr__(self, 'id', sha256(content.encode()).hexdigest()[:16])
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'value': self.value,
            'type': self.feature_type,
            'position': self.position,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ElementaryFeature':
        return cls(
            id=data['id'],
            value=data['value'],
            feature_type=data['type'],
            position=data['position'],
            metadata=data.get('metadata', {})
        )


@dataclass
class CompositeFeature:
    """
    A composite feature representing a structured combination of elementary
    or other composite features.
    
    Composite features form the hierarchical structure, enabling:
    - Pattern recognition across multiple levels
    - Unique representation of recurring structures
    - Lossless reconstruction of original text
    """
    id: str
    feature_type: str  # 'sentence', 'paragraph', 'section', 'document', etc.
    children: List[ElementaryFeature] = field(default_factory=list)
    child_ids: List[str] = field(default_factory=list)
    context: Optional[str] = None
    structural_signature: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        # Generate deterministic signature based on children structure
        if not self.structural_signature:
            self._compute_signature()
    
    def _compute_signature(self):
        """Compute a unique signature for this composite feature."""
        # Sort children by position for deterministic signature
        sorted_children = sorted(self.children, key=lambda c: c.position)
        content_parts = [f"{c.feature_type}:{c.value}" for c in sorted_children]
        signature_input = f"{self.feature_type}:{'|'.join(content_parts)}"
        self.structural_signature = sha256(signature_input.encode()).hexdigest()[:16]
        
        if not self.id:
            object.__setattr__(self, 'id', self.structural_signature)
    
    def add_child(self, feature: ElementaryFeature):
        """Add a child feature to this composite feature."""
        self.children.append(feature)
        self.child_ids.append(feature.id)
        # Recompute signature after modification
        self._compute_signature()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'type': self.feature_type,
            'children': [c.to_dict() for c in self.children],
            'child_ids': self.child_ids,
            'context': self.context,
            'signature': self.structural_signature,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CompositeFeature':
        children = [ElementaryFeature.from_dict(c) for c in data.get('children', [])]
        return cls(
            id=data['id'],
            feature_type=data['type'],
            children=children,
            child_ids=data.get('child_ids', []),
            context=data.get('context'),
            structural_signature=data.get('signature', ''),
            metadata=data.get('metadata', {})
        )


@dataclass
class HolisticStructuralForm:
    """
    The complete Holistic Structural Form representation.
    
    HSF is a hierarchical structure that:
    - Transforms unstructured text into deterministic structures
    - Enables lossless reconstruction of original text
    - Supports structure-based search and matching
    - Provides full traceability to source documents
    """
    document_id: str
    title: str = ""
    elementary_features: Dict[str, ElementaryFeature] = field(default_factory=dict)
    composite_features: Dict[str, CompositeFeature] = field(default_factory=dict)
    hierarchy: Dict[str, List[str]] = field(default_factory=dict)  # parent_id -> [child_ids]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_elementary_feature(self, feature: ElementaryFeature):
        """Add an elementary feature to the HSF."""
        self.elementary_features[feature.id] = feature
    
    def add_composite_feature(self, feature: CompositeFeature):
        """Add a composite feature to the HSF."""
        self.composite_features[feature.id] = feature
    
    def add_hierarchy(self, parent_id: str, child_ids: List[str]):
        """Establish hierarchical relationship between features."""
        if parent_id not in self.hierarchy:
            self.hierarchy[parent_id] = []
        self.hierarchy[parent_id].extend(child_ids)
    
    def get_feature(self, feature_id: str) -> Optional[ElementaryFeature | CompositeFeature]:
        """Get a feature by its ID."""
        if feature_id in self.elementary_features:
            return self.elementary_features[feature_id]
        if feature_id in self.composite_features:
            return self.composite_features[feature_id]
        return None
    
    def get_children(self, parent_id: str) -> List[ElementaryFeature | CompositeFeature]:
        """Get all children of a feature."""
        children_ids = self.hierarchy.get(parent_id, [])
        children = []
        for cid in children_ids:
            feature = self.get_feature(cid)
            if feature:
                children.append(feature)
        return children
    
    def reconstruct_text(self) -> str:
        """
        Reconstruct the original text from the HSF (lossless).

        Every word token records the exact source gap that precedes it in
        ``metadata['sep']``. Replaying those gaps in position order returns the
        input verbatim, punctuation and whitespace included.

        Tokens with no recorded separator fall back to a single space. Only the
        first token of each chunk added by
        :meth:`StructureBuilder.build_from_chunks` relies on that fallback, so
        text assembled in chunks reconstructs chunk-by-chunk, not byte-exact at
        the joins.
        """
        tokens = sorted(
            (f for f in self.elementary_features.values() if f.feature_type == 'word'),
            key=lambda f: f.position,
        )
        body = "".join(
            (f.metadata.get('sep', ' ') if isinstance(f.metadata, dict) else ' ') + f.value
            for f in tokens
        )
        return body + self.metadata.get('trailing', '')
    
    def get_structure_summary(self) -> Dict[str, int]:
        """Get a summary of the HSF structure."""
        type_counts = {}
        for feat in self.composite_features.values():
            ftype = feat.feature_type
            type_counts[ftype] = type_counts.get(ftype, 0) + 1
        
        return {
            'total_elementary': len(self.elementary_features),
            'total_composite': len(self.composite_features),
            'by_type': type_counts,
            'hierarchy_levels': len(self.hierarchy)
        }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'document_id': self.document_id,
            'title': self.title,
            'elementary_features': {k: v.to_dict() for k, v in self.elementary_features.items()},
            'composite_features': {k: v.to_dict() for k, v in self.composite_features.items()},
            'hierarchy': self.hierarchy,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HolisticStructuralForm':
        hsf = cls(
            document_id=data['document_id'],
            title=data.get('title', '')
        )
        
        for feat_data in data.get('elementary_features', {}).values():
            hsf.add_elementary_feature(ElementaryFeature.from_dict(feat_data))
        
        for feat_data in data.get('composite_features', {}).values():
            hsf.add_composite_feature(CompositeFeature.from_dict(feat_data))
        
        hsf.hierarchy = data.get('hierarchy', {})
        hsf.metadata = data.get('metadata', {})
        
        return hsf
    
    def save(self, filepath: str):
        """Save HSF to a JSON file."""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'HolisticStructuralForm':
        """Load HSF from a JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
