from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# 由数据集得到的文档对象
@dataclass
class ChapterDoc:
    book_id: str
    chapter_id: str
    chapter_index: int
    title: str
    text: str
    token_count: int
    original_summary: Optional[str]

# 底层文本块
@dataclass
class LeafChunk:
    book_id: str
    chapter_id: str
    chunk_id: str
    chapter_index: int
    chunk_index: int
    title: str
    text: str
    token_count: int
    char_start: int
    char_end: int

# chunk聚合的语义聚类节点
@dataclass
class SemanticParent:
    book_id: str
    chapter_id: str
    group_id: str
    chapter_index: int
    group_index: int
    title: str
    child_chunk_ids: List[str]
    token_count: int
    clustering_method: str
    embedding_model: str
    metadata: Dict[str, Any]

# 摘要树节点
@dataclass
class SummaryNode:
    node_id: str
    book_id: str
    chapter_id: Optional[str]
    level: int
    title: str
    summary: str
    summary_token_count: int
    child_ids: List[str]
    metadata: Dict[str, Any]

# 摘要树边
@dataclass
class TreeEdge:
    parent_id: str
    child_id: str
    parent_level: int
    child_level: int
    book_id: str
    cluster_probability: Optional[float]

# 可检索文档
@dataclass
class EvidenceDoc:
    doc_id: str
    book_id: str
    doc_type: str
    level: int
    title: str
    text: str
    token_count: int
    chapter_id: str | None
    chapter_index: int | None

# 检索证据
@dataclass
class EvidenceItem:
    book_id: str
    dimension_id: str
    rank: int
    doc_id: str
    doc_type: str # leaf_chunk or summary_node
    level: int
    title: str
    chapter_id: str | None
    chapter_index: int | None
    semantic_score: float
    retrieval_score: float
    mmr_score: float
    evidence_text: str

# 检索候选
@dataclass
class RetrievalCandidate:
    idx: int
    doc: EvidenceDoc
    semantic_score: float
    retrieval_score: float