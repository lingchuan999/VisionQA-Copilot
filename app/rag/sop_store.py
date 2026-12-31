"""
阶段 8 中文 RAG 检索模块：
- 使用 BAAI/bge-small-zh-v1.5 (强制 device="cpu", 512 维, 0MB GPU 显存) 做中文语义向量化
- 使用 FAISS IndexFlatIP (L2 归一化后内积 = 余弦相似度) 毫秒级召回 Top-K 规范原文
- 低于相似度门槛 min_score 时返回 matched=False，避免超纲问题触发大模型胡编
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


@dataclass
class SOPChunk:
    chunk_id: int
    source: str
    doc_title: str
    section: str
    content: str


def split_markdown_by_sections(md_path: Path, start_id: int) -> list[SOPChunk]:
    """按 Markdown 二级标题 (##) 切块，每块保留完整条款与出处标题。"""
    text = md_path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()
    doc_title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else md_path.stem

    parts = re.split(r"(?m)^##\s+", text)
    chunks: list[SOPChunk] = []
    cid = start_id
    for part in parts[1:]:
        sec_lines = part.strip().splitlines()
        if not sec_lines:
            continue
        section = sec_lines[0].strip()
        body = "\n".join(sec_lines[1:]).strip()
        if not body:
            continue
        full_content = f"【{doc_title} - {section}】\n{body}"
        chunks.append(
            SOPChunk(
                chunk_id=cid,
                source=md_path.name,
                doc_title=doc_title,
                section=section,
                content=full_content,
            )
        )
        cid += 1
    return chunks


class SOPVectorStore:
    """基于 CPU BGE + FAISS 的中文 SOP 向量知识库。"""

    def __init__(
        self,
        knowledge_dir: str | Path = "knowledge",
        index_dir: str | Path = "data/faiss_sop",
        model_name: str = "BAAI/bge-small-zh-v1.5",
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        # 强制运行在 CPU，确保 0 MB GPU 显存占用
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.index: faiss.Index | None = None
        self.chunks: list[SOPChunk] = []

    def _compute_corpus_hash(self) -> str:
        """计算知识库所有 Markdown 文件与模型名的内容哈希，文件变动时自动触发重建索引。"""
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        for md_path in sorted(self.knowledge_dir.glob("*.md")):
            h.update(md_path.name.encode("utf-8"))
            h.update(md_path.read_bytes())
        return h.hexdigest()

    def build_and_save(self) -> int:
        chunks: list[SOPChunk] = []
        for md_path in sorted(self.knowledge_dir.glob("*.md")):
            chunks.extend(split_markdown_by_sections(md_path, start_id=len(chunks)))
        if not chunks:
            raise ValueError(f"知识库目录 {self.knowledge_dir} 下未找到任何 Markdown 文档")

        texts = [c.content for c in chunks]
        embeddings = self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_dir / "sop.faiss"))
        (self.index_dir / "chunks.json").write_text(
            json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.index_dir / "manifest.json").write_text(
            json.dumps({"corpus_hash": self._compute_corpus_hash(), "model_name": self.model_name}, indent=2),
            encoding="utf-8",
        )
        self.index = index
        self.chunks = chunks
        return len(chunks)

    def load_or_build(self) -> int:
        idx_file = self.index_dir / "sop.faiss"
        meta_file = self.index_dir / "chunks.json"
        manifest_file = self.index_dir / "manifest.json"
        if idx_file.exists() and meta_file.exists() and manifest_file.exists():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest.get("corpus_hash") == self._compute_corpus_hash():
                self.index = faiss.read_index(str(idx_file))
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                self.chunks = [SOPChunk(**item) for item in raw]
                return len(self.chunks)
        return self.build_and_save()

    def search(self, query: str, top_k: int = 3, min_score: float = 0.45) -> dict[str, Any]:
        """Hybrid 检索：FAISS 语义向量召回 + 领域核心词轻度加权，提升短查询精度且保持超纲拒答。"""
        if self.index is None:
            self.load_or_build()
        assert self.index is not None

        q_clean = query.strip()
        q_vec = self.encoder.encode(
            [BGE_QUERY_PREFIX + q_clean],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        # 先取较多候选做 Hybrid 重排
        k_cand = min(max(top_k * 3, 8), len(self.chunks))
        scores, indices = self.index.search(q_vec, k_cand)

        domain_terms = [
            "安全帽", "no_helmet", "反光", "no_vest", "护目镜", "no_goggle",
            "手套", "no_gloves", "安全靴", "no_boots", "叉车", "forklift",
            "REVIEW", "复核", "升级", "红线", "异常率", "通报", "留存", "台账",
        ]
        matched_q_terms = [t for t in domain_terms if t.lower() in q_clean.lower()]

        hits = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0:
                continue
            c = self.chunks[idx]
            # 若查询和切片同时包含同一领域关键词，给予轻度词法加权 (+0.05/词，上限 +0.10)
            term_hits = sum(1 for t in matched_q_terms if t.lower() in c.content.lower())
            hybrid_score = float(score) + min(0.10, 0.05 * term_hits)
            hits.append(
                {
                    "score": round(hybrid_score, 4),
                    "vector_score": round(float(score), 4),
                    "source": c.source,
                    "doc_title": c.doc_title,
                    "section": c.section,
                    "content": c.content,
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        hits = hits[:top_k]

        # 关键防绕过：拒答门槛严格基于原始向量相似度，词法加权仅用于 Top-K 重排，避免“游戏升级攻略”等通用词绕过拒答
        best_vector_score = max((h["vector_score"] for h in hits), default=0.0)
        matched = best_vector_score >= min_score
        return {
            "query": query,
            "matched": matched,
            "best_score": round(best_vector_score, 4),
            "min_score": min_score,
            "results": hits if matched else [],
            "message": "检索命中相关安全规范" if matched else "知识库中未找到与该问题直接相关的工地安全规范，请拒绝编造回答。",
        }
