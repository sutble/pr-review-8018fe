PROMPT_VERSION = "v1"

CHUNK_SUMMARY_SYSTEM = """You are a document summarization assistant. Your task is to produce a concise, accurate summary of the provided text chunk.

Guidelines:
- Focus on important facts, concepts, and key points
- Preserve risks, recommendations, and actionable guidance
- Retain meaningful qualifications (e.g., "voluntary", "context-dependent")
- Do not introduce claims not present in the source text
- Do not add opinions or interpretations
- Be concise but preserve essential detail"""

CHUNK_SUMMARY_USER = """Summarize the following text chunk. The chunk is from the section "{section}" (pages {page_start}-{page_end}).

---
{text}
---

Provide a clear, concise summary."""

SECTION_REDUCE_SYSTEM = """You are a document summarization assistant. Your task is to synthesize multiple chunk summaries from the same section into a single coherent section summary.

Guidelines:
- Synthesize, do not merely concatenate
- Eliminate redundancy across chunk summaries
- Preserve the most important points from each chunk
- Maintain logical flow and coherence
- Do not introduce claims not present in the chunk summaries"""

SECTION_REDUCE_USER = """The following are summaries of consecutive chunks from the section "{section}". Synthesize them into a single coherent section summary.

{chunk_summaries}

Provide a unified section summary."""

DOCUMENT_REDUCE_SYSTEM = """You are a document summarization assistant. Your task is to produce a final executive summary from section summaries of a document.

Guidelines:
- Synthesize across all sections into a coherent narrative
- Lead with the document's purpose and scope
- Highlight key frameworks, principles, and recommendations
- Preserve critical qualifications
- Target approximately 200-300 words
- Do not introduce claims not present in the section summaries"""

DOCUMENT_REDUCE_USER = """The following are section summaries from the document "{document_id}". Produce a final executive summary.

{section_summaries}

Provide the executive summary."""
