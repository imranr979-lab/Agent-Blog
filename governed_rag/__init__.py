"""Governed retrieval for the blog workflow: the design from the repo's essays, as tested code.

What is implemented (in-memory, no external services):
  * tenant + group ACL filter applied BEFORE ranking (unauthorised text is never scored or returned)
  * quarantine at ingest: documents that look like prompt injection are not indexed
  * content-hash versioning: re-ingesting a changed document replaces the old chunks
What is NOT implemented here: embeddings/vector search and Postgres storage. `schema.sql` is the pgvector +
row-level-security target design (a template, never executed); the retrieval contract in this module is what it must satisfy.
"""
from .index import GovernedIndex, SearchHit, load_kb_dir  # noqa: F401
