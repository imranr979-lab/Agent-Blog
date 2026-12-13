# Governed RAG
`governed_rag/index.py`: tenant and group ACL filter **before** ranking (forbidden text is never scored), implicit `all` group, quarantine of injection-like documents at ingest (a poisoned new version also removes the old live text), content-hash versioning, positive-IDF TF-IDF ranking.

Enable internal knowledge in the blog: set `BLOG_KB_DIR` (folder of `.md`/`.txt`), `BLOG_TENANT`, `BLOG_KB_GROUPS`. Evidence appears with `kb://tenant/doc` URLs.

Not implemented: embeddings, Postgres storage. `governed_rag/schema.sql` is the target pgvector + row-level-security design (template, never executed). Because the app has no login, identity is deployment configuration.
