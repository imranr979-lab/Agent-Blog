-- TEMPLATE, never executed by this repo's tests. Target design for the governed retrieval contract in index.py:
-- tenant isolation + group ACL enforced by the DATABASE (row-level security), so an application bug cannot leak rows.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE kb_chunks (
  id          text PRIMARY KEY,
  tenant_id   text NOT NULL,
  doc_id      text NOT NULL,
  doc_version text NOT NULL,
  groups      text[] NOT NULL,
  title       text,
  body        text NOT NULL,
  embedding   vector(1024),
  quarantined boolean NOT NULL DEFAULT false
);
CREATE INDEX kb_chunks_hnsw ON kb_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX kb_chunks_tenant ON kb_chunks (tenant_id);
CREATE INDEX kb_chunks_groups ON kb_chunks USING gin (groups);

ALTER TABLE kb_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE kb_chunks FORCE ROW LEVEL SECURITY;          -- applies to the table owner too

-- The app sets these per request:  SET LOCAL app.tenant = 'acme'; SET LOCAL app.groups = 'finance,all';
CREATE POLICY tenant_acl ON kb_chunks FOR SELECT
  USING (
    tenant_id = current_setting('app.tenant', true)
    AND NOT quarantined
    AND groups && string_to_array(current_setting('app.groups', true), ',')
  );

-- The application connects with a role that has SELECT only (no BYPASSRLS, not the owner):
-- CREATE ROLE blog_app LOGIN; GRANT SELECT ON kb_chunks TO blog_app;
-- Ingestion uses a separate role with INSERT/UPDATE and its own policy.
