-- Gold layer, part 2: BM25 keyword search via ParadeDB (pg_search), as a
-- second keyword backend alongside the existing tsvector/ts_rank_cd one
-- (see migrations/0003_gold.sql), so the eval can compare them (modes
-- bm25/hybrid_bm25 alongside keyword/hybrid).
--
-- Tokenizer is unicode_words - written explicitly, even though it is
-- currently the default, so a future ParadeDB default change can't
-- silently alter this index's behaviour. Verified directly against
-- paradedb/paradedb:0.26.4-pg16 before picking it: unicode_words keeps
-- underscore-joined identifiers like validate_by_name and create_model as
-- one atomic token (unlike Postgres's tsvector, which splits on
-- underscore under every config), so BM25's own rare-term weighting
-- applies to identifiers directly - no phrase-adjacency workaround
-- needed, unlike the tsvector keyword mode. No stemmer: stemmer=english
-- would collapse validate/validation/validator to one root, the same
-- problem that ruled out 'english' for the tsvector column in
-- migrations/0003_gold.sql.
CREATE EXTENSION IF NOT EXISTS pg_search;

-- The cast needs its own parens beyond the column-list parens - a plain
-- (raw_text::pdb.unicode_words) is a syntax error, verified directly
-- against the live image before writing this.
CREATE INDEX chunks_bm25_idx ON chunks USING paradedb ((raw_text::pdb.unicode_words));
