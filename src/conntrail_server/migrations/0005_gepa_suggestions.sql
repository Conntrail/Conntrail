CREATE TABLE gepa_suggestions (
    suggestion_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    target_name TEXT NOT NULL,
    baseline_prompt TEXT NOT NULL,
    suggested_prompt TEXT NOT NULL,
    diff TEXT NOT NULL,
    status TEXT NOT NULL,
    rationale TEXT NOT NULL,
    metrics TEXT NOT NULL,
    constraints TEXT NOT NULL,
    holdout TEXT NOT NULL,
    gate TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX idx_gepa_suggestions_run_id ON gepa_suggestions(run_id);
