ALTER TABLE gepa_suggestions ADD COLUMN schema_version TEXT NOT NULL DEFAULT '1';
ALTER TABLE gepa_suggestions ADD COLUMN manifest TEXT NOT NULL DEFAULT '{}';
