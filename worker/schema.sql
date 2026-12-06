-- Tables for the shelf database (D1 / SQLite).
-- Safe to run more than once: IF NOT EXISTS skips tables that already exist.

-- One row per product on the shelf.
CREATE TABLE IF NOT EXISTS products (
  id          TEXT PRIMARY KEY,           -- e.g. "p-ricemilk"; the app makes it
  brand       TEXT NOT NULL DEFAULT '',
  name        TEXT NOT NULL,
  type        TEXT NOT NULL DEFAULT '',   -- Toner, Serum, ...
  date        TEXT NOT NULL DEFAULT '',   -- date added, "YYYY-MM-DD"
  note        TEXT NOT NULL DEFAULT '',
  ingredients TEXT NOT NULL DEFAULT '[]', -- JSON array, in printed order
  sources     TEXT NOT NULL DEFAULT '[]', -- JSON array of https links
  src_note    TEXT NOT NULL DEFAULT '',
  updated_at  INTEGER NOT NULL            -- when it last changed (ms since 1970)
);

-- Ingredients the AI explained that are not in the built-in dictionary.
CREATE TABLE IF NOT EXISTS custom_ingredients (
  key        TEXT PRIMARY KEY,            -- normalized ingredient name
  inci       TEXT NOT NULL,
  cat        TEXT NOT NULL,
  func       TEXT NOT NULL DEFAULT '',
  caution    TEXT NOT NULL DEFAULT '',
  updated_at INTEGER NOT NULL
);
