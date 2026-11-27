DROP VIEW IF EXISTS bronze_checked;
DROP TABLE IF EXISTS silver_events;
DROP TABLE IF EXISTS silver_quarantine;

CREATE TEMP VIEW bronze_checked AS
WITH ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY event_id
            ORDER BY source_record_id
        ) AS business_key_rank
    FROM bronze_events
),
checked AS (
    SELECT
        *,
        CASE
            WHEN event_id IS NULL OR TRIM(event_id) = '' THEN 'missing_event_id'
            WHEN event_date IS NULL OR DATE(event_date) IS NULL THEN 'invalid_event_date'
            WHEN event_ts IS NULL OR JULIANDAY(event_ts) IS NULL THEN 'invalid_event_timestamp'
            WHEN ingested_at IS NULL OR JULIANDAY(ingested_at) IS NULL THEN 'invalid_ingestion_timestamp'
            WHEN JULIANDAY(ingested_at) < JULIANDAY(event_ts) THEN 'ingested_before_event'
            WHEN amount_cents IS NULL
                OR TYPEOF(amount_cents) NOT IN ('integer', 'real')
                OR amount_cents < 0 THEN 'invalid_amount'
            WHEN status IS NULL
                OR status NOT IN ('settled', 'declined', 'pending') THEN 'invalid_status'
            WHEN product IS NULL
                OR product NOT IN ('card', 'transfer', 'invoice') THEN 'invalid_product'
            WHEN business_key_rank > 1 THEN 'duplicate_business_key'
            ELSE NULL
        END AS rejection_reason
    FROM ranked
)
SELECT * FROM checked;

CREATE TABLE silver_events (
    source_record_id TEXT NOT NULL UNIQUE,
    event_id TEXT NOT NULL UNIQUE,
    event_date TEXT NOT NULL,
    event_ts TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
    status TEXT NOT NULL CHECK (status IN ('settled', 'declined', 'pending')),
    product TEXT NOT NULL CHECK (product IN ('card', 'transfer', 'invoice'))
);

CREATE TABLE silver_quarantine (
    source_record_id TEXT NOT NULL PRIMARY KEY,
    event_id TEXT,
    rejection_reason TEXT NOT NULL
);

INSERT INTO silver_events (
    source_record_id, event_id, event_date, event_ts, ingested_at,
    amount_cents, status, product
)
SELECT
    source_record_id, event_id, event_date, event_ts, ingested_at,
    amount_cents, status, product
FROM bronze_checked
WHERE rejection_reason IS NULL;

INSERT INTO silver_quarantine (source_record_id, event_id, rejection_reason)
SELECT source_record_id, event_id, rejection_reason
FROM bronze_checked
WHERE rejection_reason IS NOT NULL;

DROP VIEW bronze_checked;
