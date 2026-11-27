DROP TABLE IF EXISTS gold_daily;

CREATE TABLE gold_daily (
    event_date TEXT NOT NULL,
    product TEXT NOT NULL,
    event_count INTEGER NOT NULL,
    settled_count INTEGER NOT NULL,
    settled_amount_cents INTEGER NOT NULL,
    PRIMARY KEY (event_date, product)
);

INSERT INTO gold_daily
SELECT
    event_date,
    product,
    COUNT(*) AS event_count,
    SUM(CASE WHEN status = 'settled' THEN 1 ELSE 0 END) AS settled_count,
    SUM(CASE WHEN status = 'settled' THEN amount_cents ELSE 0 END)
        AS settled_amount_cents
FROM silver_events
GROUP BY event_date, product;
