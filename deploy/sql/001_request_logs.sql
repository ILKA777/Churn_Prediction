-- Учебная база логов сервиса оттока. Пароль задаётся в docker-compose и не для продакшена.

CREATE TABLE IF NOT EXISTS request_logs (
    id                BIGSERIAL PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id        TEXT,
    method            TEXT NOT NULL,
    path              TEXT NOT NULL,
    status_code       INTEGER NOT NULL,
    duration_ms       DOUBLE PRECISION NOT NULL,
    model_version     TEXT,
    customer_id       TEXT,
    churn_probability DOUBLE PRECISION,
    risk_level        TEXT,
    contract          TEXT,
    internet_service  TEXT,
    senior_citizen    SMALLINT,
    payment_method    TEXT,
    extrapolation     BOOLEAN,
    error_detail      TEXT
);

CREATE INDEX IF NOT EXISTS request_logs_created_at_idx ON request_logs (created_at);
CREATE INDEX IF NOT EXISTS request_logs_model_version_idx ON request_logs (model_version);
CREATE INDEX IF NOT EXISTS request_logs_risk_level_idx ON request_logs (risk_level);
