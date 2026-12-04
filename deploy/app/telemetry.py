"""Структурированные логи, счётчики и запись запросов в PostgreSQL."""

import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import Counter, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger("churn-service")


class ServiceMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.total_latency_ms = 0.0
        self.predict_requests = 0
        self.extrapolations = 0
        self.log_write_errors = 0
        self.by_risk: Counter[str] = Counter()
        self.by_contract: Counter[str] = Counter()
        self.senior_total = 0
        self.senior_high = 0
        self.latencies: deque[float] = deque(maxlen=500)

    def record_http(self, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_latency_ms += duration_ms
            self.latencies.append(duration_ms)
            if status_code >= 400:
                self.total_errors += 1

    def record_prediction(self, prediction: dict) -> None:
        with self._lock:
            self.predict_requests += 1
            self.by_risk[prediction["risk_level"]] += 1
            self.by_contract[prediction["contract"]] += 1
            if prediction["extrapolation"]:
                self.extrapolations += 1
            if prediction["senior_citizen"] == 1:
                self.senior_total += 1
                if prediction["risk_level"] == "high":
                    self.senior_high += 1

    def mark_log_error(self) -> None:
        with self._lock:
            self.log_write_errors += 1

    def snapshot(self, baseline: dict | None = None) -> dict:
        baseline = baseline or {}
        with self._lock:
            total = self.total_requests
            predict_n = self.predict_requests
            latencies = sorted(self.latencies)
            if latencies:
                index = min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))
                p95 = latencies[index]
            else:
                p95 = 0.0
            risk_share = {
                level: (self.by_risk[level] / predict_n if predict_n else 0.0)
                for level in ("low", "medium", "high")
            }
            month_share = (
                self.by_contract["Month-to-month"] / predict_n if predict_n else None
            )
            senior_rate = (
                self.senior_high / self.senior_total if self.senior_total else None
            )
            return {
                "total_requests": total,
                "total_errors": self.total_errors,
                "error_rate": round(self.total_errors / total, 4) if total else 0.0,
                "avg_latency_ms": round(self.total_latency_ms / total, 2) if total else 0.0,
                "p95_latency_ms": round(p95, 2),
                "predict_requests": predict_n,
                "extrapolation_rate": round(self.extrapolations / predict_n, 4) if predict_n else 0.0,
                "log_write_errors": self.log_write_errors,
                "risk_share": {key: round(value, 4) for key, value in risk_share.items()},
                "senior_high_rate": None if senior_rate is None else round(senior_rate, 4),
                "contract_month_to_month_share": None if month_share is None else round(month_share, 4),
                "baseline_contract_month_to_month_share": _baseline_share(
                    baseline, "Contract", "Month-to-month"
                ),
                "baseline_senior_high_rate": baseline.get("baseline_senior_high_rate"),
                "baseline_high_share": (baseline.get("holdout_metrics") or {}).get("share_high"),
            }


def _baseline_share(baseline: dict, feature: str, value: str) -> float | None:
    shares = (baseline.get("baseline_input_shares") or {}).get(feature) or {}
    raw = shares.get(value)
    return None if raw is None else round(float(raw), 4)


metrics = ServiceMetrics()


class LogStore:
    """Пишет логи в PostgreSQL в фоне. Если базы нет, сервис всё равно отвечает."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = False

    @property
    def mode(self) -> str:
        if not os.getenv("DATABASE_URL"):
            return "disabled"
        return "up" if self._ready else "down"

    def start(self) -> None:
        if not os.getenv("DATABASE_URL") or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="request-log", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=2)

    def enqueue(self, row: dict) -> None:
        if not os.getenv("DATABASE_URL"):
            return
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            metrics.mark_log_error()

    def _run(self) -> None:
        import psycopg

        conn = None
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                if conn is None or conn.closed:
                    conn = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3)
                    conn.autocommit = True
                    self._ready = True
                with conn.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO request_logs (
                            request_id, method, path, status_code, duration_ms,
                            model_version, customer_id, churn_probability, risk_level,
                            contract, internet_service, senior_citizen, payment_method,
                            extrapolation, error_detail
                        ) VALUES (
                            %(request_id)s, %(method)s, %(path)s, %(status_code)s, %(duration_ms)s,
                            %(model_version)s, %(customer_id)s, %(churn_probability)s, %(risk_level)s,
                            %(contract)s, %(internet_service)s, %(senior_citizen)s, %(payment_method)s,
                            %(extrapolation)s, %(error_detail)s
                        )
                        """,
                        item,
                    )
            except Exception:
                self._ready = False
                if conn is not None:
                    conn.close()
                    conn = None
                metrics.mark_log_error()
                logger.exception("не удалось записать лог запроса")


log_store = LogStore()


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started) * 1000
            metrics.record_http(500, duration_ms)
            _emit_log(request, 500, duration_ms, request_id, "unhandled exception")
            raise
        duration_ms = (time.perf_counter() - started) * 1000
        metrics.record_http(response.status_code, duration_ms)
        response.headers["X-Request-Id"] = request_id
        _emit_log(request, response.status_code, duration_ms, request_id, None)
        return response


def _emit_log(request: Request, status_code: int, duration_ms: float, request_id: str, error: str | None) -> None:
    prediction = getattr(request.state, "prediction", None) or {}
    entry = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": status_code,
        "duration_ms": round(duration_ms, 2),
        "model_version": prediction.get("model_version"),
        "risk_level": prediction.get("risk_level"),
    }
    logger.info(json.dumps(entry, ensure_ascii=False))
    log_store.enqueue(
        {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": status_code,
            "duration_ms": round(duration_ms, 2),
            "model_version": prediction.get("model_version"),
            "customer_id": prediction.get("customer_id"),
            "churn_probability": prediction.get("churn_probability"),
            "risk_level": prediction.get("risk_level"),
            "contract": prediction.get("contract"),
            "internet_service": prediction.get("internet_service"),
            "senior_citizen": prediction.get("senior_citizen"),
            "payment_method": prediction.get("payment_method"),
            "extrapolation": prediction.get("extrapolation"),
            "error_detail": error,
        }
    )


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
