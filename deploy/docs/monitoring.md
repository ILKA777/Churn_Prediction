# Мониторинг сервиса прогноза оттока

Сервис пишет одну JSON-строку на запрос и копит счётчики в `GET /metrics`. Если задан `DATABASE_URL`, те же поля уходят в таблицу `request_logs`. Падение базы не останавливает прогноз: `/healthcheck` становится `degraded`, а `log_write_errors` растёт.

Эскиз дашборда: `docs/dashboard.svg`. Три блока, по две метрики. Графики на эскизе показывают состав экрана, числа берутся из сервиса и из SQL ниже.

| Блок | Метрика | Тип графика | Откуда |
|---|---|---|---|
| Инфраструктура | p95 `duration_ms` за последний час | линия | `request_logs`, путь `/v1/predict` |
| Инфраструктура | error rate за 10 минут | число, цвет по порогу | `status_code >= 400` |
| Продукт | запросы `POST /v1/predict` в минуту за сутки | линия | `request_logs` |
| Продукт | доля `high` за неделю на фоне базовых 13.7% | линия и порог | `risk_level` |
| Модель | распределение `churn_probability` за день | гистограмма, 10 корзин | `churn_probability` |
| Модель | доля `high` среди пенсионеров на фоне 24.3% | линия | `senior_citizen`, `risk_level` |

Дополнительная панель модели, без отдельного графика на эскизе: доля `Month-to-month` во входе против 55.1% обучающей выборки и доля экстраполяции (`tenure` вне 0..72, `MonthlyCharges` вне 18.40..118.75, `TotalCharges` вне 0..8684.80). Это вход, а не качество модели. Его смотрят, чтобы отличить плохой релиз от смены потока.

## Запросы для панелей

Задержка и ошибки:

```sql
SELECT date_trunc('minute', created_at) AS minute,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms
FROM request_logs
WHERE path = '/v1/predict'
  AND created_at > now() - interval '1 hour'
GROUP BY 1
ORDER BY 1;

SELECT count(*) FILTER (WHERE status_code >= 400)::float / NULLIF(count(*), 0) AS error_rate
FROM request_logs
WHERE created_at > now() - interval '10 minutes';
```

Продукт и модель:

```sql
SELECT date_trunc('minute', created_at) AS minute, count(*) AS requests
FROM request_logs
WHERE path = '/v1/predict'
  AND created_at > now() - interval '1 day'
GROUP BY 1
ORDER BY 1;

SELECT width_bucket(churn_probability, 0, 1, 10) AS bin, count(*)
FROM request_logs
WHERE path = '/v1/predict'
  AND status_code = 200
  AND created_at > now() - interval '1 day'
GROUP BY 1
ORDER BY 1;

SELECT count(*) FILTER (WHERE senior_citizen = 1 AND risk_level = 'high')::float
       / NULLIF(count(*) FILTER (WHERE senior_citizen = 1), 0) AS senior_high_rate
FROM request_logs
WHERE path = '/v1/predict'
  AND status_code = 200
  AND created_at > now() - interval '1 hour';
```

`GET /metrics` отдаёт те же величины по памяти процесса: `p95_latency_ms`, `error_rate`, `risk_share`, `senior_high_rate`, `contract_month_to_month_share`, `extrapolation_rate` и базовые линии из `model_metadata.json`. Эндпоинт удобен для проверки, история для дашборда лежит в PostgreSQL.

## Алерты

Пороги совпадают со стратегией деплоя. Действие «остановить» не увеличивает долю canary. Действие «откатить» возвращает трафик на предыдущую версию.

| Метрика | Порог | Серьёзность | Действие |
|---|---|---|---|
| error rate | > 5% за 10 минут | Критично | Автоматический откат |
| error rate | > 2% за 10 минут | Важно | Остановить раскатывание, дежурный MLOps разбирает логи |
| p95 latency | > 500 мс за 5 минут | Критично | Автоматический откат |
| p95 latency | > 200 мс за 10 минут | Важно | Остановить раскатывание: нарушен SLA контракта |
| доля `high` | отклонение > 25% от 13.7% за 1 час, n ≥ 200 | Важно | Остановить раскатывание |
| доля `high` у пенсионеров | рост > 20% от 24.3% за 1 час, n ≥ 50 | Важно | Остановить раскатывание, сверить с тестом подгрупп |
| recall при пороге 0.30 | < 0.695 на размеченной неделе | Критично | Откатить и поставить переобучение |
| precision при пороге 0.60 | < 0.671 на размеченной неделе | Критично | Откатить: звонки стали слишком шумными |
| доля Month-to-month | уход больше чем на 10 п.п. от 55.1% за 24 часа | Предупреждение | Не откатывать. Проверить источник данных и решить, нужно ли переобучение |
| доля экстраполяции | > 1% прогнозов за 1 час | Важно | Остановить раскатывание. Контракт пускает `tenure` до 100, модель видела только 0..72 |
| log_write_errors | рост при живом `/v1/predict` | Предупреждение | Чинить базу логов. Прогноз не отключать |

## Как мониторинг возвращается к обучению

Раз в неделю из `request_logs` собирают профили, к которым уже известен фактический уход. Если сработал недельный порог recall или precision либо суточный сдвиг доли Month-to-month, эта выборка добавляется к обучению, заново запускается `scripts/train_model.py`, и новая версия проходит тот же маршрут shadow → canary. Слабые места из тестов остаются на дашборде отдельно: Two year почти не попадает в зону действия при пороге 0.30, пенсионерам чаще достаётся `high`. Пока эти разрывы не сузились, новая модель не считается лучше текущей, даже если общий ROC-AUC держится около 0.845.
