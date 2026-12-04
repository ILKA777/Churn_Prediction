# Slim-образ. Зависимости ставятся до кода, чтобы пересборка сервиса
# не повторяла pip install, пока не изменился requirements.txt.
# Python 3.12, а не 3.11: numpy 2.5.5, с которым обучена модель, требует 3.12+.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Данные и обучение идут до кода API: правка эндпоинта не переобучает модель.
# Обучение внутри образа фиксирует ту же версию scikit-learn, что и прогноз.
COPY scripts ./scripts
COPY data ./data
RUN python scripts/train_model.py \
    && rm -rf data scripts

COPY app ./app

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
