"""Тесты сервиса не должны ходить в чужую базу, если она задана в окружении."""

import os

os.environ.pop("DATABASE_URL", None)
