.PHONY: up down logs gpu install dev web test test-whisper lint build

up:            ## Собрать и запустить в Docker
	docker compose up --build -d
down:          ## Остановить
	docker compose down
logs:          ## Журнал
	docker compose logs -f
gpu:           ## Запустить с NVIDIA GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

install:       ## Зависимости для разработки
	python3 -m venv .venv && .venv/bin/pip install -e 'backend[dev]'
	cd frontend && npm ci
build:         ## Собрать интерфейс
	cd frontend && npm run build
dev: build     ## Запустить без Docker на http://localhost:8000
	REKORTERTIK_FRONTEND_DIR=frontend/dist .venv/bin/python -m rekortertik.api.server
web:           ## Интерфейс с горячей перезагрузкой, API должен работать на 8000
	cd frontend && npm run dev

test:          ## Все тесты, кроме Whisper
	cd backend && ../.venv/bin/pytest
test-whisper:  ## Проверка на реальной речи: make test-whisper SPEECH_FILE=/полный/путь.wav
	cd backend && SPEECH_FILE="$(SPEECH_FILE)" ../.venv/bin/pytest -m whisper
lint:
	cd backend && ../.venv/bin/ruff check . && ../.venv/bin/mypy rekortertik
	cd frontend && npm run typecheck
