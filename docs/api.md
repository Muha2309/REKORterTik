# API

Адрес по умолчанию: `http://localhost:8000`. Полные схемы и пробные запросы: `/docs`, машиночитаемое описание: `/openapi.json`.

Ошибки приходят как `{"detail": "текст"}`: 400 для понятных ошибок, 403 для чужого сайта, 404 если объекта нет, 422 для неверных полей.

## Пример: от файла до клипа

```bash
API=http://localhost:8000/api

# 1. Загрузить файл, id вернётся в added[0].id
curl -F files=@video.mp4 $API/videos/upload

# 2. Обработать с настройками по умолчанию
curl -X POST $API/videos/VIDEO_ID/process -H 'Content-Type: application/json' -d '{}'

# 3. Следить за прогрессом и получить моменты
curl $API/videos/VIDEO_ID

# 4. Отрендерить момент
curl -X POST $API/candidates/MOMENT_ID/render -H 'Content-Type: application/json' \
  -d '{"options": {"hook": "Главная ошибка в начале"}, "outputs": [{"height": 1920, "fps": 30, "crf": 20}]}'

# 5. Скачать, когда status станет done
curl -o clip.mp4 "$API/clips/CLIP_ID/file?download=true"
```

## Система

| Запрос | Что делает |
|---|---|
| `GET /api/health` | работает ли сервер и сколько воркеров живо |
| `GET /api/system` | FFmpeg, OCR, GPU, диск, доступные провайдеры ИИ |
| `GET /api/metrics` | метрики в формате Prometheus |
| `GET /api/options` | шрифты, музыка, безопасные зоны |
| `GET /api/settings`, `PUT /api/settings` | настройки обработки по умолчанию |
| `POST /api/music` | добавить файл музыки, поле `file` |

## Ролики

| Запрос | Что делает |
|---|---|
| `GET /api/videos` | список с прогрессом |
| `POST /api/videos/upload` | загрузить файлы, поле `files`, можно несколько |
| `POST /api/videos/local` | `{"path": "/media/videos"}`: файл или папка |
| `POST /api/videos/youtube` | `{"url": "https://youtu.be/..."}` |
| `GET /api/videos/{id}` | транскрипция, события, моменты |
| `POST /api/videos/{id}/process` | `{"settings": {...}}`, без `settings` берутся сохранённые |
| `POST /api/videos/{id}/hide` | убрать из списка, файлы остаются |
| `GET /api/videos/{id}/windows` | окна видеочата |
| `PUT /api/videos/{id}/windows` | `{"windows": {"own": {"x":0.5,"y":0.1,"w":0.4,"h":0.6}, "guest": {...}}}`, `null` ищет автоматически |
| `GET /api/videos/{id}/media` | видео для плеера, поддерживает Range |
| `GET /api/videos/{id}/frame?t=12.5` | кадр JPEG |

## Моменты и монтаж

| Запрос | Что делает |
|---|---|
| `PATCH /api/candidates/{id}` | `{"start_time": 10, "end_time": 35}`: новые границы и пересчёт оценок |
| `POST /api/candidates/{id}/plan` | план монтажа и его проверка без рендера |
| `POST /api/candidates/{id}/render` | рендер; `outputs` принимает до 6 форматов, `"preview": true` собирает быстрый черновик |

Поля момента: `start_time`, `end_time`, `duration`, `transcript`, `hook_score`, `curiosity_score`, `emotion_score`, `story_score`, `visual_score`, `pacing_score`, `total_score`, `reason`, `recommended_format`, `suggested_title`, `suggested_caption`, `cover_text`, `risk_flags`, `source_quotes`, `hooks`. Оценки от 0 до 100.

## Экспорт и задачи

| Запрос | Что делает |
|---|---|
| `GET /api/clips?video_id=...` | клипы и результаты проверки качества |
| `GET /api/clips/{id}` | один клип |
| `GET /api/clips/{id}/file?download=true` | файл клипа |
| `GET /api/report?fmt=csv` | отчёт: `json` или `csv` |
| `GET /api/jobs` | последние 200 задач |
| `POST /api/jobs/{id}/pause` | пауза; ещё есть `resume` и `cancel` |
