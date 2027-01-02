import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import type { Job, Review } from './api'

export const STATUS: Record<string, string> = {
  new: 'Не обработан', queued: 'В очереди', running: 'В работе', paused: 'На паузе', done: 'Готово', failed: 'Ошибка',
  cancelled: 'Отменено',
}
export const STAGE: Record<string, string> = {
  download: 'Загрузка', probe: 'Свойства', audio: 'Звук', transcribe: 'Речь', visual: 'Картинка', select: 'Отбор',
  preview: 'Копия для просмотра', render: 'Рендер', viewers: 'ИИ-зрители',
}
export const CONTENT: Record<string, string> = {
  informational: 'Информационный', educational: 'Образовательный', motivational: 'Мотивационный', dramatic: 'Драматический',
  controversial: 'Спорный', diy: 'Сделай сам', entertainment: 'Развлекательный', business: 'Бизнес',
}
export const PLATFORM: Record<string, string> = { tiktok: 'TikTok', reels: 'Reels', shorts: 'Shorts', youtube: 'YouTube' }
export const LAYOUT: Record<string, string> = {
  auto: 'Авто', face: 'Лицо крупно', center: 'По центру', fit_blur: 'Весь кадр на размытом фоне', split: 'Экран сверху, лицо снизу',
  chat: 'Видеочат: собеседник сверху, вы снизу',
}
export const BLUR: Record<string, string> = { window: 'Всё окно собеседника', face: 'Только лицо', off: 'Не размывать' }
export const RISK: Record<string, string> = {
  no_speech: 'Нет речи', incomplete_thought: 'Мысль не завершена', low_transcript_confidence: 'Речь распознана неуверенно',
  noisy_audio: 'Шумный звук', shorter_than_requested: 'Короче заданного', medical_claim: 'Медицинская тема',
  financial_claim: 'Финансовая тема', violence: 'Насилие', profanity: 'Брань',
}

export const time = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`

/** Опрашивает API, пока экран открыт. Устаревшие ответы отбрасываются. */
export function usePoll<T>(load: () => Promise<T>, ms: number, key = ''): [T | null, () => void, string | null] {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fn = useRef(load)
  fn.current = load
  const run = useRef(0)
  const refresh = useCallback(() => {
    const id = ++run.current
    fn.current().then(
      d => { if (id === run.current) { setData(d); setError(null) } },
      e => { if (id === run.current) setError((e as Error).message) },
    )
  }, [])
  useEffect(() => {
    setData(null)
    refresh()
    const timer = setInterval(refresh, ms)
    return () => { clearInterval(timer); run.current++ }
  }, [key, ms, refresh])
  return [data, refresh, error]
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>
}

export function Select({ value, options, onChange, label, hint }: {
  value: string; options: Record<string, string>; onChange: (v: string) => void; label: string; hint?: string
}) {
  return <Field label={label} hint={hint}>
    <select value={value} onChange={e => onChange(e.target.value)}>
      {Object.entries(options).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
    </select>
  </Field>
}

/** Число применяется после ввода, чтобы можно было спокойно стереть и набрать значение заново. */
export function Num({ value, onChange, label, min, max, step = 1, hint }: {
  value: number; onChange: (v: number) => void; label: string; min: number; max: number; step?: number; hint?: string
}) {
  const [text, setText] = useState(String(value))
  useEffect(() => setText(String(value)), [value])
  const commit = () => {
    const n = Number(text.replace(',', '.'))
    const next = text.trim() === '' || Number.isNaN(n) ? value : Math.min(max, Math.max(min, n))
    setText(String(next))
    if (next !== value) onChange(next)
  }
  return <Field label={label} hint={hint}>
    <input type="number" value={text} min={min} max={max} step={step} onChange={e => setText(e.target.value)} onBlur={commit}
      onKeyDown={e => e.key === 'Enter' && commit()} />
  </Field>
}

export function Check({ value, onChange, label }: { value: boolean; onChange: (v: boolean) => void; label: string }) {
  return <label className="check"><input type="checkbox" checked={value} onChange={e => onChange(e.target.checked)} />{label}</label>
}

export function Bar({ value, label }: { value: number; label: string }) {
  return <div className="bar" role="progressbar" aria-label={label} aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
    <i style={{ width: `${value * 100}%` }} />
  </div>
}

export function Stages({ job }: { job: Job }) {
  return <ol className="stages">
    {job.stages.map(s => <li key={s.name} data-state={s.progress >= 1 ? 'done' : s.progress > 0 ? 'now' : 'wait'}>
      <span>{STAGE[s.name] ?? s.name}</span><b>{s.progress >= 1 ? `${s.seconds} с` : `${Math.round(s.progress * 100)}%`}</b>
      <Bar value={s.progress} label={STAGE[s.name] ?? s.name} />
    </li>)}
  </ol>
}

export function Viewers({ review }: { review: Review }) {
  return <div className="review">
    <b>ИИ-зрители</b>
    <p className="muted">{review.left_early ? `Ушли бы раньше конца: ${review.left_early} из ${review.viewers}${review.leave_at !== null ? `, обычно около ${time(review.leave_at)}` : ''}.`
      : `Все ${review.viewers} досмотрели бы до конца.`} Это мнение модели, а не прогноз просмотров.</p>
    {review.issues.length === 0 ? <p>Подтверждённых замечаний нет.</p> : <ul>{review.issues.map((i, n) => <li key={n}>
      {i.sec !== null && `${time(i.sec)}, `}{i.proof}: {i.problem.replace(/[.\s]+$/, '')}.{i.fix && ` Что сделать: ${i.fix.replace(/[.\s]+$/, '')}.`} {i.votes > 1 && <b>Сказали {i.votes}.</b>}</li>)}</ul>}
  </div>
}

export function Badge({ status }: { status: string }) {
  return <span className="badge" data-status={status}>{STATUS[status] ?? status}</span>
}
