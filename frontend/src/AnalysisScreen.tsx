import { useEffect, useMemo, useRef, useState } from 'react'
import { get, patch, type Moment, type VideoDetail } from './api'
import { Badge, Num, RISK, time, usePoll } from './ui'

const EVENTS: Record<string, string> = {
  energy_peak: 'Всплеск энергии', laughter: 'Похоже на смех', applause: 'Похоже на аплодисменты', abrupt_stop: 'Резкая остановка',
  speaker_change: 'Смена спикера', scene_cut: 'Склейка', noise: 'Шум',
}
const SCORES = [['hook_score', 'Хук'], ['curiosity_score', 'Любопытство'], ['emotion_score', 'Эмоции'], ['story_score', 'История'],
  ['visual_score', 'Картинка'], ['pacing_score', 'Темп']] as const

export function AnalysisScreen({ videoId, momentId, select, edit, act }: {
  videoId: string; momentId: string | null; select: (id: string) => void; edit: (id: string) => void
  act: (p: Promise<unknown>) => Promise<unknown>
}) {
  const [data, refresh, error] = usePoll(() => get<VideoDetail>(`/api/videos/${videoId}`), 3000)
  const player = useRef<HTMLVideoElement>(null)
  const stopAt = useRef<number | null>(null)
  const [now, setNow] = useState(0)
  const moments = data?.moments ?? []
  const moment = moments.find(m => m.id === momentId) ?? moments[0]
  const duration = data?.media?.duration ?? 1
  const events = useMemo(() => (data?.events ?? []).filter(e => EVENTS[e.kind]), [data?.events])

  const seek = (t: number, until: number | null = null) => {
    if (!player.current) return
    stopAt.current = until
    player.current.currentTime = t
    if (until !== null) void player.current.play()
  }
  const tick = () => {
    const v = player.current
    if (!v) return
    setNow(v.currentTime)
    if (stopAt.current !== null && v.currentTime >= stopAt.current) { v.pause(); stopAt.current = null }
  }

  if (!data) return <p className="empty">{error ?? 'Загружаю анализ…'}</p>
  return <div className="analysis">
    <section>
      <video ref={player} src={`/api/videos/${videoId}/media`} controls preload="metadata" onTimeUpdate={tick} />
      <div className="timeline" onClick={e => {
        const box = e.currentTarget.getBoundingClientRect()
        seek((e.clientX - box.left) / box.width * duration)
      }}>
        {moments.map(m => <button key={m.id} className="span" data-active={m.id === moment?.id} aria-label={`Момент ${time(m.start_time)}, оценка ${Math.round(m.total_score)}`}
          style={{ left: `${m.start_time / duration * 100}%`, width: `${m.duration / duration * 100}%`, opacity: 0.45 + m.total_score / 180 }}
          onClick={e => { e.stopPropagation(); select(m.id); seek(m.start_time) }} />)}
        {events.map((e, i) => <i key={i} data-kind={e.kind} title={`${EVENTS[e.kind]}, ${time(e.start)}`} style={{ left: `${e.start / duration * 100}%` }} />)}
        <b style={{ left: `${now / duration * 100}%` }} />
      </div>
      <p className="legend">{Object.entries(EVENTS).filter(([k]) => events.some(e => e.kind === k)).map(([k, v]) => <span key={k} data-kind={k}>{v}</span>)}</p>
      <h2>Транскрипция</h2>
      {!data.transcript?.segments.length && <p className="empty">Речь не найдена.</p>}
      <div className="transcript">
        {data.transcript?.segments.map((s, i) => <button key={i} data-now={now >= s.start && now < s.end}
          data-in={moment && s.end > moment.start_time && s.start < moment.end_time} onClick={() => seek(s.start)}>
          <time>{time(s.start)}</time>{s.speaker && s.speaker !== data.transcript!.segments[i - 1]?.speaker && <b>{s.speaker.replace('S', 'Спикер ')}</b>} {s.text}
        </button>)}
      </div>
    </section>
    <section>
      <div className="heading"><h2>Моменты</h2>{data.status !== 'done' && <Badge status={data.status} />}</div>
      {moments.some(m => m.provisional) && <p className="muted">Предварительный список. Обработка ещё идёт, порядок изменится.</p>}
      {moments.length === 0 && <p className="empty">Моментов пока нет.</p>}
      <ol className="moments">
        {moments.map(m => <li key={m.id} data-active={m.id === moment?.id}>
          <button className="moment" onClick={() => { select(m.id); seek(m.start_time) }}>
            <strong>{Math.round(m.total_score)}</strong>
            <span>{m.suggested_title}<small>{time(m.start_time)}–{time(m.end_time)}, {m.duration.toFixed(0)} с{m.edited && ', изменён вами'}</small></span>
          </button>
          {m.id === moment?.id && <Details m={m} now={() => player.current?.currentTime ?? 0} max={duration} play={() => seek(m.start_time, m.end_time)}
            edit={() => edit(m.id)} save={(start_time, end_time) => act(patch(`/api/candidates/${m.id}`, { start_time, end_time }).then(refresh))} />}
        </li>)}
      </ol>
    </section>
  </div>
}

function Details({ m, now, max, play, edit, save }: {
  m: Moment; now: () => number; max: number; play: () => void; edit: () => void; save: (a: number, b: number) => void
}) {
  const [start, setStart] = useState(m.start_time)
  const [end, setEnd] = useState(m.end_time)
  useEffect(() => { setStart(m.start_time); setEnd(m.end_time) }, [m.start_time, m.end_time])
  const round = (n: number) => Math.round(n * 100) / 100
  const changed = start !== m.start_time || end !== m.end_time
  return <div className="details">
    <p>{m.reason}.</p>
    <dl className="scores">{SCORES.map(([key, label]) => <div key={key}><dt>{label}</dt><dd>
      <i style={{ width: `${m[key]}%` }} /><span>{Math.round(m[key])}</span></dd></div>)}</dl>
    {m.risk_flags.length > 0 && <p className="risks">{m.risk_flags.map(r => <span key={r}>{RISK[r] ?? r}</span>)}</p>}
    <p className="muted">Советую формат {m.recommended_format}.</p>
    <div className="pair">
      <div><Num label="Начало, с" value={start} min={0} max={max} step={0.1} onChange={setStart} />
        <button className="link" onClick={() => setStart(round(now()))}>взять с плеера</button></div>
      <div><Num label="Конец, с" value={end} min={0} max={max} step={0.1} onChange={setEnd} />
        <button className="link" onClick={() => setEnd(round(now()))}>взять с плеера</button></div>
    </div>
    <div className="row">
      <button onClick={play}>Проиграть</button>
      {changed && <button disabled={end - start < 1} onClick={() => save(start, end)}>Сохранить границы</button>}
      <button className="primary" disabled={m.provisional || changed} onClick={edit}>К монтажу</button>
    </div>
  </div>
}
