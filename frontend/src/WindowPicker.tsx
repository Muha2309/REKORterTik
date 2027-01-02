import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { get, put, type Area, type ChatWindows } from './api'

const NAMES = { own: 'Вы', guest: 'Собеседник' } as const
type Side = keyof typeof NAMES
const clamp = (v: number) => Math.min(1, Math.max(0, v))
const round = (v: number) => Math.round(v * 10000) / 10000

/** Окна видеочата обводятся мышью прямо на кадре записи. */
export function WindowPicker({ videoId, t, act, saved }: {
  videoId: string; t: number; act: (p: Promise<unknown>) => Promise<unknown>; saved: (w: ChatWindows | null) => void
}) {
  const [boxes, setBoxes] = useState<Partial<Record<Side, Area>> | null>(null)
  const [manual, setManual] = useState(false)
  const [side, setSide] = useState<Side>('own')
  const from = useRef<{ x: number; y: number } | null>(null)
  const load = () => get<{ manual: boolean; windows: ChatWindows | null }>(`/api/videos/${videoId}/windows`)
    .then(r => { setBoxes(r.windows ?? {}); setManual(r.manual) })
  useEffect(() => { act(load()) }, [videoId]) // eslint-disable-line react-hooks/exhaustive-deps

  const at = (e: PointerEvent<HTMLDivElement>) => {
    const b = e.currentTarget.getBoundingClientRect()
    return { x: clamp((e.clientX - b.left) / b.width), y: clamp((e.clientY - b.top) / b.height) }
  }
  const move = (e: PointerEvent<HTMLDivElement>) => {
    if (!from.current) return
    const a = from.current, b = at(e)
    const box = { x: round(Math.min(a.x, b.x)), y: round(Math.min(a.y, b.y)), w: round(Math.abs(a.x - b.x)), h: round(Math.abs(a.y - b.y)) }
    if (box.w > 0.01 && box.h > 0.01) setBoxes(old => ({ ...old, [side]: box }))
  }
  const ready = boxes?.own && boxes.guest && [boxes.own, boxes.guest].every(b => b.w >= 0.05 && b.h >= 0.05)
  const save = (windows: ChatWindows | null) => act(put(`/api/videos/${videoId}/windows`, { windows })
    .then(() => { saved(windows); return load() }))

  if (!boxes) return <p className="muted">Ищу окна на записи…</p>
  return <div className="windows">
    <p className="muted">{manual ? 'Окна указаны вручную.' : boxes.own ? 'Окна найдены автоматически.' : 'Автоматически окна не найдены.'} Чтобы поправить,
      выберите, чьё окно обводите, и протяните мышью по кадру.</p>
    <div className="chips">{(Object.keys(NAMES) as Side[]).map(k => <button key={k} data-side={k} aria-pressed={side === k} onClick={() => setSide(k)}>{NAMES[k]}</button>)}</div>
    <div className="picker" onPointerDown={e => { from.current = at(e); e.currentTarget.setPointerCapture(e.pointerId) }} onPointerMove={move}
      onPointerUp={() => { from.current = null }} onPointerCancel={() => { from.current = null }}>
      <img src={`/api/videos/${videoId}/frame?t=${t.toFixed(1)}`} alt="Кадр записи" draggable={false} />
      {(Object.keys(NAMES) as Side[]).map(k => boxes[k] && <i key={k} data-side={k} style={{ left: `${boxes[k].x * 100}%`, top: `${boxes[k].y * 100}%`,
        width: `${boxes[k].w * 100}%`, height: `${boxes[k].h * 100}%` }}><b>{NAMES[k]}</b></i>)}
    </div>
    <div className="row"><button disabled={!ready} onClick={() => ready && save(boxes as ChatWindows)}>Сохранить окна</button>
      {boxes.own && boxes.guest && <button onClick={() => setBoxes({ own: boxes.guest, guest: boxes.own })}>Поменять местами</button>}
      {manual && <button onClick={() => save(null)}>Искать автоматически</button>}</div>
  </div>
}
