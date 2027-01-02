import { useState } from 'react'
import { get, post, type Clip, type Output, type PlanOptions, type System, type VideoDetail } from './api'
import { Badge, Bar, Check, Num, PLATFORM, Select, time, usePoll, Viewers } from './ui'

const DEFAULT: Output = { height: 1920, fps: 30, codec: 'h264', container: 'mp4', crf: 20, bitrate_kbps: null, preset: 'veryfast', use_gpu: true }
const SIZE: Record<string, string> = { 640: '360p, черновик', 1280: '720p', 1920: '1080p', 2560: '1440p' }
const same = (r: Record<string, string>) => r
const list = (...v: (string | number)[]) => Object.fromEntries(v.map(x => [String(x), String(x)]))

export function ExportScreen({ videoId, momentId, drafts, system, act }: {
  videoId: string | null; momentId: string | null; drafts: Record<string, PlanOptions>; system: System | null
  act: (p: Promise<unknown>) => Promise<unknown>
}) {
  const [video] = usePoll(() => videoId ? get<VideoDetail>(`/api/videos/${videoId}`) : Promise.resolve(null), 5000, videoId ?? '')
  const [clips, refresh] = usePoll(() => get<Clip[]>('/api/clips'), 1200)
  const [outputs, setOutputs] = useState<Output[]>([DEFAULT])
  const [picked, setPicked] = useState<string[] | null>(null)
  const [playing, setPlaying] = useState<string | null>(null)
  const moments = video?.moments.filter(m => !m.provisional) ?? []
  const chosen = (picked ?? [momentId ?? moments[0]?.id]).filter(id => moments.some(m => m.id === id))
  const set = (i: number, part: Partial<Output>) => setOutputs(all => all.map((o, j) => j === i ? { ...o, ...part } : o))

  const start = () => act(chosen.reduce<Promise<unknown>>((prev, id) =>
    prev.then(() => post(`/api/candidates/${id}/render`, { options: drafts[id] ?? {}, outputs })), Promise.resolve()).finally(refresh))

  return <div className="split export">
    <section>
      <div className="heading"><h2>Готовые клипы</h2>{!!clips?.length && <a className="button" href="/api/report?fmt=csv">Скачать отчёт</a>}</div>
      {clips?.length === 0 && <p className="empty">Клипов ещё нет. Выберите моменты и нажмите «Экспортировать».</p>}
      <ul className="clips">
        {clips?.map(c => <li key={c.id}>
          <div className="info">
            <h3>{c.title || 'Без названия'}</h3>
            <p>{PLATFORM[c.platform]}, {c.format}, {SIZE[c.output.height]}, {c.output.fps} к/с, {c.output.codec.toUpperCase()}, {c.output.container}
              {c.duration ? `, ${time(c.duration)}` : ''}</p>
            <p><Badge status={c.status} /> {c.quality && (c.quality.checks.every(q => q.passed) ? 'Проверка качества пройдена' :
              c.quality.checks.filter(q => !q.passed).map(q => `${q.name}: ${q.detail}`).join('; '))}</p>
            {c.review && <Viewers review={c.review} />}
            {c.path && <p className="path">{c.path}</p>}
            {c.error && <p className="error">{c.error}</p>}
            {c.status === 'running' && <Bar value={c.job?.progress ?? 0} label="Рендер" />}
          </div>
          <div className="actions">
            {c.status === 'done' && <><button onClick={() => setPlaying(playing === c.id ? null : c.id)}>{playing === c.id ? 'Скрыть' : 'Смотреть'}</button>
              <a className="button primary" href={`/api/clips/${c.id}/file?download=true`}>Скачать</a></>}
            {c.job && ['queued', 'running'].includes(c.status) && <button disabled={c.job.stopping} onClick={() => act(post(`/api/jobs/${c.job!.id}/cancel`).then(refresh))}>Отменить</button>}
            {c.job && ['failed', 'cancelled', 'paused'].includes(c.status) && <button onClick={() => act(post(`/api/jobs/${c.job!.id}/resume`).then(refresh))}>Повторить</button>}
          </div>
          {playing === c.id && <video className="phone" data-format={c.format} src={`/api/clips/${c.id}/file`} controls autoPlay />}
        </li>)}
      </ul>
    </section>
    <aside>
      <h2>Новый экспорт</h2>
      {!videoId && <p className="muted">Откройте ролик на экране «Загрузка», чтобы выбрать моменты.</p>}
      {moments.length > 0 && <fieldset><legend>Моменты</legend>
        {moments.map(m => <Check key={m.id} label={`${Math.round(m.total_score)}: ${m.suggested_title}`} value={chosen.includes(m.id)}
          onChange={on => setPicked(on ? [...chosen, m.id] : chosen.filter(x => x !== m.id))} />)}
      </fieldset>}
      {outputs.map((o, i) => <fieldset key={i}><legend>Файл {i + 1}</legend>
        <div className="pair">
          <Select label="Разрешение" value={String(o.height)} options={same(SIZE)} onChange={v => set(i, { height: Number(v) })} />
          <Select label="Кадров в секунду" value={String(o.fps)} options={list(24, 25, 30, 50, 60)} onChange={v => set(i, { fps: Number(v) })} />
          <Select label="Кодек" value={o.codec} options={{ h264: 'H.264', h265: 'H.265' }} onChange={codec => set(i, { codec })} />
          <Select label="Контейнер" value={o.container} options={list('mp4', 'mov', 'mkv')} onChange={container => set(i, { container })} />
          <Select label="Управление качеством" value={o.bitrate_kbps ? 'bitrate' : 'crf'} options={{ crf: 'CRF', bitrate: 'Битрейт' }}
            onChange={v => set(i, { bitrate_kbps: v === 'bitrate' ? 8000 : null })} />
          {o.bitrate_kbps ? <Num label="Битрейт, кбит/с" value={o.bitrate_kbps} min={300} max={80000} step={500} onChange={bitrate_kbps => set(i, { bitrate_kbps })} />
            : <Num label="CRF" value={o.crf} min={0} max={40} onChange={crf => set(i, { crf })} hint="Меньше: лучше и тяжелее" />}
          <Select label="FFmpeg preset" value={o.preset} options={list('ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower')} onChange={preset => set(i, { preset })} />
        </div>
        {system?.nvenc && <Check label="Кодировать на GPU" value={o.use_gpu} onChange={use_gpu => set(i, { use_gpu })} />}
        {outputs.length > 1 && <button className="link" onClick={() => setOutputs(all => all.filter((_, j) => j !== i))}>Убрать этот файл</button>}
      </fieldset>)}
      {outputs.length < 6 && <button className="link" onClick={() => setOutputs(all => [...all, { ...DEFAULT, height: 1280 }])}>Добавить ещё один формат</button>}
      <button className="primary wide" disabled={!chosen.length} onClick={start}>Экспортировать: {chosen.length * outputs.length}</button>
      <p className="muted">Файлы лежат в data/exports, по папке на ролик и площадку. Рядом сохраняются подпись и субтитры. Приложение само ничего не публикует.</p>
    </aside>
  </div>
}
