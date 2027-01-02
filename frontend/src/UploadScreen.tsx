import { useEffect, useRef, useState } from 'react'
import { get, post, put, uploadFiles, type Added, type Settings, type System, type Video } from './api'
import { Bar, Badge, Stages, time } from './ui'
import { SettingsPanel } from './SettingsPanel'

export function UploadScreen({ videos, system, refresh, open, act }: {
  videos: Video[] | null; system: System | null; refresh: () => void; open: (id: string) => void
  act: (p: Promise<unknown>) => Promise<unknown>
}) {
  const [settings, setSettings] = useState<Settings | null>(null)
  const [link, setLink] = useState('')
  const [sending, setSending] = useState<number | null>(null)
  const [over, setOver] = useState(false)
  const [skipped, setSkipped] = useState<string[]>([])
  const picker = useRef<HTMLInputElement>(null)

  useEffect(() => { act(get<Settings>('/api/settings').then(setSettings)) }, [act])

  const change = (next: Settings) => {
    const before = settings
    setSettings(next)
    act(put('/api/settings', next).catch(e => { setSettings(before); throw e }))
  }
  const added = (r: Added) => { setSkipped(r.errors.map(e => `${e.name}: ${e.error}`)); refresh() }
  const upload = (files: File[]) => {
    if (!files.length) return
    setSending(0)
    act(uploadFiles('/api/videos/upload', 'files', files, setSending).then(added)).finally(() => setSending(null))
  }
  const addLink = () => {
    const value = link.trim()
    if (!value) return
    const isUrl = /^https?:\/\//i.test(value)
    act(post<Added>(isUrl ? '/api/videos/youtube' : '/api/videos/local', isUrl ? { url: value } : { path: value })
      .then(r => { added(r); setLink('') }))
  }
  const start = (v: Video) => act(post(`/api/videos/${v.id}/process`, { settings }).then(refresh))
  const job = (v: Video, action: string) => act(post(`/api/jobs/${v.job!.id}/${action}`).then(refresh))
  const fresh = videos?.filter(v => v.status === 'new') ?? []

  return <div className="split">
    <section>
      <div className="drop" data-over={over} onDragOver={e => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
        onDrop={e => { e.preventDefault(); setOver(false); upload([...e.dataTransfer.files]) }}>
        <h2>Добавьте видео</h2>
        <p>Перетащите файлы сюда или <button className="link" onClick={() => picker.current?.click()}>выберите на диске</button></p>
        <input ref={picker} type="file" accept="video/*,.mkv,.ts,.mts,.flv" multiple hidden
          onChange={e => { upload([...(e.target.files ?? [])]); e.target.value = '' }} />
        {sending !== null && <><Bar value={sending} label="Отправка" /><small>Отправка: {Math.round(sending * 100)}%</small></>}
        <form className="row" onSubmit={e => { e.preventDefault(); addLink() }}>
          <input aria-label="Ссылка YouTube или путь" placeholder="Ссылка YouTube, путь к файлу или папке" value={link} onChange={e => setLink(e.target.value)} />
          <button disabled={!link.trim()}>Добавить</button>
        </form>
        {system && <small>По пути доступны папки: {system.media_roots.join(', ')}</small>}
        {skipped.length > 0 && <ul className="skipped">{skipped.map(s => <li key={s}>{s}</li>)}</ul>}
      </div>

      <div className="heading"><h2>Ролики</h2>
        {fresh.length > 1 && <button onClick={() => fresh.forEach(start)}>Обработать все: {fresh.length}</button>}</div>
      {videos?.length === 0 && <p className="empty">Пока пусто. После добавления ролика нажмите «Обработать»: Директор найдёт моменты и соберёт первый клип.</p>}
      <ul className="videos">
        {videos?.map(v => <li key={v.id}>
          {v.media ? <img src={`/api/videos/${v.id}/frame?t=${(v.media.duration * 0.2).toFixed(1)}`} alt="" loading="lazy" /> : <div className="noimg" />}
          <div className="info">
            <h3>{v.title}</h3>
            <p>{v.media ? `${time(v.media.duration)}, ${v.media.width}×${v.media.height}, ${v.media.fps.toFixed(0)} к/с, ${(v.media.size_bytes / 1e6).toFixed(0)} МБ`
              : 'Свойства появятся после скачивания'}{v.media && !v.media.audio_tracks.length && ', без звука'}</p>
            <p><Badge status={v.status} /> {v.candidates > 0 && `Моментов: ${v.candidates}`}</p>
            {v.error && <p className="error">{v.error}</p>}
          </div>
          <div className="actions">
            {(v.status === 'new' || v.status === 'done') && <button className={v.status === 'new' ? 'primary' : ''} onClick={() => start(v)}>
              {v.status === 'new' ? 'Обработать' : 'Обработать заново'}</button>}
            {v.job && (v.status === 'queued' || v.status === 'running') && <button disabled={v.job.stopping} onClick={() => job(v, 'pause')}>
              {v.job.stopping ? 'Останавливаю' : 'Пауза'}</button>}
            {v.job && ['paused', 'failed', 'cancelled'].includes(v.status) && <button onClick={() => job(v, 'resume')}>Продолжить</button>}
            {v.job && ['queued', 'running', 'paused'].includes(v.status) && <button disabled={v.job.stopping} onClick={() => job(v, 'cancel')}>Отменить</button>}
            {v.candidates > 0 && <button className="primary" onClick={() => open(v.id)}>Смотреть моменты</button>}
            <button className="quiet" title="Файлы на диске останутся" onClick={() => act(post(`/api/videos/${v.id}/hide`).then(refresh))}>Убрать из списка</button>
          </div>
          {v.job && ['queued', 'running', 'paused'].includes(v.status) && <Stages job={v.job} />}
        </li>)}
      </ul>
    </section>
    <aside>{settings && <SettingsPanel value={settings} onChange={change} system={system} />}</aside>
  </div>
}
