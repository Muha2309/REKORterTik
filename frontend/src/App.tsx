import { useCallback, useEffect, useState } from 'react'
import { get, type Options, type PlanOptions, type System, type Video } from './api'
import { AnalysisScreen } from './AnalysisScreen'
import { EditScreen } from './EditScreen'
import { ExportScreen } from './ExportScreen'
import { UploadScreen } from './UploadScreen'
import { usePoll } from './ui'

const TABS = { upload: 'Загрузка', analysis: 'Анализ', edit: 'Монтаж', export: 'Экспорт' }
export type Tab = keyof typeof TABS
export interface Draft { momentId: string; options: PlanOptions }

export function App() {
  const [tab, setTab] = useState<Tab>('upload')
  const [videoId, setVideoId] = useState<string | null>(null)
  const [momentId, setMomentId] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<Record<string, PlanOptions>>({})
  const [options, setOptions] = useState<Options | null>(null)
  const [toast, setToast] = useState<string | null>(null)
  const [videos, refreshVideos, offline] = usePoll(() => get<Video[]>('/api/videos'), 1500)
  const [system] = usePoll(() => get<System>('/api/system'), 15000)

  const loadOptions = useCallback(() => { get<Options>('/api/options').then(setOptions, () => undefined) }, [])
  useEffect(loadOptions, [loadOptions])
  useEffect(() => {
    if (!toast) return
    const timer = setTimeout(() => setToast(null), 7000)
    return () => clearTimeout(timer)
  }, [toast])

  const act = useCallback((work: Promise<unknown>) => work.catch(e => setToast((e as Error).message)), [])
  const open = (id: string, next: Tab = 'analysis') => {
    if (id !== videoId) setMomentId(null)
    setVideoId(id)
    setTab(next)
  }
  const video = videos?.find(v => v.id === videoId)

  return <>
    <header className="top">
      <h1>REKORterTik</h1>
      <nav aria-label="Экраны">
        {(Object.keys(TABS) as Tab[]).map(t =>
          <button key={t} aria-current={t === tab ? 'page' : undefined} disabled={(t === 'analysis' || t === 'edit') && !videoId}
            onClick={() => setTab(t)}>{TABS[t]}</button>)}
      </nav>
      <p className="sys">
        {video && <span className="clip-name">{video.title}</span>}
        {system && <span>{system.cuda || system.nvenc ? 'GPU' : 'CPU'}, воркеров: {system.workers_alive}</span>}
      </p>
    </header>
    {offline && <p className="notice" role="alert">Нет связи с сервером: {offline}</p>}
    {system && !system.ffmpeg && <p className="notice" role="alert">FFmpeg не найден. Обработка не запустится.</p>}
    <main>
      {tab === 'upload' && <UploadScreen videos={videos} system={system} refresh={refreshVideos} open={open} act={act} />}
      {tab === 'analysis' && videoId && <AnalysisScreen key={videoId} videoId={videoId} momentId={momentId} select={setMomentId}
        edit={id => { setMomentId(id); setTab('edit') }} act={act} />}
      {tab === 'edit' && videoId && <EditScreen key={videoId} videoId={videoId} momentId={momentId} select={setMomentId} drafts={drafts}
        setDraft={(id, o) => setDrafts(d => ({ ...d, [id]: o }))} options={options} reloadOptions={loadOptions} act={act}
        toExport={() => setTab('export')} />}
      {tab === 'export' && <ExportScreen videoId={videoId} momentId={momentId} drafts={drafts} system={system} act={act} />}
    </main>
    {toast && <div className="toast" role="alert">{toast}<button onClick={() => setToast(null)} aria-label="Закрыть">×</button></div>}
  </>
}
