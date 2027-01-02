export type Status = 'new' | 'queued' | 'running' | 'paused' | 'done' | 'failed' | 'cancelled'

export interface Stage { name: string; progress: number; seconds: number }
export interface Job { id: string; status: Status; stopping: boolean; stages: Stage[]; progress: number; error: string | null }
export interface Subtitles {
  enabled: boolean; template: 'bold' | 'clean' | 'box' | 'neon'; font: string; size: number; color: string
  highlight_color: string; uppercase: boolean; max_words: number; position: 'auto' | 'lower' | 'middle'
}
export interface AudioOptions {
  normalize: boolean; target_lufs: number; denoise: boolean; volume_db: number; music_file: string | null; music_db: number
}
export interface Area { x: number; y: number; w: number; h: number }
export interface ChatWindows { own: Area; guest: Area }
export interface Chat { mode: 'auto' | 'off'; blur: 'window' | 'face' | 'off'; windows: ChatWindows | null }
export interface Review {
  viewers: number; left_early: number; leave_at: number | null; rejected: number
  issues: { sec: number | null; problem: string; proof: string; fix: string; votes: number }[]
}
export interface Settings {
  language: string; subtitle_language: 'source' | 'en'; whisper_model: string; device: string; speed: string; ocr: boolean
  min_clip: number; max_clip: number; max_clips: number; auto_render: number; min_pause: number; max_pause: number
  cutting: string; content_type: string; energy: number; prefer_face: boolean; layout: string; platform: string
  zoom_cuts: boolean; soft_transitions: boolean; title: string; signature: string; hashtags: string[]
  subtitles: Subtitles; audio: AudioOptions
  chat: Chat; censor: boolean; viewers: boolean
  llm: { provider: string; model: string; language: string; send_frames: boolean }
}
export interface Media { duration: number; width: number; height: number; fps: number; size_bytes: number; audio_tracks: unknown[] }
export interface Video {
  id: string; title: string; source_kind: string; source_url: string | null; status: Status; error: string | null
  media: Media | null; settings: Settings; candidates: number; job: Job | null
}
export interface Hook { text: string; style: string; source_quote: string; origin: string }
export interface Moment {
  id: string; rank: number; provisional: boolean; edited: boolean; start_time: number; end_time: number; duration: number
  transcript: string; hook_score: number; curiosity_score: number; emotion_score: number; story_score: number
  visual_score: number; pacing_score: number; total_score: number; reason: string; recommended_format: string
  suggested_title: string; suggested_caption: string; cover_text: string; risk_flags: string[]; source_quotes: string[]
  hooks: Hook[]
}
export interface Word { start: number; end: number; text: string; probability: number }
export interface Segment { start: number; end: number; text: string; speaker: string | null; words: Word[] }
export interface TimelineEvent { kind: string; start: number; end: number; strength: number }
export interface VideoDetail extends Video {
  transcript: { language: string; segments: Segment[] } | null; events: TimelineEvent[] | null; moments: Moment[]
}
export interface Output {
  height: number; fps: number; codec: string; container: string; crf: number; bitrate_kbps: number | null; preset: string; use_gpu: boolean
}
export interface PlanOptions {
  hook?: string | null; hook_seconds?: number; title?: string | null; caption?: string | null; cover_text?: string | null
  hashtags?: string[] | null; format?: string | null; platform?: string | null; layout?: string | null
  subtitles?: Subtitles | null; audio?: AudioOptions | null; soft_transitions?: boolean | null
  chat?: Chat | null; censor?: boolean | null; word_fixes?: Record<string, string>
}
export interface Clip {
  id: string; video_id: string; candidate_id: string | null; status: Status; error: string | null; title: string; hook: string
  caption: string; hashtags: string[]; platform: string; format: string; output: Output; file: string | null; path: string | null
  duration: number | null; encoder: string | null; seconds_spent: number | null; job: Job | null
  quality: { passed: boolean; checks: { name: string; passed: boolean; detail: string; critical: boolean }[] } | null
  review: Review | null
}
export interface System {
  ffmpeg: boolean; ocr: boolean; cuda: boolean; nvenc: boolean; workers: number; workers_alive: number; disk_free_gb: number
  providers: Record<string, boolean>; media_roots: string[]
}
export interface Zone { top: number; bottom: number; left: number; right: number }
export interface Options { fonts: string[]; music: string[]; safe_zones: Record<string, Zone> }
export interface Added { added: Video[]; errors: { name: string; error: string }[] }

async function read<T>(response: Response): Promise<T> {
  if (response.ok) return response.json()
  const body = await response.json().catch(() => null)
  const detail = body?.detail
  throw new Error(typeof detail === 'string' ? detail : Array.isArray(detail)
    ? detail.map((d: { msg: string }) => d.msg).join('; ') : `Ошибка сервера (${response.status})`)
}
const send = (method: string) => <T,>(url: string, body: unknown = {}) =>
  fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => read<T>(r))

export const get = <T,>(url: string) => fetch(url).then(r => read<T>(r))
export const post = send('POST')
export const put = send('PUT')
export const patch = send('PATCH')

/** XHR, потому что fetch не сообщает прогресс отправки. */
export function uploadFiles(url: string, field: string, files: File[], onProgress: (p: number) => void): Promise<Added> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    files.forEach(f => form.append(field, f))
    const xhr = new XMLHttpRequest()
    xhr.open('POST', url)
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onerror = () => reject(new Error('Соединение прервалось во время загрузки'))
    xhr.onload = () => read<Added>(new Response(xhr.responseText, { status: xhr.status })).then(resolve, reject)
    xhr.send(form)
  })
}
