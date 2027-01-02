import { useEffect, useMemo, useRef, useState } from 'react'
import { get, post, uploadFiles, type Clip, type Moment, type Options, type PlanOptions, type VideoDetail, type Zone } from './api'
import { Badge, Bar, BLUR, Check, CONTENT, Field, LAYOUT, Num, PLATFORM, Select, usePoll, Viewers } from './ui'
import { WindowPicker } from './WindowPicker'

const TEMPLATES = { bold: 'Жирный с обводкой', clean: 'Чистый', box: 'На плашке', neon: 'Неон' }

export function EditScreen({ videoId, momentId, select, drafts, setDraft, options, reloadOptions, act, toExport }: {
  videoId: string; momentId: string | null; select: (id: string) => void; drafts: Record<string, PlanOptions>
  setDraft: (id: string, o: PlanOptions) => void; options: Options | null; reloadOptions: () => void
  act: (p: Promise<unknown>) => Promise<unknown>; toExport: () => void
}) {
  const [data] = usePoll(() => get<VideoDetail>(`/api/videos/${videoId}`), 5000)
  const moment = data?.moments.find(m => m.id === momentId) ?? data?.moments[0]
  if (!data) return <p className="empty">Загружаю…</p>
  if (!moment) return <p className="empty">Сначала обработайте ролик: монтировать пока нечего.</p>
  return <Editor key={moment.id} data={data} moment={moment} select={select} draft={drafts[moment.id]} setDraft={o => setDraft(moment.id, o)}
    options={options} reloadOptions={reloadOptions} act={act} toExport={toExport} />
}

function Editor({ data, moment, select, draft, setDraft, options, reloadOptions, act, toExport }: {
  data: VideoDetail; moment: Moment; select: (id: string) => void; draft: PlanOptions | undefined; setDraft: (o: PlanOptions) => void
  options: Options | null; reloadOptions: () => void; act: (p: Promise<unknown>) => Promise<unknown>; toExport: () => void
}) {
  const s = data.settings
  const o: Required<{ [K in keyof PlanOptions]: NonNullable<PlanOptions[K]> }> = {
    hook: draft?.hook ?? moment.hooks[0]?.text ?? '', hook_seconds: draft?.hook_seconds ?? 3,
    title: draft?.title ?? (s.title || moment.suggested_title),
    caption: draft?.caption ?? [moment.suggested_caption, s.signature].filter(Boolean).join('\n\n'),
    cover_text: draft?.cover_text ?? moment.cover_text, hashtags: draft?.hashtags ?? s.hashtags,
    format: draft?.format ?? '9:16', platform: draft?.platform ?? s.platform, layout: draft?.layout ?? s.layout,
    chat: draft?.chat ?? s.chat, censor: draft?.censor ?? s.censor, word_fixes: draft?.word_fixes ?? {},
    subtitles: draft?.subtitles ?? s.subtitles, audio: draft?.audio ?? s.audio, soft_transitions: draft?.soft_transitions ?? s.soft_transitions,
  }
  const set = (part: Partial<PlanOptions>) => setDraft({ ...o, ...part })
  const subs = (part: Partial<typeof o.subtitles>) => set({ subtitles: { ...o.subtitles, ...part } })
  const sound = (part: Partial<typeof o.audio>) => set({ audio: { ...o.audio, ...part } })
  const [picking, setPicking] = useState(false)
  const [zones, setZones] = useState(true)
  const [clip, setClip] = useState<Clip | null>(null)
  const [shownFor, setShownFor] = useState('')
  const music = useRef<HTMLInputElement>(null)
  const signature = JSON.stringify(o)

  useEffect(() => {
    if (!clip || !['queued', 'running'].includes(clip.status)) return
    const timer = setInterval(() => { get<Clip>(`/api/clips/${clip.id}`).then(setClip, () => undefined) }, 700)
    return () => clearInterval(timer)
  }, [clip])

  const preview = (viewers: boolean) => { setShownFor(signature); act(post<Clip[]>(`/api/candidates/${moment.id}/render`, { options: o, preview: true, viewers }).then(c => setClip(c[0]))) }
  const busy = clip?.status === 'queued' || clip?.status === 'running'
  const titles = [...new Set([moment.suggested_title, ...moment.source_quotes.map(q => q.slice(0, 70)), ...moment.hooks.map(h => h.text)])].slice(0, 6)

  return <div className="editor">
    <section className="stage">
      <Live data={data} moment={moment} o={o} zone={zones ? options?.safe_zones[o.platform] : undefined} />
      <Check label="Показать зоны под кнопками площадки" value={zones} onChange={setZones} />
      <p className="muted">Это примерный вид. Точное кадрирование, паузы и звук покажет предпросмотр.</p>
    </section>
    <section className="stage">
      {clip?.status === 'done' ? <video className="phone" data-format={o.format} src={`/api/clips/${clip.id}/file`} controls autoPlay />
        : <div className="phone placeholder" data-format={o.format}>{busy ? <><Badge status={clip!.status} /><Bar value={clip!.job?.progress ?? 0} label="Рендер предпросмотра" /></>
          : clip?.error ? <p className="error">{clip.error}</p> : <p>Здесь появится точный предпросмотр</p>}</div>}
      <button className="primary" onClick={() => preview(false)} disabled={busy}>{clip ? 'Обновить предпросмотр' : 'Собрать предпросмотр'}</button>
      {s.llm.provider !== 'heuristic' && <button onClick={() => preview(true)} disabled={busy}>Собрать и показать ИИ-зрителям</button>}
      {clip?.status === 'done' && shownFor !== signature && <p className="muted">Настройки изменились после сборки.</p>}
      {clip?.status === 'done' && clip.quality?.checks.filter(q => !q.passed).map(q => <p key={q.name} className="error">{q.name}: {q.detail}</p>)}
      {clip?.status === 'done' && clip.review && <Viewers review={clip.review} />}
      <button onClick={toExport}>К экспорту</button>
    </section>
    <section className="controls">
      <Select label="Момент" value={moment.id} onChange={select}
        options={Object.fromEntries(data.moments.map(m => [m.id, `${Math.round(m.total_score)}: ${m.suggested_title}`]))} />
      <fieldset><legend>Хук</legend>
        {moment.hooks.map(h => <label key={h.text} className="hook"><input type="radio" name="hook" checked={o.hook === h.text} onChange={() => set({ hook: h.text })} />
          <span>{h.text}<small>{CONTENT[h.style]}{h.origin === 'llm' && ', ИИ'}</small></span></label>)}
        <Field label="Свой вариант или правка"><input value={o.hook} maxLength={90} onChange={e => set({ hook: e.target.value })} /></Field>
        <Num label="Показывать, с" value={o.hook_seconds} min={0} max={10} step={0.5} onChange={hook_seconds => set({ hook_seconds })} />
      </fieldset>
      <fieldset><legend>Заголовок и подпись</legend>
        <Field label="Заголовок"><input list="titles" value={o.title} maxLength={150} onChange={e => set({ title: e.target.value })} /></Field>
        <datalist id="titles">{titles.map(t => <option key={t} value={t} />)}</datalist>
        <div className="chips">{titles.map(t => <button key={t} aria-pressed={t === o.title} onClick={() => set({ title: t })}>{t}</button>)}</div>
        <Field label="Подпись к публикации"><textarea rows={3} maxLength={2000} value={o.caption} onChange={e => set({ caption: e.target.value })} /></Field>
        <Field label="Текст обложки"><input value={o.cover_text} maxLength={90} onChange={e => set({ cover_text: e.target.value })} /></Field>
        <Field label="Хештеги через пробел"><input key={moment.id} defaultValue={o.hashtags.join(' ')} onBlur={e => set({ hashtags: e.target.value.split(/[\s,#]+/).filter(Boolean) })} /></Field>
      </fieldset>
      <fieldset><legend>Кадр</legend>
        <div className="pair">
          <Select label="Формат" value={o.format} options={{ '9:16': 'Вертикальный 9:16', '16:9': 'Горизонтальный 16:9' }}
            onChange={format => set({ format, platform: format === '16:9' ? 'youtube' : o.platform === 'youtube' ? 'tiktok' : o.platform })} />
          <Select label="Площадка" value={o.platform} options={PLATFORM} onChange={platform => set({ platform })} />
        </div>
        {o.format === '9:16' && <Select label="Расположение" value={o.layout} options={LAYOUT} onChange={layout => set({ layout })} />}
        {o.chat.mode === 'auto' && <>
          <Select label="Размывать у собеседника" value={o.chat.blur} options={BLUR} onChange={v => set({ chat: { ...o.chat, blur: v as typeof o.chat.blur } })} />
          <button className="link" onClick={() => setPicking(!picking)}>{picking ? 'Скрыть окна видеочата' : 'Проверить окна видеочата'}</button>
          {picking && <WindowPicker videoId={data.id} t={(moment.start_time + moment.end_time) / 2} act={act} saved={windows => set({ chat: { ...o.chat, windows } })} />}
        </>}
        <Check label="Плавное начало и конец" value={o.soft_transitions} onChange={soft_transitions => set({ soft_transitions })} />
      </fieldset>
      <fieldset><legend>Субтитры</legend>
        <Check label="Показывать субтитры" value={o.subtitles.enabled} onChange={enabled => subs({ enabled })} />
        {o.subtitles.enabled && <>
          <div className="pair">
            <Select label="Шаблон" value={o.subtitles.template} options={TEMPLATES} onChange={v => subs({ template: v as typeof o.subtitles.template })} />
            <Select label="Шрифт" value={o.subtitles.font} options={Object.fromEntries((options?.fonts ?? [o.subtitles.font]).map(f => [f, f]))} onChange={font => subs({ font })} />
            <Field label="Цвет текста"><input type="color" value={o.subtitles.color} onChange={e => subs({ color: e.target.value })} /></Field>
            <Field label="Цвет выделения"><input type="color" value={o.subtitles.highlight_color} onChange={e => subs({ highlight_color: e.target.value })} /></Field>
            <Num label="Слов в строке" value={o.subtitles.max_words} min={1} max={8} onChange={max_words => subs({ max_words })} />
            <Select label="Место" value={o.subtitles.position} options={{ auto: 'Авто', lower: 'Внизу', middle: 'Ближе к центру' }} onChange={v => subs({ position: v as typeof o.subtitles.position })} />
          </div>
          <Field label={`Размер: ${o.subtitles.size}`}><input type="range" min={40} max={130} step={2} value={o.subtitles.size} onChange={e => subs({ size: Number(e.target.value) })} /></Field>
          <Check label="Заглавными буквами" value={o.subtitles.uppercase} onChange={uppercase => subs({ uppercase })} />
          <Words data={data} moment={moment} fixes={o.word_fixes} onChange={word_fixes => set({ word_fixes })} />
        </>}
      </fieldset>
      <fieldset><legend>Звук</legend>
        <Check label="Убирать мат из текста и звука" value={o.censor} onChange={censor => set({ censor })} />
        <Check label="Выровнять громкость" value={o.audio.normalize} onChange={normalize => sound({ normalize })} />
        <Check label="Убрать фоновый шум" value={o.audio.denoise} onChange={denoise => sound({ denoise })} />
        <Field label={`Громкость речи: ${o.audio.volume_db} дБ`}><input type="range" min={-20} max={12} value={o.audio.volume_db} onChange={e => sound({ volume_db: Number(e.target.value) })} /></Field>
        <Select label="Фоновая музыка" value={o.audio.music_file ?? ''} onChange={v => sound({ music_file: v || null })}
          options={{ '': 'Без музыки', ...Object.fromEntries((options?.music ?? []).map(m => [m, m])) }} />
        <button className="link" onClick={() => music.current?.click()}>Добавить свой файл музыки</button>
        <input ref={music} type="file" accept="audio/*" hidden onChange={e => {
          const file = e.target.files?.[0]
          e.target.value = ''
          if (file) act(uploadFiles('/api/music', 'file', [file], () => undefined).then(reloadOptions))
        }} />
        {o.audio.music_file && <Field label={`Громкость музыки: ${o.audio.music_db} дБ`}><input type="range" min={-40} max={-6} value={o.audio.music_db} onChange={e => sound({ music_db: Number(e.target.value) })} /></Field>}
      </fieldset>
    </section>
  </div>
}

const wordKey = (start: number) => start.toFixed(2)

/** Слова, которые программа расслышала плохо, выделены. Нажатие открывает правку. */
function Words({ data, moment, fixes, onChange }: {
  data: VideoDetail; moment: Moment; fixes: Record<string, string>; onChange: (f: Record<string, string>) => void
}) {
  const [open, setOpen] = useState<string | null>(null)
  const words = (data.transcript?.segments ?? []).flatMap(s => s.words)
    .filter(w => (w.start + w.end) / 2 >= moment.start_time && (w.start + w.end) / 2 <= moment.end_time)
  const save = (key: string, was: string, text: string) => {
    const next = { ...fixes }
    if (text.trim() && text.trim() !== was) next[key] = text.trim()
    else delete next[key]
    onChange(next)
    setOpen(null)
  }
  if (!words.length) return null
  return <div className="field"><span>Слова: нажмите, чтобы исправить. Жёлтые распознаны неуверенно</span><div className="words">{words.map(w => {
    const key = wordKey(w.start), text = fixes[key] ?? w.text
    return open === key ? <input key={key} autoFocus defaultValue={text} maxLength={60} onBlur={e => save(key, w.text, e.target.value)}
      onKeyDown={e => e.key === 'Enter' && e.currentTarget.blur()} />
      : <button key={key} type="button" data-weak={w.probability < 0.5} data-fixed={key in fixes} onClick={() => setOpen(key)}>{text}</button>
  })}</div></div>
}

function Live({ data, moment, o, zone }: { data: VideoDetail; moment: Moment; o: PlanOptions; zone: Zone | undefined }) {
  const video = useRef<HTMLVideoElement>(null)
  const [now, setNow] = useState(moment.start_time)
  const st = o.subtitles!
  const words = useMemo(() => (data.transcript?.segments ?? []).flatMap(s => s.words)
    .filter(w => w.start >= moment.start_time - 0.2 && w.end <= moment.end_time + 0.2)
    .map(w => ({ ...w, text: o.word_fixes?.[wordKey(w.start)] ?? w.text })), [data.transcript, moment, o.word_fixes])
  let index = words.findLastIndex(w => w.start <= now)
  if (index < 0) index = 0
  const from = index - index % st.max_words
  const line = words.slice(from, from + st.max_words)
  const tall = o.format !== '16:9'
  const unit = tall ? 'cqw' : 'cqh'
  const size = (n: number) => `${n / 10.8}${unit}`
  const fit = o.layout === 'fit_blur' || o.layout === 'split' || o.layout === 'chat' || (o.layout === 'auto' && o.chat?.mode === 'auto') ? 'contain' : 'cover'
  const z = zone ?? { top: 0.1, bottom: 0.2, left: 0.06, right: 0.14 }
  const area = { left: `${z.left * 100}%`, right: `${z.right * 100}%` }
  const outline = { bold: '0 0 .08em #000, 0 .04em .12em #000', clean: '0 0 .1em #000', box: 'none', neon: `0 0 .25em ${st.highlight_color}` }[st.template]
  return <div className="phone live" data-format={o.format} onClick={() => { const v = video.current; if (v) void (v.paused ? v.play() : v.pause()) }}>
    <video ref={video} src={`/api/videos/${data.id}/media#t=${moment.start_time}`} playsInline style={{ objectFit: fit }}
      onTimeUpdate={e => {
        const v = e.currentTarget
        if (v.currentTime >= moment.end_time || v.currentTime < moment.start_time - 0.5) v.currentTime = moment.start_time
        setNow(v.currentTime)
      }} />
    {zone && <><i className="unsafe" style={{ inset: `0 0 auto 0`, height: `${z.top * 100}%` }} /><i className="unsafe" style={{ inset: 'auto 0 0 0', height: `${z.bottom * 100}%` }} />
      <i className="unsafe" style={{ inset: `${z.top * 100}% 0 ${z.bottom * 100}% auto`, width: `${z.right * 100}%` }} /></>}
    {o.hook && now < moment.start_time + (o.hook_seconds ?? 3) && <p className="live-hook" style={{ ...area, top: `${(z.top + 0.02) * 100}%`, fontFamily: st.font, fontSize: size(66) }}><span>{o.hook}</span></p>}
    {st.enabled && line.length > 0 && <p className="live-subs" style={{ ...area, [st.position !== 'middle' ? 'bottom' : 'top']: st.position !== 'middle' ? `${z.bottom * 100}%` : '54%',
      fontFamily: st.font, fontSize: size(st.size * 0.82), color: st.color, textShadow: outline, textTransform: st.uppercase ? 'uppercase' : 'none' }}>
      <span style={st.template === 'box' ? { background: '#000b', padding: '.1em .3em' } : undefined}>
        {line.map((w, i) => <span key={i} style={from + i === index ? { color: st.highlight_color } : undefined}>{w.text} </span>)}</span></p>}
  </div>
}
