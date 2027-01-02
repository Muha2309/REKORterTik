import type { Settings, System } from './api'
import { BLUR, Check, CONTENT, Field, LAYOUT, Num, PLATFORM, Select } from './ui'

const LANGUAGES = { auto: 'Определить', ru: 'Русский', en: 'Английский', uk: 'Украинский', pl: 'Польский', de: 'Немецкий', es: 'Испанский', fr: 'Французский' }

export function SettingsPanel({ value: s, onChange, system }: { value: Settings; onChange: (s: Settings) => void; system: System | null }) {
  const set = (part: Partial<Settings>) => onChange({ ...s, ...part })
  const llm = (part: Partial<Settings['llm']>) => set({ llm: { ...s.llm, ...part } })
  const cloud = s.llm.provider === 'openrouter' || s.llm.provider === 'openai'
  return <div className="settings">
    <h2>Настройки обработки</h2>
    <p className="muted">Применяются, когда вы нажимаете «Обработать».</p>
    <Select label="Язык ролика" value={s.language} options={LANGUAGES} onChange={language => set({ language })} />
    <Select label="Качество распознавания" value={s.whisper_model} onChange={whisper_model => set({ whisper_model })}
      hint="Модель скачивается один раз при первом запуске"
      options={{ tiny: 'Черновое (tiny)', base: 'Базовое (base)', small: 'Хорошее (small)', medium: 'Высокое (medium)', 'large-v3-turbo': 'Высокое быстрое (large-v3-turbo)', 'large-v3': 'Максимальное (large-v3)' }} />
    <Select label="Скорость анализа" value={s.speed} onChange={speed => set({ speed })}
      options={{ fast: 'Быстро', balanced: 'Сбалансированно', thorough: 'Подробно' }} />
    <Select label="Тип контента" value={s.content_type} options={CONTENT} onChange={content_type => set({ content_type })} />
    <Select label="Площадка" value={s.platform} options={PLATFORM} onChange={platform => set({ platform })} />
    <div className="pair">
      <Num label="Клип от, с" value={s.min_clip} min={3} max={s.max_clip - 1} onChange={min_clip => set({ min_clip })} />
      <Num label="Клип до, с" value={s.max_clip} min={s.min_clip + 1} max={180} onChange={max_clip => set({ max_clip })} />
      <Num label="Моментов с ролика" value={s.max_clips} min={1} max={50} onChange={max_clips => set({ max_clips })} />
      <Num label="Сразу рендерить" value={s.auto_render} min={0} max={10} onChange={auto_render => set({ auto_render })} />
    </div>
    <details>
      <summary>Видеочат и мат</summary>
      <Check label="Находить окна видеочата" value={s.chat.mode === 'auto'} onChange={on => set({ chat: { ...s.chat, mode: on ? 'auto' : 'off' } })} />
      {s.chat.mode === 'auto' && <Select label="Размывать у собеседника" value={s.chat.blur} options={BLUR} hint={s.chat.blur === 'face' ? 'Поиск лица может ошибиться. Всё окно надёжнее.' : undefined}
        onChange={v => set({ chat: { ...s.chat, blur: v as Settings['chat']['blur'] } })} />}
      <Check label="Убирать мат из текста и звука" value={s.censor} onChange={censor => set({ censor })} />
    </details>
    <details>
      <summary>Монтаж</summary>
      <Select label="Вырезание пауз" value={s.cutting} onChange={cutting => set({ cutting })}
        options={{ off: 'Не вырезать', soft: 'Мягко', normal: 'Обычно', aggressive: 'Агрессивно' }} />
      <div className="pair">
        <Num label="Оставлять паузу, с" value={s.min_pause} min={0} max={Math.min(2, s.max_pause - 0.05)} step={0.05} onChange={min_pause => set({ min_pause })} />
        <Num label="Вырезать длиннее, с" value={s.max_pause} min={Math.max(0.2, s.min_pause + 0.05)} max={10} step={0.1} onChange={max_pause => set({ max_pause })} />
      </div>
      <Field label={`Желаемая энергия: ${s.energy}`}>
        <input type="range" min={0} max={100} step={5} value={s.energy} onChange={e => set({ energy: Number(e.target.value) })} />
      </Field>
      <Select label="Кадрирование" value={s.layout} options={LAYOUT} onChange={layout => set({ layout })} />
      <Check label="Предпочитать моменты с лицом" value={s.prefer_face} onChange={prefer_face => set({ prefer_face })} />
      <Check label="Лёгкий наезд на склейках" value={s.zoom_cuts} onChange={zoom_cuts => set({ zoom_cuts })} />
      <Check label="Плавное начало и конец клипа" value={s.soft_transitions} onChange={soft_transitions => set({ soft_transitions })} />
      <Check label="Читать текст на экране (OCR)" value={s.ocr} onChange={ocr => set({ ocr })} />
      {system && !system.ocr && s.ocr && <p className="muted">Tesseract не установлен, этот шаг будет пропущен.</p>}
    </details>
    <details>
      <summary>ИИ Директора</summary>
      <Select label="Кто оценивает моменты" value={s.llm.provider} onChange={provider => llm({ provider })}
        options={{ heuristic: 'Локальные правила, без ИИ', ollama: 'Локальная модель (Ollama)', openrouter: 'OpenRouter', openai: 'OpenAI' }} />
      {s.llm.provider !== 'heuristic' && <Field label="Модель"><input key={s.llm.provider} defaultValue={s.llm.model}
        placeholder={s.llm.provider === 'ollama' ? 'qwen2.5vl:7b' : 'Точное имя модели у провайдера'} onBlur={e => llm({ model: e.target.value.trim() })} /></Field>}
      {cloud && <p className="muted">Текст моментов уйдёт провайдеру, запросы могут быть платными.
        {system && !system.providers[s.llm.provider] && ' Ключ не задан в .env, поэтому пока работают локальные правила.'}</p>}
      {s.llm.provider !== 'heuristic' && <Check label="Отправлять и кадры (нужна мультимодальная модель)" value={s.llm.send_frames} onChange={send_frames => llm({ send_frames })} />}
      {s.llm.provider !== 'heuristic' && <Check label="Показывать клипы ИИ-зрителям" value={s.viewers} onChange={viewers => set({ viewers })} />}
      <Select label="Язык хуков" value={s.llm.language} options={{ auto: 'Как в ролике', ru: 'Русский', en: 'Английский' }} onChange={language => llm({ language })} />
      <Select label="Субтитры" value={s.subtitle_language} options={{ source: 'На языке ролика', en: 'Перевод на английский' }}
        onChange={v => set({ subtitle_language: v as Settings['subtitle_language'] })} />
      <Select label="Вычисления" value={s.device} options={{ auto: 'GPU, если есть', cpu: 'Только CPU', cuda: 'GPU' }} onChange={device => set({ device })} />
    </details>
    <details>
      <summary>Подписи</summary>
      <Field label="Заголовок для всех клипов" hint="Пусто: Директор предложит свой"><input defaultValue={s.title} maxLength={150} onBlur={e => set({ title: e.target.value })} /></Field>
      <Field label="Подпись в конце описания"><textarea defaultValue={s.signature} maxLength={300} rows={2} onBlur={e => set({ signature: e.target.value })} /></Field>
      <Field label="Хештеги через пробел"><input defaultValue={s.hashtags.join(' ')} onBlur={e => set({ hashtags: e.target.value.split(/[\s,#]+/).filter(Boolean).slice(0, 15) })} /></Field>
    </details>
  </div>
}
