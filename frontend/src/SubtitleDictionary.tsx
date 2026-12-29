import { useState } from "react";
import { SubtitleLine } from "./subtitles";

type Entry = { word: string; reading: string };

const separator = /[=＝\t]/;

function decode(text: string): Entry[] {
  if (!text) return [];
  return text.split("\n").map((line) => {
    const at = line.search(separator);
    return at < 0 ? { word: line, reading: "" } : { word: line.slice(0, at), reading: line.slice(at + 1) };
  });
}

function encode(entries: Entry[]): string {
  return entries.map((entry) => `${entry.word}=${entry.reading}`).join("\n");
}

export function parseDictionary(text: string): Record<string, string> {
  const entries: Record<string, string> = {};
  text.split(/\r?\n/).forEach((raw, index) => {
    const line = raw.trim();
    if (!line || line === "=") return;
    const at = line.search(separator);
    const word = at < 0 ? "" : line.slice(0, at).trim();
    const reading = at < 0 ? "" : line.slice(at + 1).trim();
    if (!word || !reading) {
      throw new Error(`讀音字典第 ${index + 1} 行請輸入「詞語=讀音」。`);
    }
    if (word.length > 40 || reading.length > 80) {
      throw new Error(`讀音字典第 ${index + 1} 行太長：詞語最多 40 字，讀音最多 80 字。`);
    }
    entries[word] = reading;
  });
  if (Object.keys(entries).length > 200) throw new Error("讀音字典最多可保存 200 組。");
  return entries;
}

type Props = {
  value: string;
  lyrics: SubtitleLine[];
  disabled: boolean;
  busy: boolean;
  onChange: (value: string) => void;
  onApply: () => void;
  onClose: () => void;
};

export default function SubtitleDictionary({ value, lyrics, disabled, busy, onChange, onApply, onClose }: Props) {
  const [bulk, setBulk] = useState(false);
  const [checked, setChecked] = useState<number[]>([]);
  const [search, setSearch] = useState("");
  const [message, setMessage] = useState("");
  const entries = decode(value);

  function update(next: Entry[]) {
    onChange(encode(next));
  }

  function merge(incoming: Entry[], overwrite: boolean) {
    const next = entries.filter((entry) => entry.word.trim() || entry.reading.trim()).map((entry) => ({ ...entry }));
    let added = 0;
    let changed = 0;
    for (const entry of incoming) {
      const index = next.findIndex((item) => item.word.trim() === entry.word);
      if (index < 0) {
        next.push(entry);
        added += 1;
      } else if (overwrite && next[index].reading.trim() !== entry.reading) {
        next[index].reading = entry.reading;
        changed += 1;
      }
    }
    if (next.length > 200) {
      setMessage("讀音字典最多可保存 200 組，請分批匯入。");
      return;
    }
    update(next);
    setChecked([]);
    setMessage(`新增 ${added} 組，更新 ${changed} 組。按「套用到全部歌詞」完成修改。`);
  }

  function extract() {
    const found = new Map<string, string>();
    for (const line of lyrics) {
      for (const word of line.words || []) {
        const text = word.text.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "").trim();
        const reading = (word.reading || "").trim();
        if (text && reading && !found.has(text)) found.set(text, reading);
      }
    }
    merge(Array.from(found, ([word, reading]) => ({ word, reading })), false);
  }

  async function importFile(file: File) {
    if (file.size > 1_000_000) {
      setMessage("字典檔請小於 1 MB。");
      return;
    }
    try {
      let text = (await file.text()).replace(/^\uFEFF/, "");
      if (file.name.toLowerCase().endsWith(".csv")) {
        text = text.split(/\r?\n/).map((line) => {
          const match = line.match(/^\s*(?:"((?:[^"]|"")*)"|([^,]*))\s*,\s*(?:"((?:[^"]|"")*)"|(.*))\s*$/);
          if (!match) return line;
          const word = (match[1] !== undefined ? match[1].replace(/""/g, '"') : match[2] || "").trim();
          const reading = (match[3] !== undefined ? match[3].replace(/""/g, '"') : match[4] || "").trim();
          return `${word}=${reading}`;
        }).join("\n");
      }
      const parsed = parseDictionary(text);
      merge(Object.entries(parsed).map(([word, reading]) => ({ word, reading })), true);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "無法匯入字典。");
    }
  }

  const visible = entries
    .map((entry, index) => ({ entry, index }))
    .filter(({ entry }) => !search || entry.word.includes(search) || entry.reading.includes(search));

  return (
    <div className="sub-panel sub-dictionary" data-testid="subtitle-dictionary">
      <div className="pm-heading">
        <h4>專案讀音字典</h4>
        <div className="pm-actions">
          <button type="button" className="secondary" aria-pressed={bulk} onClick={() => setBulk(!bulk)}>
            {bulk ? "切換為表格" : "批次文字編輯"}
          </button>
          <button type="button" className="secondary" onClick={onClose}>關閉</button>
        </div>
      </div>
      <fieldset disabled={disabled}>
        <div className="pm-actions sub-dictionary-tools">
          <button
            type="button"
            className="secondary"
            disabled={entries.length >= 200}
            onClick={() => {
              setSearch("");
              update([...entries, { word: "", reading: "" }]);
            }}
          >
            新增一組
          </button>
          <button type="button" className="secondary" disabled={!lyrics.length} onClick={extract}>從現有字幕擷取讀音</button>
          <label className="sub-dictionary-file">
            匯入字典
            <input
              type="file"
              accept=".txt,.tsv,.csv"
              aria-label="匯入讀音字典"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void importFile(file);
                event.target.value = "";
              }}
            />
          </label>
          <button
            type="button"
            className="secondary"
            disabled={!checked.length}
            onClick={() => {
              update(entries.filter((_, index) => !checked.includes(index)));
              setChecked([]);
            }}
          >
            刪除選取 {checked.length ? `(${checked.length})` : ""}
          </button>
          {!bulk ? (
            <input className="sub-search" aria-label="搜尋讀音字典" placeholder="搜尋詞語或讀音" value={search} onChange={(e) => setSearch(e.target.value)} />
          ) : null}
        </div>

        {bulk ? (
          <>
            <p className="meta">每行一組，例如：世界=せかい。也可以直接貼上試算表中以 Tab 分隔的兩欄。</p>
            <textarea
              aria-label="專案讀音字典"
              rows={8}
              value={value}
              onChange={(e) => {
                onChange(e.target.value);
                setChecked([]);
              }}
            />
          </>
        ) : (
          <div className="sub-dictionary-table">
            <div className="sub-dictionary-row sub-dictionary-head">
              <input
                type="checkbox"
                aria-label="選取全部讀音"
                checked={visible.length > 0 && visible.every(({ index }) => checked.includes(index))}
                onChange={(e) => setChecked(e.target.checked ? visible.map(({ index }) => index) : [])}
              />
              <span>詞語</span>
              <span>讀音</span>
              <span>出現句數</span>
            </div>
            {visible.map(({ entry, index }) => (
              <div className="sub-dictionary-row" key={index} data-testid="subtitle-dictionary-row">
                <input
                  type="checkbox"
                  aria-label={`選取第 ${index + 1} 組讀音`}
                  checked={checked.includes(index)}
                  onChange={(e) =>
                    setChecked((old) => (e.target.checked ? [...old, index] : old.filter((item) => item !== index)))
                  }
                />
                <input
                  aria-label={`第 ${index + 1} 組詞語`}
                  value={entry.word}
                  maxLength={40}
                  onChange={(e) => update(entries.map((item, i) => (i === index ? { ...item, word: e.target.value } : item)))}
                />
                <input
                  aria-label={`第 ${index + 1} 組讀音`}
                  value={entry.reading}
                  maxLength={80}
                  onChange={(e) => update(entries.map((item, i) => (i === index ? { ...item, reading: e.target.value } : item)))}
                />
                <span>{entry.word.trim() ? lyrics.filter((line) => line.text.includes(entry.word.trim())).length : 0}</span>
              </div>
            ))}
            {!visible.length ? <p className="meta">{search ? "找不到符合的讀音。" : "尚無讀音，可新增、擷取或批次貼上。"}</p> : null}
          </div>
        )}

        {message ? <p className="meta" role="status">{message}</p> : null}
        <div className="pm-actions sub-dictionary-footer">
          <span className="meta">套用時會更新所有未鎖定歌詞中相同詞語的讀音。</span>
          <button type="button" disabled={busy} onClick={onApply} data-testid="subtitle-dictionary-apply">
            {lyrics.length ? "套用到全部歌詞" : "保存字典"}
          </button>
        </div>
      </fieldset>
    </div>
  );
}
