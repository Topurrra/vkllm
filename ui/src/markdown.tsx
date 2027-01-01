import { useMemo, useState } from 'preact/hooks';
import type { ComponentChildren } from 'preact';
import { IconCheck, IconCopy, IconDownload, IconWrap } from './icons';

function isSafeUrl(url: string): boolean {
  const t = url.trim().toLowerCase();
  return t.startsWith('https://') || t.startsWith('http://') || t.startsWith('mailto:');
}

const KW_COMMON = new Set([
  'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'break', 'continue', 'return',
  'const', 'let', 'var', 'function', 'class', 'struct', 'enum', 'typedef', 'static',
  'void', 'int', 'float', 'double', 'char', 'bool', 'size_t', 'uint8_t', 'uint32_t',
  'uint64_t', 'int32_t', 'int64_t', 'auto', 'inline', 'extern', 'sizeof', 'NULL',
  'nullptr', 'true', 'false', 'None', 'True', 'False', 'def', 'import', 'from', 'as',
  'export', 'default', 'async', 'await', 'try', 'catch', 'finally', 'throw', 'new',
  'interface', 'type', 'pub', 'fn', 'mut', 'impl', 'match', 'use', 'mod', 'package',
  'func', 'defer', 'go', 'select', 'SELECT', 'FROM', 'WHERE', 'INSERT', 'UPDATE',
  'DELETE', 'CREATE', 'TABLE', 'JOIN', 'ORDER', 'GROUP', 'BY', 'LIMIT', 'AND', 'OR',
]);

function highlightCode(code: string, lang: string): ComponentChildren[] {
  if (code.length > 32000) return [code];
  const l = lang.toLowerCase();
  const isHashComment = l === 'python' || l === 'py' || l === 'bash' || l === 'sh' || l === 'powershell' || l === 'ps1' || l === 'yaml' || l === 'toml';
  const out: ComponentChildren[] = [];
  let i = 0;
  let key = 0;
  const n = code.length;
  while (i < n) {
    const ch = code[i];
    if (ch === '/' && code[i + 1] === '/') {
      const end = code.indexOf('\n', i);
      const j = end < 0 ? n : end;
      out.push(<span class="tok-cm" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if (ch === '/' && code[i + 1] === '*') {
      const end = code.indexOf('*/', i + 2);
      const j = end < 0 ? n : end + 2;
      out.push(<span class="tok-cm" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if (isHashComment && ch === '#') {
      const end = code.indexOf('\n', i);
      const j = end < 0 ? n : end;
      out.push(<span class="tok-cm" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if (!isHashComment && ch === '#' && (i === 0 || code[i - 1] === '\n')) {
      const end = code.indexOf('\n', i);
      const j = end < 0 ? n : end;
      out.push(<span class="tok-pp" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') {
      let j = i + 1;
      while (j < n && code[j] !== ch) {
        if (code[j] === '\\') j++;
        j++;
      }
      if (j < n) j++;
      out.push(<span class="tok-st" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if ((ch >= '0' && ch <= '9') && (i === 0 || !/[A-Za-z0-9_]/.test(code[i - 1]))) {
      let j = i + 1;
      while (j < n && /[0-9a-fA-FxX._eE]/.test(code[j])) j++;
      out.push(<span class="tok-nu" key={key++}>{code.slice(i, j)}</span>);
      i = j;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_]/.test(code[j])) j++;
      const word = code.slice(i, j);
      if (KW_COMMON.has(word)) {
        out.push(<span class="tok-kw" key={key++}>{word}</span>);
      } else if (code[j] === '(') {
        out.push(<span class="tok-fn" key={key++}>{word}</span>);
      } else {
        out.push(word);
      }
      i = j;
      continue;
    }
    let j = i + 1;
    while (j < n && !/[A-Za-z0-9_"'`/#]/.test(code[j])) j++;
    out.push(code.slice(i, j));
    i = j;
  }
  return out;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const [wrap, setWrap] = useState(false);
  const lines = code.split('\n').length;
  const tokens = useMemo(() => highlightCode(code, lang), [code, lang]);

  function onCopy() {
    navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    }).catch(() => {});
  }

  function onDownload() {
    const ext = lang.replace(/[^a-z0-9]/gi, '').toLowerCase() || 'txt';
    const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `snippet.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <div class="code-card">
      <div class="code-head">
        <span class="code-lang">{lang || 'text'}</span>
        <span class="code-meta num">{lines} {lines === 1 ? 'line' : 'lines'}</span>
        <div class="code-actions">
          <button
            type="button"
            class={`btn-icon-sm ${wrap ? 'active' : ''}`}
            onClick={() => setWrap((w) => !w)}
            aria-label="Toggle line wrap"
            aria-pressed={wrap}
            title="Toggle wrap"
          >
            <IconWrap size={14} />
          </button>
          <button
            type="button"
            class="btn-icon-sm"
            onClick={onDownload}
            aria-label="Download code snippet"
            title="Download"
          >
            <IconDownload size={14} />
          </button>
          <button
            type="button"
            class={`btn-ghost-sm ${copied ? 'copied' : ''}`}
            onClick={onCopy}
          >
            <span class="swap-ico">
              {copied ? <IconCheck size={14} /> : <IconCopy size={14} />}
            </span>
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
      </div>
      <pre class={wrap ? 'code-pre wrap' : 'code-pre'}>
        <code>{tokens}</code>
      </pre>
    </div>
  );
}

function renderInline(text: string): ComponentChildren[] {
  const nodes: ComponentChildren[] = [];
  const re = /(`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|~~[^~\n]+~~|\[([^\]]+)\]\(([^)\s]+)\))/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let key = 0;
  while ((m = re.exec(text)) !== null) {
    if (m[0].length === 0) {
      re.lastIndex++;
      continue;
    }
    if (m.index > last) nodes.push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('`')) {
      nodes.push(<code class="ic" key={key++}>{tok.slice(1, -1)}</code>);
    } else if (tok.startsWith('**') || tok.startsWith('__')) {
      nodes.push(<strong key={key++}>{renderInline(tok.slice(2, -2))}</strong>);
    } else if (tok.startsWith('~~')) {
      nodes.push(<del key={key++}>{renderInline(tok.slice(2, -2))}</del>);
    } else if (tok.startsWith('*')) {
      nodes.push(<em key={key++}>{renderInline(tok.slice(1, -1))}</em>);
    } else if (tok.startsWith('[')) {
      const label = m[2];
      const href = m[3];
      if (isSafeUrl(href)) {
        nodes.push(
          <a key={key++} href={href} target="_blank" rel="noopener noreferrer">
            {label}
          </a>,
        );
      } else {
        nodes.push(label);
      }
    }
    last = m.index + tok.length;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((c) => c.trim());
}

function isTableSep(line: string): boolean {
  const t = line.trim();
  return t.includes('|') && /^[\s|:-]+$/.test(t) && t.includes('-');
}

function matchHeading(line: string): { level: number; text: string } | null {
  const m = /^\s*(#{1,6})(?:\s+(.*)|\s*)$/.exec(line);
  if (!m) return null;
  return { level: m[1].length, text: m[2] || '' };
}

function isThematicBreak(line: string): boolean {
  return /^\s*(\*{3,}|-{3,}|_{3,})\s*$/.test(line);
}

export function MarkdownView({ text }: { text: string }) {
  const blocks = useMemo(() => {
    const out: ComponentChildren[] = [];
    const lines = text.replace(/\r\n/g, '\n').split('\n');
    let i = 0;
    let key = 0;

    while (i < lines.length) {
      const startI = i;
      const line = lines[i];

      if (line.trimStart().startsWith('```')) {
        const fenceIndent = line.indexOf('```');
        const lang = line.slice(fenceIndent + 3).trim().split(/\s+/)[0] || '';
        i++;
        const codeLines: string[] = [];
        while (i < lines.length && !lines[i].trimStart().startsWith('```')) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        out.push(<CodeBlock key={key++} lang={lang} code={codeLines.join('\n')} />);
        continue;
      }

      if (!line.trim()) {
        i++;
        continue;
      }

      const hm = matchHeading(line);
      if (hm) {
        const lvl = hm.level;
        const content = hm.text ? renderInline(hm.text) : '';
        if (lvl === 1) out.push(<h1 key={key++}>{content}</h1>);
        else if (lvl === 2) out.push(<h2 key={key++}>{content}</h2>);
        else if (lvl === 3) out.push(<h3 key={key++}>{content}</h3>);
        else out.push(<h4 key={key++}>{content}</h4>);
        i++;
        continue;
      }

      if (isThematicBreak(line)) {
        out.push(<hr key={key++} />);
        i++;
        continue;
      }

      if (line.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const head = splitTableRow(line);
        i += 2;
        const rows: string[][] = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          rows.push(splitTableRow(lines[i]));
          i++;
        }
        out.push(
          <div class="md-table-wrap" key={key++}>
            <table>
              <thead>
                <tr>
                  {head.map((c, ci) => <th key={ci}>{renderInline(c)}</th>)}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, ri) => (
                  <tr key={ri}>
                    {head.map((_, ci) => <td key={ci}>{renderInline(r[ci] || '')}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>,
        );
        continue;
      }

      if (line.trimStart().startsWith('>')) {
        const qLines: string[] = [];
        while (i < lines.length && lines[i].trimStart().startsWith('>')) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ''));
          i++;
        }
        out.push(
          <blockquote key={key++}>
            {qLines.map((ql, qi) => <p key={qi}>{renderInline(ql)}</p>)}
          </blockquote>,
        );
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items: string[] = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
          i++;
        }
        out.push(
          <ul key={key++}>
            {items.map((it, idx) => <li key={idx}>{renderInline(it)}</li>)}
          </ul>,
        );
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items: string[] = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
          i++;
        }
        out.push(
          <ol key={key++}>
            {items.map((it, idx) => <li key={idx}>{renderInline(it)}</li>)}
          </ol>,
        );
        continue;
      }

      const pLines: string[] = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trimStart().startsWith('```') &&
        !matchHeading(lines[i]) &&
        !isThematicBreak(lines[i]) &&
        !lines[i].trimStart().startsWith('>') &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !(lines[i].includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pLines.push(lines[i]);
        i++;
      }
      if (pLines.length === 0) {
        pLines.push(lines[i]);
        i++;
      }
      out.push(
        <p key={key++}>
          {pLines.map((pl, pi) => (
            <>
              {pi > 0 && <br />}
              {renderInline(pl)}
            </>
          ))}
        </p>,
      );
      if (i <= startI) i = startI + 1;
    }
    return out;
  }, [text]);

  return <div class="md-body">{blocks}</div>;
}
