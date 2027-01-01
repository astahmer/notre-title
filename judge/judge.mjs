#!/usr/bin/env node
// Blind judge for chat titles. Node 20+, no dependencies.
//
//   node judge/judge.mjs out.json agent=data/titles/agent.jsonl mine=my-titles.jsonl [name=file.jsonl ...]
//
// For every message of data/test.jsonl, a judge model scores each title 0–10 without knowing which
// model wrote it; the order of the titles is shuffled per message. Messages go 20 to a call.
// The judge is any command that reads a prompt on stdin and prints the answer on stdout:
//   JUDGE_CMD='claude -p --model haiku'   (the default; uses your own Claude CLI sign-in)
//   JUDGE_CMD='llm -m gpt-4o-mini'                   (any CLI works)
// Compare models only inside one run: judges disagree on raw scores, rarely on the order. Report each
// model's mean as a share of a strong reference (here the "agent" titles) in the same run.
import { readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'

const [, , out, ...named] = process.argv
if (!out || named.length < 2 || named.length > 8 || !named.every((x) => /^[\w-]+=.+\.jsonl$/.test(x))) {
  console.error('usage: node judge/judge.mjs out.json name=titles.jsonl name2=titles2.jsonl [... up to 8]')
  process.exit(2)
}
const TEST = process.env.TEST ?? new URL('../data/test.jsonl', import.meta.url).pathname
const CMD = process.env.JUDGE_CMD ?? 'claude -p --model haiku'
const jsonl = (f) => readFileSync(f, 'utf8').trim().split('\n').map((l) => JSON.parse(l))
const rows = jsonl(TEST)
const titles = Object.fromEntries(named.map((x) => x.split('=')).map(([n, f]) => [n, new Map(jsonl(f).map((r) => [r.id, r.title]))]))
const names = Object.keys(titles)
for (const n of names) for (const r of rows) if (!titles[n].has(r.id)) throw new Error(`${n} has no title for ${r.id}`)

const letters = [...'ABCDEFGH'].slice(0, names.length)
const hash = (s) => createHash('sha256').update(s).digest('hex')
const order = (id) => names.map((n) => [hash(id + n), n]).sort().map((x) => x[1])
const prompt =
  readFileSync(new URL('prompt.txt', import.meta.url), 'utf8')
    .replace('{LETTERS}', `${letters.slice(0, -1).join(', ')} and ${letters.at(-1)}`)
    .replace('{COUNT}', String(letters.length))
    .replace('{SHAPE}', letters.map((k) => `"${k}":number`).join(',')) + '\n\n'

const ask = (p) =>
  new Promise((done) => {
    const [bin, ...args] = CMD.split(' ')
    const c = spawn(bin, args, { stdio: ['pipe', 'pipe', 'ignore'] })
    let o = ''
    c.stdout.on('data', (d) => (o += d))
    c.on('close', () => done(o))
    c.stdin.end(p)
  })
const parse = (o) => JSON.parse(o.slice(o.indexOf('['), o.lastIndexOf(']') + 1))

const lots = []
for (let i = 0; i < rows.length; i += 20) lots.push(rows.slice(i, i + 20))
const marks = []
let failed = 0
const worker = async () => {
  for (let lot; (lot = lots.shift()); ) {
    const items = lot.map((r, i) => ({ id: i, message: r.text, ...Object.fromEntries(letters.map((k, j) => [k, titles[order(r.id)[j]].get(r.id)])) }))
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const got = parse(await ask(prompt + JSON.stringify(items, null, 1))).filter((x) => lot[x.id] && letters.every((k) => Number.isFinite(x[k])))
        if (new Set(got.map((x) => x.id)).size !== lot.length) throw new Error('incomplete')
        for (const x of got) {
          const r = lot[x.id], o = order(r.id)
          marks.push({ id: r.id, kind: r.kind, lang: r.lang, ...Object.fromEntries(letters.map((k, j) => [o[j], x[k]])) })
        }
        break
      } catch {
        failed++
      }
    }
  }
}
await Promise.all([worker(), worker(), worker()])
writeFileSync(out, JSON.stringify(marks, null, 1))

const mean = (q, n) => q.reduce((s, x) => s + x[n], 0) / q.length
const ref = names[0]
for (const [label, q] of [['all', marks], ['person', marks.filter((x) => x.kind === 'person')], ['brief', marks.filter((x) => x.kind === 'brief')], ['not English', marks.filter((x) => x.lang !== 'en')]])
  if (q.length) console.log(label, q.length, Object.fromEntries(names.map((n) => [n, mean(q, n).toFixed(2)])))
for (const n of names) {
  const bad = marks.filter((x) => x[n] <= 3).length / marks.length
  console.log(n, `share of ${ref} ${(mean(marks, n) / mean(marks, ref)).toFixed(3)}`, `3 or less ${(100 * bad).toFixed(0)} %`)
}
console.log('marked', marks.length, 'of', rows.length, 'failed calls', failed)
