'use strict';
// The cases every SDK shares (sdk/conformance), through Database and through
// the Promise API.

const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const flats = require('..');

const SDK = 'node';

// -- the format (sdk/conformance/README.md) -----------------------------------

const ESCAPES = { '\\': '\\', t: '\t', n: '\n', r: '\r', 0: '\0' };

const unescape = (s) =>
  s.replace(/\\(?:u\{([0-9a-f]+)\}|(.))/g, (_, hex, c) => (hex ? String.fromCodePoint(parseInt(hex, 16)) : ESCAPES[c]));

const number = (s) => ({ nan: NaN, inf: Infinity, '-inf': -Infinity })[s] ?? Number(s);

/** `{ kind, value }`: the kind is what tells an INT from a FLOAT here. */
function parseValue(field) {
  const kind = field[0];
  const rest = field.slice(2);
  switch (kind) {
    case 'i':
      return { kind, value: BigInt(rest) };
    case 'f':
      return { kind, value: number(rest) };
    case 't':
      return { kind, value: unescape(rest) };
    case 'v':
      return { kind, value: Float32Array.from(rest ? rest.split(',').map(number) : []) };
    default:
      throw new Error(`unknown kind of value: ${field}`);
  }
}

/** The value as a program would pass it: a number wherever one is exact. */
function input(field) {
  const { kind, value } = parseValue(field);
  return kind === 'i' && BigInt(Number.MIN_SAFE_INTEGER) <= value && value <= BigInt(Number.MAX_SAFE_INTEGER)
    ? Number(value)
    : value;
}

function parse(file) {
  const cases = [];
  let pending = null;
  fs.readFileSync(file, 'utf8').split('\n').forEach((raw, i) => {
    const line = raw.replace(/\r$/, '');
    if (line === '' || line.startsWith('#')) return;
    const f = line.split('\t');
    const last = cases.at(-1);
    switch (f[0]) {
      case 'case':
        cases.push({ name: f[1], skip: {}, known: {}, steps: [] });
        break;
      case 'skip':
      case 'known':
        last[f[0]][f[1]] = f[2];
        break;
      case '+':
        pending.rows.push(f.slice(1));
        break;
      case '|':
        last.steps.at(-1).want.rows.push(f.slice(1).map(parseValue));
        break;
      case '=': {
        const want = { is: f[1] };
        if (want.is === 'count') want.count = Number(f[2]);
        if (want.is === 'error') want.error = f[2];
        if (want.is === 'rows') Object.assign(want, { columns: f.slice(2), rows: [] });
        last.steps.push({ ...pending, want });
        pending = null;
        break;
      }
      default:
        assert.equal(pending, null, `line ${i + 1}: the operation before has no \`=\``);
        pending = { line: i + 1, op: f, rows: [] };
    }
  });
  assert.equal(pending, null, 'the last operation has no `=`');
  return cases;
}

function files() {
  const from = process.env.FLATS_CONFORMANCE || path.join(__dirname, '..', '..', 'conformance', 'cases.txt');
  if (!fs.statSync(from).isDirectory()) return [from];
  const found = fs.readdirSync(from).filter((n) => n.endsWith('.txt')).sort();
  assert.ok(found.length, `no .txt files in ${from}`);
  return found.map((n) => path.join(from, n));
}

// -- running ------------------------------------------------------------------

const rowsOf = (columns, rows) => (columns.length ? { is: 'rows', columns: [...columns], rows } : { is: 'ok' });

/** Both APIs have the same methods; `await` takes a value or a promise. */
const APIS = {
  Database: {
    open: (dir) => new flats.Database(dir),
    async stream(db, sql, params, options) {
      const it = db.iterate(sql, params, options);
      return rowsOf(it.columns, [...it]);
    },
  },
  AsyncDatabase: {
    open: (dir) => flats.open(dir),
    async stream(db, sql, params, options) {
      const it = await db.query(sql, params, options);
      const rows = [];
      for await (const row of it) rows.push(row);
      return rowsOf(it.columns, rows);
    },
  },
};

async function run(state, api, { op, rows }) {
  const [name, ...a] = op;
  const { db } = state;
  switch (name) {
    case 'exec': {
      const r = await db.execute(unescape(a[0]), a.slice(1).map(input));
      return rowsOf(r.columns, r.rows);
    }
    case 'query':
      return api.stream(db, unescape(a[1]), a.slice(2).map(input), { chunkRows: Number(a[0]) });
    case 'search': {
      const [collection, k, where, returning, vector, ...params] = a;
      const r = await db.search(collection, input(vector), {
        k: Number(k),
        where: where === '-' ? undefined : unescape(where),
        returning: returning === '-' ? undefined : returning.split(','),
        params: params.map(input),
      });
      return rowsOf(r.columns, r.rows);
    }
    case 'insert':
    case 'upsert': {
      const [collection, ...columns] = a;
      const objects = rows.map((row) =>
        Object.fromEntries(columns.map((c, i) => [c, row[i]]).filter(([, v]) => v !== '_').map(([c, v]) => [c, input(v)])),
      );
      return { is: 'count', count: await db[name](collection, objects) };
    }
    case 'get': {
      const row = await db.get(a[0], input(a[1]));
      return row === null ? { is: 'none' } : rowsOf(Object.keys(row), [Object.values(row)]);
    }
    case 'delete':
      await db.delete(a[0], input(a[1]));
      return { is: 'ok' };
    case 'collections': {
      const all = await db.collections();
      return {
        is: 'rows',
        columns: ['name', 'dimension', 'capacity', 'rows', 'primary_key'],
        rows: all.map((c) => [c.name, c.dimension, c.capacity, c.rows, c.primaryKey]),
      };
    }
    case 'describe': {
      const { columns } = await db.describe(a[0]);
      return {
        is: 'rows',
        columns: ['column', 'type', 'primary_key'],
        rows: columns.map((c) => [c.name, c.type, Number(c.primaryKey)]),
      };
    }
    case 'reopen':
      await db.close();
      state.db = await api.open(state.path);
      return { is: 'ok' };
    case 'backup': {
      const copy = path.join(state.dir, `backup-${++state.backups}`);
      await db.backup(copy);
      await db.close();
      state.path = copy;
      state.db = await api.open(copy);
      return { is: 'ok' };
    }
    default:
      throw new Error(`unknown operation ${name}`);
  }
}

function kindOf(e) {
  if (e instanceof flats.QueryError) return 'query';
  if (e instanceof flats.EngineError) return 'engine';
  if (e instanceof flats.InvalidArgumentError || e instanceof TypeError || e instanceof RangeError) return 'invalid';
  throw e;
}

function sameCell(got, { kind, value }) {
  if (kind === 'i') {
    // A number up to 2^53, exactly; a BigInt beyond.
    return typeof got === 'bigint' ? got === value && !Number.isSafeInteger(Number(value)) : Number.isSafeInteger(got) && BigInt(got) === value;
  }
  if (kind !== 'v') return Object.is(got, value);
  return typeof got === 'object' && got.length === value.length && value.every((x, i) => Object.is(got[i], x));
}

function matches(got, want) {
  if (got.is !== want.is || got.count !== want.count || got.error !== want.error) return false;
  if (want.is !== 'rows') return true;
  return (
    got.columns.join() === want.columns.join() &&
    got.rows.length === want.rows.length &&
    want.rows.every((row, r) => row.length === got.rows[r].length && row.every((cell, c) => sameCell(got.rows[r][c], cell)))
  );
}

/** What went wrong, or null. */
async function failure(api, { steps }) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'flats-conformance-'));
  const state = { dir, path: path.join(dir, 'db'), backups: 0 };
  state.db = await api.open(state.path);
  try {
    for (const step of steps) {
      let got;
      try {
        got = await run(state, api, step);
      } catch (e) {
        got = { is: 'error', error: kindOf(e) };
      }
      if (!matches(got, step.want)) {
        const show = (x) => require('node:util').inspect(x, { depth: 5, breakLength: Infinity });
        return `line ${step.line}: ${step.op.join(' ')}\n  want ${show(step.want)}\n  got  ${show(got)}`;
      }
    }
    return null;
  } finally {
    await state.db.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

for (const [name, api] of Object.entries(APIS)) {
  describe(`conformance: ${name}`, () => {
    for (const file of files()) {
      for (const c of parse(file)) {
        if (SDK in c.skip) continue;
        test(`${path.basename(file)}: ${c.name}`, async () => {
          const why = await failure(api, c);
          if (SDK in c.known) assert.notEqual(why, null, `passes now: remove its \`known ${SDK}\` line`);
          else assert.equal(why, null, why);
        });
      }
    }
  });
}
