'use strict';
// Closing, interrupting and abandoning things at the worst moments.
//
// Workers insert, search and read iterators on one AsyncDatabase while it is
// closed under them. Whatever the timing:
//
//   - nothing crashes or hangs, and only the documented errors come out;
//   - an insert that resolved is there after reopening, and one that rejected
//     is not;
//   - an iterator opened before the close still reads its whole snapshot.
//
// FLATS_STRESS_ROUNDS sets the rounds (default 10), FLATS_STRESS_SEED the first
// seed. Timing doesn't replay from a seed, so a failure may need several rounds
// to come back.

const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const v8 = require('node:v8');
const vm = require('node:vm');
const { setTimeout: sleep, setImmediate: turn } = require('node:timers/promises');
const flats = require('..');

const ROUNDS = Number(process.env.FLATS_STRESS_ROUNDS || 10);
const SEED = Number(process.env.FLATS_STRESS_SEED || 0);
const WORKERS = 8;
const BASE = 300;
const SCHEMA = 'CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR(4), n INT) WITH (capacity = 1000000);';

v8.setFlagsFromString('--expose-gc');
const gc = vm.runInNewContext('gc');

/** mulberry32: small and seeded. */
function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const row = (id) => ({ id, vector: [id % 7, 1, 0, 1], n: id * 3 });
const base = () => Array.from({ length: BASE }, (_, i) => row(i));

/** Only a closed database or an interrupt may stop a call. */
const expected = (e) => e instanceof flats.InterruptedError || (e?.constructor === flats.FlatsError && e.code === 1);

async function inDirectory(body) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'flats-stress-'));
  try {
    await body(path.join(dir, 'db'));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
  }
}

/** Reopen: exactly the base rows and the ones whose insert resolved. */
function check(dbPath, landed, seed) {
  const db = new flats.Database(dbPath);
  try {
    const stored = new Map(db.execute('SELECT id, n FROM t;').rows);
    for (const id of [...Array(BASE).keys(), ...landed]) {
      assert.equal(stored.get(id), id * 3, `seed ${seed}: lost row ${id}`);
      stored.delete(id);
    }
    assert.deepEqual([...stored.keys()], [], `seed ${seed}: rows whose insert rejected`);
  } finally {
    db.close();
  }
}

async function work(db, rng, from, landed) {
  let next = from;
  const below = (n) => Math.floor(rng() * n);
  for (;;) {
    try {
      const what = below(10);
      if (what < 4) {
        const rows = Array.from({ length: 1 + below(20) }, () => row(next++));
        await db.insert('t', rows);
        landed.push(...rows.map((r) => r.id));
      } else if (what < 6) {
        const hits = await db.search('t', [1, 0, 0, 0], { k: 5, returning: ['id', 'n'] });
        assert.equal(hits.length, 5);
        for (const [id, n] of hits) assert.equal(n, id * 3);
      } else if (what < 9) {
        const it = await db.query('SELECT id, n FROM t;', [], { chunkRows: 1 + below(60) });
        const stop = rng() < 0.3 ? below(BASE) : Infinity;
        const seen = new Set();
        for await (const [id, n] of it) {
          assert.equal(n, id * 3);
          seen.add(id);
          if (seen.size > stop) break;
        }
        if (stop === Infinity) for (let i = 0; i < BASE; i++) assert.ok(seen.has(i), `a cursor missed row ${i}`);
      } else if (rng() < 0.3) {
        db.interrupt();
      } else {
        gc();
        await turn();
      }
    } catch (e) {
      if (!expected(e)) throw e;
      if (db.closed) return;
      await turn(); // closing: let it finish
    }
  }
}

describe('lifecycle under stress', { timeout: 120_000 + ROUNDS * 10_000 }, () => {
  test('closing while calls are in flight', async () => {
    for (let seed = SEED; seed < SEED + ROUNDS; seed++) {
      await inDirectory(async (dbPath) => {
        const rng = random(seed);
        const db = await flats.open(dbPath);
        await db.execute(SCHEMA);
        await db.insert('t', base());
        const landed = [];
        const workers = Array.from({ length: WORKERS }, (_, i) => work(db, random(seed * 100 + i), (i + 1) * 100_000, landed));
        const all = Promise.all(workers);
        all.catch(() => {}); // awaited below; the closes come first
        await sleep(rng() * 100);
        await Promise.all(Array.from({ length: 1 + Math.floor(rng() * 3) }, () => db.close()));
        await all;
        check(dbPath, landed, seed);
      });
    }
  });

  test('closing right after starting a burst of calls', async () => {
    // close() waits for calls already made, so every one of them must land.
    for (let seed = SEED; seed < SEED + ROUNDS; seed++) {
      await inDirectory(async (dbPath) => {
        const db = await flats.open(dbPath);
        await db.execute(SCHEMA);
        await db.insert('t', base());
        const ids = Array.from({ length: 30 }, (_, i) => 1000 + i);
        const inserts = ids.map((id) => db.insert('t', [row(id)]));
        const closing = db.close();
        await assert.rejects(db.insert('t', [row(5000)]), expected);
        assert.deepEqual(await Promise.all(inserts), ids.map(() => 1));
        await closing;
        check(dbPath, ids, seed);
      });
    }
  });

  test('a synchronous close with iterators half-read', async () => {
    for (let seed = SEED; seed < SEED + ROUNDS; seed++) {
      await inDirectory(async (dbPath) => {
        const rng = random(seed);
        const db = new flats.Database(dbPath);
        db.execute(SCHEMA);
        db.insert('t', base());
        const its = Array.from({ length: 6 }, () => {
          const it = db.iterate('SELECT id FROM t;', [], { chunkRows: 1 + Math.floor(rng() * 400) });
          const read = Math.floor(rng() * BASE);
          for (let i = 0; i < read; i++) it.next();
          return { it, read };
        });
        db.close();
        assert.throws(() => db.execute('SELECT id FROM t;'), expected);
        for (const { it, read } of its) {
          if (rng() < 0.3) it.close();
          else assert.equal([...it].length, BASE - read);
        }
        check(dbPath, [], seed);
      });
    }
  });

  test('the garbage collector may run while calls are in flight', async () => {
    for (let seed = SEED; seed < SEED + ROUNDS; seed++) {
      await inDirectory(async (dbPath) => {
        const db = await flats.open(dbPath);
        await db.execute(SCHEMA);
        await db.insert('t', base());
        // Nothing but the pending promise holds these iterators.
        const reads = Array.from({ length: 20 }, (_, i) =>
          db.query('SELECT id FROM t;', [], { chunkRows: 1 + i }).then(async (it) => {
            let n = 0;
            for await (const _ of it) n++;
            return n;
          }),
        );
        for (let i = 0; i < 20; i++) {
          gc();
          await turn();
        }
        assert.deepEqual(await Promise.all(reads), reads.map(() => BASE));
        await db.close();
        check(dbPath, [], seed);
      });
    }
  });

  test('closing an iterator while it reads', async () => {
    await inDirectory(async (dbPath) => {
      const db = await flats.open(dbPath);
      await db.execute(SCHEMA);
      await db.insert('t', Array.from({ length: 20_000 }, (_, i) => row(i)));
      for (let i = 0; i < 100; i++) {
        const it = await db.query('SELECT id, n FROM t;', [], { chunkRows: 10_000 });
        for (let r = 0; r < 10_000; r++) await it.next();
        const read = it.next(); // the second chunk
        if (i % 2) await turn();
        it.close();
        assert.deepEqual(await read, { value: undefined, done: true });
        assert.deepEqual(await it.next(), { value: undefined, done: true });
      }
      await db.close();
    });
  });
});
