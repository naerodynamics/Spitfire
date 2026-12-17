const test = require('node:test'),
  assert = require('node:assert/strict');
const { shelf, resume } = require('../sessions');
const db = new Map();
const state = {
  get: (k, d) => (db.has(k) ? structuredClone(db.get(k)) : d),
  update: async (k, v) => (v === undefined ? db.delete(k) : db.set(k, structuredClone(v))),
};
const turn = [
  { role: 'user', content: 'Q' },
  { role: 'tool', content: 'PRIVATE RAW RESULT' },
  { role: 'assistant', content: 'A' },
];
test('save, reload, scope isolation, autosave and deletion', async () => {
  const saved = await shelf(state, 'A').save([turn], false, 'One');
  const store = shelf(state, 'A');
  assert.equal(shelf(state, 'B').list().length, 0);
  const r = store.list()[0];
  assert.equal(r.mode, false);
  assert(!JSON.stringify(r).includes('PRIVATE'));
  assert.deepEqual(resume(r).history, [[turn[0], turn[2]]]);
  assert.equal(resume(r).events.at(-1).restored, true);
  await store.save([turn, turn], false, 'One', saved.id);
  assert.equal(store.list().length, 1);
  assert.equal(store.list()[0].turns.length, 2);
  await store.remove(saved.id);
  assert.equal(store.list().length, 0);
  await assert.rejects(store.save([turn], false, 'One', saved.id), /missing/);
});
test('capacity guard preserves existing sessions', async () => {
  const store = shelf(state, 'C');
  for (let i = 0; i < 20; i++) await store.save([turn], true, String(i));
  await assert.rejects(store.save([turn], true, 'Overflow'), /20/);
  assert.equal(store.list().length, 20);
});
