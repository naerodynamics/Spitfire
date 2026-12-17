'use strict';
const { randomUUID, createHash } = require('node:crypto');
function shelf(storage, root) {
  const key = 'raphael.sessions.v1.' + createHash('sha256').update(root).digest('hex');
  function list() {
    return storage.get(key, []);
  }
  async function save(history, mode, title, id) {
    const rows = list();
    if (id && !rows.some((r) => r.id === id))
      throw Error('Session missing. Save as a new session.');
    if (!id && rows.length >= 20) throw Error('20 sessions saved. Delete one to make space.');
    if (!history.length) throw Error('Complete a turn before saving.');
    const turns = history.map((turn) => [turn[0].content, turn.at(-1).content]);
    const record = {
      id: id || randomUUID(),
      title: title.slice(0, 80),
      mode,
      updated: Date.now(),
      turns,
    };
    if (Buffer.byteLength(JSON.stringify(record)) > 160000)
      throw Error('This session exceeds the local save limit.');
    await storage.update(key, [record, ...rows.filter((r) => r.id !== id)]);
    return record;
  }
  async function remove(id) {
    const rows = list().filter((r) => r.id !== id);
    await storage.update(key, rows.length ? rows : undefined);
  }
  return { list, save, remove };
}
function resume(record) {
  const history = [],
    events = [];
  for (const [user, delta] of record.turns) {
    history.push([
      { role: 'user', content: user },
      { role: 'assistant', content: delta },
    ]);
    events.push({ user }, { delta }, { restored: true });
  }
  return { history, events };
}
module.exports = { shelf, resume };
