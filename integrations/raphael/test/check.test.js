const test = require('node:test'),
  assert = require('node:assert/strict'),
  fs = require('node:fs/promises'),
  os = require('node:os'),
  path = require('node:path'),
  http = require('node:http');
const { scope, definitions } = require('../tools'),
  { research, probe } = require('../engine');
test('workspace tools, ignored source, bad paths and links', async (t) => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'raphael-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  await fs.mkdir(dir + '/upstream');
  await fs.writeFile(dir + '/upstream/code.lua', 'a\nb\nhello');
  await fs.writeFile(dir + '/.gitignore', 'upstream');
  await fs.writeFile(dir + '/secret.json', 'danger');
  await fs.symlink(dir + '/upstream', dir + '/link');
  const run = scope(dir, new AbortController().signal);
  assert.equal(definitions.length, 4);
  assert.equal(await run('list_dir', { path: '.' }), 'upstream/');
  assert.equal(await run('file_search', { query: 'code' }), 'upstream/code.lua');
  assert.equal(await run('grep_search', { query: 'hello' }), 'upstream/code.lua:3 hello');
  assert.equal(
    await run('grep_search', { path: 'upstream/code.lua', query: 'HELLO' }),
    'upstream/code.lua:3 hello',
  );
  assert.match(await run('grep_search', { path: 'link/code.lua', query: 'hello' }), /refused/);
  assert.match(
    await run('read_file', { path: 'upstream/code.lua', startLine: 2, endLine: 2 }),
    /\n2 b$/,
  );
  for (const p of ['link/code.lua', '../code.lua', '/etc/passwd', '.gitignore', 'secret.json'])
    assert.match(await run('read_file', { path: p }), /refused/);
});
async function server(t, fn) {
  const s = http.createServer(async (req, res) => {
    let raw = '';
    for await (const c of req) raw += c;
    if (req.method === 'GET') {
      res.end('{"data":[{"id":"Millet"}]}');
      return;
    }
    fn(JSON.parse(raw), res);
  });
  await new Promise((resolve) => s.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    s.closeAllConnections();
    s.close();
  });
  return ['127.0.0.1', s.address().port, 'test'];
}
function reply(r, deltas, finish = 'stop') {
  for (const d of deltas)
    r.write('data: ' + JSON.stringify({ choices: [{ delta: d }] }) + '\r\n\r\n');
  r.end(
    'data: ' +
      JSON.stringify({
        choices: [{ delta: {}, finish_reason: finish }],
        timings: { prompt_n: 100, cache_n: 300, predicted_n: 4 },
      }) +
      '\n\ndata: [DONE]\n\n',
  );
}
const opts = (conn) => ({
  conn,
  history: [],
  question: 'check',
  signal: new AbortController().signal,
  emit: () => {},
});
const call = (name, args, id = 'x') => ({
  tool_calls: [{ index: 0, id, function: { name, arguments: args } }],
});
test('discovery, split tool call, cache telemetry and hidden reasoning', async (t) => {
  let step = 0;
  const out = [];
  const conn = await server(t, (p, r) => {
    assert.equal(p.tools.length, 4);
    if (!step++)
      reply(
        r,
        [{ reasoning_content: 'private' }, call('read_', '{"pa'), call('file', 'th":"a.lua"}', '')],
        'tool_calls',
      );
    else {
      assert.equal(p.messages.at(-1).content, 'OK');
      reply(r, [{ content: 'yes' }]);
    }
  });
  await probe(conn, new AbortController().signal);
  const history = await research({
    ...opts(conn),
    emit: (e) => out.push(e),
    read: async (n, a) => {
      assert.equal(n, 'read_file');
      assert.equal(a.path, 'a.lua');
      return 'OK';
    },
  });
  assert.equal(step, 2);
  assert.equal(history.length, 4);
  assert.equal(out.at(-1).stat.reuse, 75);
  assert(!JSON.stringify([out, history]).includes('private'));
});
test('tools off blocks tool requests', async (t) => {
  const conn = await server(t, (p, r) => {
    assert(!p.tools);
    reply(r, [call('read_file', '{}')], 'tool_calls');
  });
  await assert.rejects(research(opts(conn)), /limit/);
});
test('undeclared tools never dispatch', async (t) => {
  const conn = await server(t, (p, r) => reply(r, [call('terminal', '{}')], 'tool_calls'));
  await assert.rejects(research({ ...opts(conn), read: () => assert.fail() }), /Blocked/);
});
test('abort', async (t) => {
  const c = new AbortController(),
    conn = await server(t, () => c.abort());
  await assert.rejects(research({ ...opts(conn), signal: c.signal }), { name: 'AbortError' });
});
test('truncation and reasoning-only errors', async (t) => {
  let i = 0;
  const conn = await server(t, (p, r) =>
    reply(r, [{ reasoning: 'private' }], i++ ? 'length' : 'stop'),
  );
  await assert.rejects(research(opts(conn)), /Only reasoning/);
  await assert.rejects(research(opts(conn)), /limit/);
});
test('3+2+2+1 calls, fragmented text tool request, bounded synthesis', async (t) => {
  let n = 0,
    reads = 0;
  const events = [],
    requests = [];
  const conn = await server(t, (p, r) => {
    requests.push(p);
    const size = [3, 2, 2, 1][n++];
    if (size)
      return reply(
        r,
        [
          {
            tool_calls: Array.from({ length: size }, (_, i) => ({
              ...call('read_file', JSON.stringify({ path: n + '-' + i + '.lua' }), 'id' + n + i)
                .tool_calls[0],
              index: i,
            })),
          },
        ],
        'tool_calls',
      );
    if (n === 5)
      return reply(r, [
        { content: '  <to' },
        { content: 'ol_call>\n<function=read_file>\n</function></tool_call>' },
      ]);
    reply(r, [{ content: 'Insufficient evidence.' }]);
  });
  const turn = await research({
    ...opts(conn),
    emit: (e) => events.push(e),
    read: async () => 'evidence ' + ++reads,
  });
  assert.equal(reads, 8);
  assert.equal(turn.at(-1).content, 'Insufficient evidence.');
  assert.equal(n, 6);
  assert(!requests[4].tools && !requests[5].tools);
  assert.match(requests[4].messages[0].content, /closed/);
  assert.match(JSON.stringify(requests[5]), /evidence 8/);
  assert(!JSON.stringify([events, turn]).includes('<tool_call>'));
});
test('persistent markup fails visibly without dispatch or endless retry', async (t) => {
  let n = 0;
  const conn = await server(t, (p, r) => {
    n++;
    reply(r, [{ content: '<tool_call>bad</tool_call>' }]);
  });
  await assert.rejects(research({ ...opts(conn), read: () => assert.fail() }), /No answer/);
  assert.equal(n, 2);
});
test('quoted tags in normal explanations survive', async (t) => {
  const msg = 'The tag `<tool_call>` is text.';
  const conn = await server(t, (p, r) => reply(r, [{ content: msg }]));
  assert.equal((await research(opts(conn))).at(-1).content, msg);
});
