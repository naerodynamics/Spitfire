'use strict';
const v = require('vscode'),
  fs = require('node:fs'),
  path = require('node:path'),
  crypto = require('node:crypto');
const { research, probe } = require('./engine'),
  { scope } = require('./tools');
const presets = {
  'Container · Thinking': ['millet4-thinking', 17013],
  'Container · Standard': ['millet4-vscode', 17012],
  'Host · Thinking': ['127.0.0.1', 17013],
  'Host · Standard': ['127.0.0.1', 17012],
};
const { shelf, resume } = require('./sessions');
function activate(ctx) {
  let active,
    managing = false;
  let view,
    work,
    history = [],
    events = [],
    mode = true,
    bridge = ctx.globalState.get('bridge');
  if (!Object.hasOwn(presets, bridge))
    bridge = v.env.remoteName ? 'Container · Thinking' : 'Host · Thinking';
  const root = () => v.workspace.workspaceFolders?.[0];
  const send = (e) => view?.webview.postMessage(e);
  const state = () =>
    send({
      state: {
        bridge,
        mode,
        busy: !!work || managing,
        saved: active?.title,
        root: root()?.name || 'No folder',
      },
    });
  function reset() {
    active = undefined;
    history = [];
    events = [];
    send({ clear: true });
    state();
  }
  function emit(e) {
    if (e.delta && events.at(-1)?.delta) events.at(-1).delta += e.delta;
    else events.push({ ...e });
    send(e);
  }
  const slot = () => 'naero.raphael.' + bridge.split(' ')[0];
  async function key() {
    const target = slot();
    const token = await v.window.showInputBox({
      title: 'Millet bridge key',
      prompt: 'Saved in VS Code SecretStorage for this bridge pair',
      password: true,
      ignoreFocusOut: true,
      validateInput: (s) =>
        /^[a-zA-Z0-9_-]{48}$/.test(s.trim()) ? undefined : 'Expected a 48-character Millet key.',
    });
    if (token) {
      await ctx.secrets.store(target, token.trim());
      send({ status: 'Key saved. Test the bridge.' });
    }
  }
  async function choose() {
    const pick = await v.window.showQuickPick(Object.keys(presets), {
      title: 'Millet bridge · changing starts a fresh chat',
    });
    if (pick && !work && pick !== bridge) {
      bridge = pick;
      reset();
      await ctx.globalState.update('bridge', pick);
    }
  }
  const storage = () => shelf(ctx.workspaceState, root().uri.toString());
  async function sessions() {
    if (!root()) return send({ status: 'Open a workspace to save sessions.' });
    managing = true;
    state();
    const folder = root();
    try {
      const store = storage(),
        rows = store.list();
      const actions = [
        {
          label: '$(save) Save as new session',
          description: 'Enable autosave for this chat',
          save: true,
        },
        ...rows.map((row) => ({
          label: row.title,
          description: row.turns.length + ' turns · ' + new Date(row.updated).toLocaleString(),
          row,
        })),
      ];
      const choice = await v.window.showQuickPick(actions, {
        title: 'Raphael · workspace sessions',
        placeHolder: 'Save this chat or choose a saved session',
      });
      if (!choice || root() !== folder) return;
      if (choice.save) {
        if (!history.length) return send({ status: 'Complete a turn before saving.' });
        const title = await v.window.showInputBox({
          title: 'Save and autosave completed prompts and replies in local workspace storage',
          prompt: 'Includes pasted selections. Plain text. Tool results excluded.',
          value: history[0][0].content.replace(/\s+/g, ' ').slice(0, 60),
          validateInput: (t) => (t.trim() && t.length <= 80 ? undefined : 'Use 1–80 characters.'),
        });
        if (!title?.trim() || root() !== folder) return;
        const record = await store.save(history, mode, title.trim());
        if (root() === folder) {
          active = record;
          send({ status: 'Saved · ' + active.title });
        }
        return;
      }
      const row = choice.row;
      const op = await v.window.showQuickPick(['Resume', 'Delete'], {
        title: row.title + ' · ' + (row.mode ? 'four read-only tools' : 'tools off'),
      });
      if (!op || root() !== folder) return;
      if (op === 'Delete') {
        if (
          (await v.window.showWarningMessage(
            'Delete saved session “' + row.title + '”?',
            { modal: true },
            'Delete',
          )) !== 'Delete'
        )
          return;
        await store.remove(row.id);
        if (active?.id === row.id) active = undefined;
        send({ status: 'Saved session deleted.' });
        return;
      }
      if (
        history.length &&
        !active &&
        (await v.window.showWarningMessage(
          'Replace this unsaved chat?',
          { modal: true },
          'Resume',
        )) !== 'Resume'
      )
        return;
      if (root() !== folder) return;
      active = row;
      mode = row.mode;
      ({ history, events } = resume(row));
      send({ clear: true });
      for (const e of events) send(e);
      send({ status: 'Resumed · ' + row.title + ' · Recheck current files as needed.' });
    } catch (e) {
      send({ status: 'Session action failed. ' + e.message });
    } finally {
      managing = false;
      state();
    }
  }
  async function handle(m) {
    if (m.type === 'copy') {
      if (typeof m.text !== 'string' || !Number.isSafeInteger(m.id)) return;
      try {
        await v.env.clipboard.writeText(m.text);
        send({ copied: m.id, ok: true });
      } catch {
        send({ copied: m.id, ok: false });
      }
      return;
    }
    if (m.type === 'ready') {
      send({ clear: true });
      for (const e of events) send(e);
      state();
      return;
    }
    if (m.type === 'stop') {
      work?.abort();
      return;
    }
    if (work || managing) return;
    if (m.type === 'sessions') return sessions();
    if (m.type === 'bridge') return choose();
    if (m.type === 'key') return key();
    if (m.type === 'new') return reset();
    if (m.type === 'toggle') {
      mode = !mode;
      reset();
      return;
    }
    if (m.type === 'selection') {
      const ed = v.window.activeTextEditor;
      if (!ed || ed.selection.isEmpty) return send({ status: 'Select text in an editor first.' });
      const s = ed.document.getText(ed.selection);
      if (s.length > 9000) return send({ status: 'Select at most 9,000 characters.' });
      return send({
        insert:
          '\n' +
          path.basename(ed.document.fileName) +
          ' L' +
          (ed.selection.start.line + 1) +
          '\n' +
          s +
          '\n',
      });
    }
    if (!['ask', 'probe'].includes(m.type)) return;
    const op = new AbortController();
    work = op;
    state();
    try {
      const token = await ctx.secrets.get(slot());
      if (!token) throw Error('Set your bridge key first.');
      const conn = [...presets[bridge], token];
      if (m.type === 'probe') {
        send({ status: 'Checking bridge…' });
        await probe(conn, op.signal);
        send({ status: 'Connected · Millet' });
        return;
      }
      const question = String(m.text || '').trim();
      if (!question || question.length > 12000) throw Error('Enter 1–12,000 characters.');
      if (mode && (!root() || !v.workspace.isTrusted))
        throw Error('Open a trusted local workspace or turn off tools.');
      const read = mode ? scope(await fs.promises.realpath(root().uri.fsPath), op.signal) : null;
      if (history.length >= 8) throw Error('Eight turns reached. Start a new chat.');
      emit({ user: question });
      const turn = await research({ conn, history, question, read, signal: op.signal, emit });
      op.signal.throwIfAborted();
      history.push(turn);
      if (active) {
        const current = active;
        try {
          const record = await storage().save(history, mode, current.title, current.id);
          if (active === current) {
            active = record;
            emit({ status: 'Complete · saved' });
          }
        } catch {
          if (active === current) {
            active = undefined;
            emit({ status: 'Complete · save failed. Use Sessions to save a new copy.' });
          }
        }
      } else emit({ status: 'Complete' });
    } catch (e) {
      const msg = op.signal.aborted
        ? 'Stopped. Partial turn excluded from history.'
        : e.code
          ? 'Connection or file error · ' + e.code + ' · Check bridge and workspace.'
          : e instanceof SyntaxError
            ? 'Invalid bridge response.'
            : e.message;
      emit({ error: msg });
    } finally {
      work = null;
      state();
    }
  }
  const safe = (m) =>
    handle(m).catch(() => send({ error: 'Action failed. Check VS Code and bridge availability.' }));
  const cmd = (name, fn) =>
    ctx.subscriptions.push(v.commands.registerCommand('raphael.' + name, fn));
  cmd('open', () => v.commands.executeCommand('raphael.research.focus'));
  cmd('key', () => safe({ type: 'key' }));
  cmd('bridge', () => safe({ type: 'bridge' }));
  cmd('forget', async () => {
    work?.abort();
    await ctx.secrets.delete(slot());
    reset();
  });
  ctx.subscriptions.push(
    v.workspace.onDidChangeWorkspaceFolders(() => {
      work?.abort();
      reset();
    }),
    {
      dispose() {
        work?.abort();
      },
    },
    v.window.registerWebviewViewProvider(
      'raphael.research',
      {
        resolveWebviewView(w) {
          view = w;
          w.webview.options = { enableScripts: true, localResourceRoots: [] };
          w.webview.onDidReceiveMessage(safe);
          w.onDidDispose(() => {
            if (view === w) view = null;
          });
          w.webview.html = fs
            .readFileSync(path.join(ctx.extensionPath, 'panel.html'), 'utf8')
            .replaceAll('__NONCE__', crypto.randomBytes(16).toString('hex'));
        },
      },
      { webviewOptions: { retainContextWhenHidden: true } },
    ),
  );
}
module.exports = { activate };
