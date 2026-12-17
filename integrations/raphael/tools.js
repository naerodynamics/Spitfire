'use strict';
const fs = require('node:fs/promises'),
  path = require('node:path');
const ignore = new Set([
  'node_modules',
  'target',
  'dist',
  'build',
  'vendor',
  '__pycache__',
  'out',
  'coverage',
]);
const text =
  /\.(lua|config|activeitem|patch|animation|jsonc?|md|txt|py|rs|toml|sh|fish|java|kt|go|cpp|cc|c|hpp|h|ts|js|jsx|tsx|mjs|css|html|gd|ini|ya?ml|xml|glsl|vert|frag|cs|gradle|properties|projectile|weaponability|object|frames|recipe|species|statuseffect|asset|material)$/i;
function allowed(name) {
  return (
    name &&
    !name.startsWith('.') &&
    !ignore.has(name) &&
    !/[\\/\x00-\x1f]/.test(name) &&
    !/(password|secret|credential|keyfile|api[-_]?key|private[-_]?key|^id_rsa|^id_ed25519)/i.test(
      name,
    )
  );
}
function readable(name) {
  return text.test(name) || ['_metadata', 'Dockerfile', 'Makefile'].includes(name);
}
const str = { type: 'string' },
  num = { type: 'integer', minimum: 1 };
const definitions = [
  ['list_dir', 'List one relative workspace directory. Use . for root.', { path: str }, ['path']],
  [
    'file_search',
    'Find files by literal substring of relative path. No glob syntax.',
    { query: str },
    ['query'],
  ],
  [
    'grep_search',
    'Find literal text, optionally in one file or under a directory. No regex.',
    { query: str, path: str },
    ['query'],
  ],
  [
    'read_file',
    'Read a relative text file, one-based inclusive lines, up to 120 at a time.',
    { path: str, startLine: num, endLine: num },
    ['path'],
  ],
].map(([name, description, properties, required]) => ({
  type: 'function',
  function: {
    name,
    description,
    parameters: { type: 'object', properties, required, additionalProperties: false },
  },
}));
function scope(root, signal) {
  const rootPath = path.resolve(root);
  async function resolve(rel, dir) {
    signal.throwIfAborted();
    if (typeof rel !== 'string' || !rel || path.isAbsolute(rel) || rel.length > 1024)
      throw Error('Use a relative path.');
    const pieces = rel === '.' ? [] : rel.replace(/^\.\//, '').replace(/\/$/, '').split('/');
    let p = rootPath;
    for (const component of pieces) {
      if (!allowed(component)) throw Error('Outside allowed paths.');
      p = path.join(p, component);
      const st = await fs.lstat(p);
      if (st.isSymbolicLink()) throw Error('Symlinks excluded.');
    }
    const st = await fs.lstat(p);
    if (
      dir === true || (dir === 'either' && st.isDirectory())
        ? !st.isDirectory()
        : !st.isFile() || st.size > 512 * 1024 || !readable(path.basename(p))
    )
      throw Error('Unsupported path, type or size.');
    if ((await fs.realpath(p)) !== p) throw Error('Indirect path excluded.');
    return p;
  }
  async function entries(rel) {
    const rows = await fs.readdir(await resolve(rel, true), { withFileTypes: true });
    return rows
      .filter((e) => allowed(e.name) && (e.isDirectory() || (e.isFile() && readable(e.name))))
      .sort((a, b) => a.name.localeCompare(b.name));
  }
  async function load(rel) {
    const p = await resolve(rel, false);
    const f = await fs.open(
      p,
      require('node:fs').constants.O_RDONLY | require('node:fs').constants.O_NOFOLLOW,
    );
    try {
      const st = await f.stat();
      if (!st.isFile() || st.size > 524288) throw Error('Unsupported file.');
      const b = Buffer.alloc(st.size);
      const { bytesRead } = await f.read(b, 0, b.length, 0);
      if (b.subarray(0, bytesRead).includes(0)) throw Error('Binary file.');
      return b.toString('utf8', 0, bytesRead).split(/\r?\n/);
    } finally {
      await f.close();
    }
  }
  async function run(name, args) {
    const def = definitions.find((d) => d.function.name === name)?.function.parameters;
    if (
      !def ||
      !args ||
      typeof args !== 'object' ||
      Array.isArray(args) ||
      Object.keys(args).some((k) => !Object.hasOwn(def.properties, k)) ||
      def.required.some((k) => !Object.hasOwn(args, k))
    )
      throw Error('Use the declared tool arguments.');
    const rel = args.path ?? '.';
    if (name === 'list_dir') {
      const rows = await entries(rel);
      return (
        rows
          .slice(0, 100)
          .map((e) => e.name + (e.isDirectory() ? '/' : ''))
          .join('\n') + (rows.length > 100 ? '\n[limited]' : '')
      );
    }
    if (name === 'read_file') {
      const start = args.startLine ?? 1,
        end = args.endLine ?? start + 79;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 1 || end < start)
        throw Error('Invalid line range.');
      const rows = await load(rel);
      return (
        rel +
        ' (' +
        rows.length +
        ' lines)\n' +
        rows
          .slice(start - 1, Math.min(end, start + 119))
          .map((s, i) => start + i + ' ' + s)
          .join('\n')
      );
    }
    if (typeof args.query !== 'string' || !args.query.trim() || args.query.length > 200)
      throw Error('Use a short nonempty literal.');
    const q = args.query.toLowerCase(),
      queue = [rel],
      hits = [];
    if (name === 'grep_search' && rel !== '.') {
      const target = await resolve(rel, 'either');
      if ((await fs.lstat(target)).isFile()) {
        const lines = await load(rel);
        for (let i = 0; i < lines.length; i++) {
          if (lines[i].toLowerCase().includes(q))
            hits.push(rel + ':' + (i + 1) + ' ' + lines[i].slice(0, 240));
          if (hits.length >= 24) return hits.join('\n') + '\n[Partial scan. Narrow the search.]';
        }
        return hits.join('\n') || 'No matches in scanned file.';
      }
    }
    let count = 0,
      size = 0,
      dirs = 0,
      limited = false;
    scan: while (queue.length) {
      const prefix = queue.shift();
      let children;
      if (++dirs > 900) {
        limited = true;
        break;
      }
      try {
        children = await entries(prefix);
      } catch (e) {
        signal.throwIfAborted();
        if (prefix === rel) throw e;
        limited = true;
        continue;
      }
      for (const e of children) {
        signal.throwIfAborted();
        const file = path.posix.join(prefix, e.name);
        if (e.isDirectory()) {
          queue.push(file);
          continue;
        }
        if (++count > 3500 || size > 12 * 1024 * 1024) {
          limited = true;
          break scan;
        }
        if (name === 'file_search') {
          if (file.toLowerCase().includes(q)) hits.push(file);
        } else {
          let rows;
          try {
            rows = await load(file);
          } catch {
            signal.throwIfAborted();
            limited = true;
            continue;
          }
          for (let i = 0; i < rows.length; i++) {
            size += rows[i].length + 1;
            if (rows[i].toLowerCase().includes(q))
              hits.push(file + ':' + (i + 1) + ' ' + rows[i].slice(0, 240));
            if (hits.length >= 24) break;
          }
        }
        if (hits.length >= 24) {
          limited = true;
          break scan;
        }
      }
    }
    return (
      (hits.join('\n') || 'No matches in scanned files.') +
      (limited ? '\n[Partial scan. Narrow the search.]' : '')
    );
  }
  return async (name, args) => {
    try {
      const out = await run(name, args);
      return out.length > 6000 ? out.slice(0, 5980) + '\n[truncated]' : out || 'Empty directory.';
    } catch (e) {
      signal.throwIfAborted();
      return (
        'Read refused or unavailable. ' +
        (e.code ? 'Check the relative path and file access.' : e.message)
      );
    }
  };
}
module.exports = { scope, definitions };
