'use strict';

// The engine binding has no HTTP endpoint. The parent owns both pipes and
// sends the datasource on the first frame, never in argv or the environment.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const native = { exports: {} };
process.dlopen(native, path.join(__dirname, 'libquery_engine.node'));
const { QueryEngine, version } = native.exports;
const revision = '393aa359c9ad4a4bb28630fb5613f9c281cde053';
if (version().commit !== revision) process.exit(2);
const trace = '{}';
let engine;

async function execute({ method, content, tx }) {
  if (method === 'connect' && !engine) {
    engine = new QueryEngine({
      datamodel: fs.readFileSync(path.join(__dirname, '..', 'prisma', 'schema.prisma'), 'utf8'),
      configDir: path.join(__dirname, '..', 'prisma'),
      env: { DATABASE_URL: content },
      datasourceOverrides: { db: content },
      ignoreEnvVarErrors: false,
      logQueries: false,
      logLevel: 'error',
      engineProtocol: 'graphql',
      enableTracing: false,
      enableMetrics: false,
    }, () => {});
    await engine.connect(trace);
    return {};
  }
  if (!engine) throw new Error('Not connected');
  switch (method) {
    case 'query': return JSON.parse(await engine.query(content, trace, tx || undefined));
    case 'begin': return JSON.parse(await engine.startTransaction(content, trace));
    case 'commit': return JSON.parse(await engine.commitTransaction(tx, trace));
    case 'rollback': return JSON.parse(await engine.rollbackTransaction(tx, trace));
    case 'disconnect':
      await engine.disconnect(trace);
      engine = undefined;
      return {};
    default: throw new Error('Unknown engine method');
  }
}

async function serve() {
  const input = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of input) {
    const request = JSON.parse(line);
    if (!Number.isSafeInteger(request.id) || Buffer.byteLength(line) > 64 * 1024 * 1024) {
      throw new Error('Invalid engine frame');
    }
    try {
      const result = await execute(request);
      process.stdout.write(JSON.stringify({ id: request.id, result }) + '\n');
    } catch {
      process.stdout.write(JSON.stringify({ id: request.id, error: 'engine_request' }) + '\n');
    }
  }
  if (engine) await engine.disconnect(trace);
}

serve().catch(() => { process.exitCode = 1; });
