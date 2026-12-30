// @vitest-environment node
import { createServer as createHttpServer, request, type Server } from 'node:http';
import { connect, createServer as createTcpServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createServer, loadConfigFromFile, type ViteDevServer } from 'vite';

let backend: Server;
let vite: ViteDevServer;
let port: number;

function fetchPath(
  path: string,
  host = 'app.lvh.me:8123',
  method = 'GET',
  accept: string | null = 'text/html',
  headers: Record<string, string> = {},
  targetPort = port,
) {
  return new Promise<{ status: number; body: string; headers: Record<string, unknown> }>(
    (resolve, reject) => {
      const req = request(
        {
          host: '127.0.0.1',
          port: targetPort,
          path,
          method,
          headers: {
            host,
            ...(accept === null ? {} : { accept }),
            'x-forwarded-proto': 'https',
            'x-forwarded-for': '203.0.113.9',
            forwarded: 'for=1.2.3.4',
            ...headers,
          },
        },
        (res) => {
          let body = '';
          res.setEncoding('utf8');
          res.on('data', (chunk: string) => {
            body += chunk;
          });
          res.on('end', () => resolve({ status: res.statusCode || 0, body, headers: res.headers }));
        },
      );
      req.on('error', reject);
      req.end();
    },
  );
}

function upgrade(host: string, path: string, protocol: string, targetPort = port) {
  return new Promise<string>((resolve, reject) => {
    const socket = connect(targetPort, '127.0.0.1', () => {
      socket.write(
        `GET ${path} HTTP/1.1\r\nHost: ${host}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Protocol: ${protocol}\r\nForwarded: for=1.2.3.4\r\nX-Forwarded-Proto: https\r\nX-Forwarded-For: 203.0.113.9\r\n\r\n`,
      );
    });
    socket.setTimeout(3000, () => socket.destroy(new Error('upgrade timeout')));
    socket.once('data', (data) => {
      resolve(data.toString());
      socket.destroy();
    });
    socket.once('error', reject);
  });
}

beforeAll(async () => {
  backend = createHttpServer((req, res) => {
    if (req.url === '/stream-abort') {
      res.writeHead(200, { 'content-type': 'text/plain' });
      res.write('partial');
      setTimeout(() => res.destroy(), 30);
      return;
    }
    res.setHeader('content-type', 'application/json');
    res.end(
      JSON.stringify({
        url: req.url,
        method: req.method,
        host: req.headers.host,
        forwarded: req.headers.forwarded,
        proto: req.headers['x-forwarded-proto'],
        client: req.headers['x-forwarded-for'],
      }),
    );
  });
  backend.on('upgrade', (req, socket) => {
    socket.end(
      `HTTP/1.1 200 Backend\r\nX-Host: ${req.headers.host}\r\nX-Saw-Forwarded: ${Boolean(req.headers.forwarded || req.headers['x-forwarded-proto'])}\r\nX-Client: ${req.headers['x-forwarded-for']}\r\nConnection: close\r\n\r\n`,
    );
  });
  await new Promise<void>((resolve) => backend.listen(0, '127.0.0.1', resolve));
  process.env.PORT = String((backend.address() as AddressInfo).port);
  process.env.API_PORT = '8001';
  process.env.RAGTIME_DEV_VITE_PORT = '8001';
  process.env.RAGTIME_DEV_PUBLIC_PORT = '8123';
  vite = await createServer({
    configFile: 'vite.config.ts',
    server: { port: 0, host: '127.0.0.1', watch: { ignored: ['**'] } },
    logLevel: 'silent',
  });
  await vite.listen();
  port = (vite.httpServer!.address() as AddressInfo).port;
}, 30000);

afterAll(async () => {
  await vite?.close();
  await new Promise<void>((resolve) => backend?.close(() => resolve()));
  delete process.env.RAGTIME_DEV_VITE_PORT;
  delete process.env.RAGTIME_DEV_PUBLIC_PORT;
});

describe('single-port Vite ingress', () => {
  it('routes backend HTTP and preflights without trusting forwarded headers', async () => {
    for (const path of [
      '/.well-known/oauth-authorization-server',
      '/mcp',
      '/shared/token',
      '/agent/run',
      '/assets/other.css',
    ]) {
      const response = await fetchPath(path);
      expect(JSON.parse(response.body)).toEqual({
        url: path,
        method: 'GET',
        host: 'app.lvh.me:8123',
        client: '127.0.0.1',
      });
    }
    expect(JSON.parse((await fetchPath('/indexes', undefined, 'OPTIONS')).body).method).toBe(
      'OPTIONS',
    );
    expect(
      JSON.parse(
        (await fetchPath('/assets/vendor/occt-import-js/occt-import-js.js', undefined, 'OPTIONS'))
          .body,
      ).method,
    ).toBe('OPTIONS');
    const asset = await fetchPath('/@vite/client', undefined, 'GET', '*/*');
    const preflight = await fetchPath('/@vite/client', undefined, 'OPTIONS', '*/*', {
      'if-none-match': String(asset.headers.etag),
    });
    expect(JSON.parse(preflight.body).method).toBe('OPTIONS');
  });

  it('serves UI and rewrites the share stylesheet without a dist build', async () => {
    expect((await fetchPath('/')).body).toContain('/src/main.tsx');
    const css = await fetchPath('/assets/share-theme.css', undefined, 'GET', 'text/css');
    expect(css.status).toBe(200);
    expect(css.headers['content-type']).toContain('text/css');
    expect(css.body).toContain('color-scheme');
    for (const accept of [null, '*/*', 'text/html']) {
      const directCss = await fetchPath('/assets/share-theme.css', undefined, 'GET', accept);
      expect(directCss.headers['content-type']).toContain('text/css');
      expect(directCss.body).toContain('color-scheme');
      expect(directCss.body).not.toContain('<!doctype html>');
    }
    const queryCss = await fetchPath('/assets/share-theme.css?raw&v=1', undefined, 'GET', '*/*');
    expect(queryCss.headers['content-type']).toContain('text/css');
    expect((await fetchPath('/index.html', '127.0.0.1:8001')).status).toBe(200);
  });

  it('serves optimized dependencies only on the app host', async () => {
    const entry = await fetchPath('/src/main.tsx', undefined, 'GET', '*/*');
    const dependency = entry.body.match(/\/\.vite\/deps\/[^"']+\.js\?v=[\da-z]+/)?.[0];
    expect(dependency).toBeTruthy();
    const module = await fetchPath(dependency!, undefined, 'GET', '*/*');
    expect(module.status).toBe(200);
    expect(module.headers['content-type']).toContain('javascript');
    expect(module.body).toContain('export');
    const host = 'workspace.userspace-preview.lvh.me:8123';
    expect(JSON.parse((await fetchPath(dependency!, host, 'GET', '*/*')).body).host).toBe(host);
    expect(JSON.parse((await fetchPath(dependency!, undefined, 'OPTIONS')).body).method).toBe(
      'OPTIONS',
    );
    expect(JSON.parse((await fetchPath('/.vite/metadata')).body).url).toBe('/.vite/metadata');
    expect(JSON.parse((await fetchPath('/.vite/deps-other/react.js')).body).url).toBe(
      '/.vite/deps-other/react.js',
    );
  });

  it('redirects loopback browser root to the public port only', async () => {
    expect((await fetchPath('/?view=chat', 'localhost:8123')).headers.location).toBe(
      'http://app.lvh.me:8123/?view=chat',
    );
    expect(JSON.parse((await fetchPath('/health', 'localhost:8123')).body).url).toBe('/health');
  });

  it('keeps OAuth authorization on the original loopback origin', async () => {
    const query = new URLSearchParams({
      client_id: 'client',
      redirect_uri: 'http://localhost:3000/callback',
      response_type: 'code',
      code_challenge: 'challenge',
      resource: 'http://localhost:8123/mcp/example',
    });
    const response = await fetchPath(`/?${query}`, 'localhost:8123');
    expect(response.status).toBe(200);
    expect(response.headers.location).toBeUndefined();
    expect(response.body).toContain('/src/main.tsx');
  });

  it('routes extensionless share URLs under source and public roots to the backend', async () => {
    for (const path of [
      '/fonts/project-chat',
      '/fonts/project-chat/asset.js',
      '/src/project-chat',
      '/src/project-chat/asset.js',
      '/node_modules/project-chat/asset.js',
      '/.vite/deps',
      '/src/%2e%2e%2fpackage.json',
      '/agent-setup/project-chat',
      '/licenses/project-chat',
      '/node_modules/project-chat',
    ]) {
      expect(JSON.parse((await fetchPath(path)).body).url).toBe(path);
    }
    const source = await fetchPath('/src/main.tsx', undefined, 'GET', '*/*');
    expect(source.headers['content-type']).toContain('javascript');
    const css = await fetchPath('/src/styles/theme.css', undefined, 'GET', 'text/css');
    expect(css.headers['content-type']).toContain('text/css');
    const packageFile = await fetchPath('/node_modules/react/index.js', undefined, 'GET', '*/*');
    expect(packageFile.status).toBe(200);
    expect(packageFile.headers['content-type']).toContain('javascript');
    const font = await fetchPath('/fonts/DroidSans.ttf', undefined, 'GET', '*/*');
    expect(font.status).toBe(200);
    expect(font.headers['content-type']).not.toContain('application/json');
    const license = await fetchPath('/agent-setup/LICENSE-MIT.txt', undefined, 'GET', '*/*');
    expect(license.status).toBe(200);
    expect(license.headers['content-type']).not.toContain('application/json');
  });

  it('defines the legacy backend port only for non-Compose Vite serve', async () => {
    expect(vite.config.define?.['import.meta.env.VITE_LEGACY_API_PORT']).toBe('""');
    const savedPort = process.env.PORT;
    const savedDevPort = process.env.RAGTIME_DEV_VITE_PORT;
    try {
      process.env.PORT = '9163';
      delete process.env.RAGTIME_DEV_VITE_PORT;
      const serve = await loadConfigFromFile(
        { command: 'serve', mode: 'development' },
        'vite.config.ts',
      );
      const build = await loadConfigFromFile(
        { command: 'build', mode: 'production' },
        'vite.config.ts',
      );
      expect(serve?.config.define?.['import.meta.env.VITE_LEGACY_API_PORT']).toBe('"9163"');
      expect(build?.config.define?.['import.meta.env.VITE_LEGACY_API_PORT']).toBe('""');
    } finally {
      process.env.PORT = savedPort;
      process.env.RAGTIME_DEV_VITE_PORT = savedDevPort;
    }
  });

  it('forwards preview host HTTP and websocket traffic even on the HMR path', async () => {
    const host = 'abc.userspace-preview.lvh.me:8123';
    expect(JSON.parse((await fetchPath('/src/main.tsx', host)).body).host).toBe(host);
    expect(JSON.parse((await fetchPath('/@vite/client', host, 'GET', '*/*')).body).host).toBe(host);
    expect(await upgrade(host, '/__ragtime_hmr', 'vite-hmr')).toContain('200 Backend');
    const websocket = (await upgrade(host, '/ws', 'custom')).toLowerCase();
    expect(websocket).toContain(`x-host: ${host}`);
    expect(websocket).toContain('x-saw-forwarded: false');
    expect(websocket).toContain('x-client: 127.0.0.1');
  });

  it('sends dynamically discovered hosts to the backend even after a Vite cache hit', async () => {
    const asset = await fetchPath('/@vite/client', undefined, 'GET', '*/*');
    const host = 'workspace.dynamic.example:8123';
    const response = await fetchPath('/@vite/client', host, 'GET', '*/*', {
      'if-none-match': String(asset.headers.etag),
    });
    expect(JSON.parse(response.body).host).toBe(host);
    expect(await upgrade(host, '/__ragtime_hmr', 'vite-ping')).toContain('200 Backend');
  });

  it('serves HMR websocket on the public ingress', async () => {
    expect(await upgrade('app.lvh.me:8123', '/__ragtime_hmr', 'vite-hmr')).toContain(
      '101 Switching Protocols',
    );
    const mapping = createTcpServer((socket) => {
      const upstream = connect(port, '127.0.0.1');
      socket.pipe(upstream).pipe(socket);
      socket.on('error', () => upstream.destroy());
      upstream.on('error', () => socket.destroy());
    });
    await new Promise<void>((resolve) => mapping.listen(0, '127.0.0.1', resolve));
    try {
      const mappedPort = (mapping.address() as AddressInfo).port;
      const host = `app.lvh.me:${mappedPort}`;
      const client = await fetchPath('/@vite/client', host, 'GET', '*/*', {}, mappedPort);
      expect(client.body).toContain('const hmrPort = null');
      expect(client.body).toContain('hmrPort || importMetaUrl.port');
      expect(client.body).toContain('__ragtime_hmr');
      expect(await upgrade(host, '/__ragtime_hmr', 'vite-hmr', mappedPort)).toContain(
        '101 Switching Protocols',
      );
    } finally {
      await new Promise<void>((resolve) => mapping.close(() => resolve()));
    }
  });

  it('closes downstream connections when an upstream stream aborts', async () => {
    const outcome = await new Promise<string>((resolve, reject) => {
      const req = request(
        { host: '127.0.0.1', port, path: '/stream-abort', headers: { host: 'app.lvh.me' } },
        (res) => {
          res.resume();
          res.on('aborted', () => resolve('aborted'));
          res.on('end', () => resolve('ended'));
        },
      );
      req.setTimeout(3000, () => req.destroy(new Error('stream timeout')));
      req.on('error', reject);
      req.end();
    });
    expect(outcome).toBe('aborted');
  });

  it('rejects malformed websocket request targets without crashing', async () => {
    expect(await upgrade('app.lvh.me:8123', 'http://[', 'vite-hmr')).toContain('400');
    expect(await upgrade('app.lvh.me:8123', '//invalid', 'vite-hmr')).toContain('400');
    expect((await fetchPath('http://[')).status).toBe(400);
    expect((await fetchPath('/health')).status).toBe(200);
  });

  it('returns a gateway error when the backend is unavailable', async () => {
    await new Promise<void>((resolve) => backend.close(() => resolve()));
    expect((await fetchPath('/health')).status).toBe(502);
    expect((await fetchPath('/', 'workspace.dynamic.example:8123')).status).toBe(502);
  });
});
