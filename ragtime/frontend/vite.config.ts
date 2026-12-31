import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import { resolve, sep } from 'path';
import fs from 'fs';
import {
  createServer as createHttpServer,
  request as httpRequest,
  type IncomingMessage,
  type ServerResponse,
} from 'node:http';
import { request as httpsRequest } from 'node:https';
import type { Plugin } from 'vite';

const apiPort = parseInt(process.env.API_PORT || '8001', 10);
const backendPort = parseInt(process.env.PORT || '8000', 10);
const enableHttps = process.env.ENABLE_HTTPS === 'true';
const sslCertFile = process.env.SSL_CERT_FILE || '/data/ssl/server.crt';
const sslKeyFile = process.env.SSL_KEY_FILE || '/data/ssl/server.key';

// Configure HTTPS if enabled and certs exist
const httpsConfig =
  enableHttps && fs.existsSync(sslCertFile) && fs.existsSync(sslKeyFile)
    ? {
        key: fs.readFileSync(sslKeyFile),
        cert: fs.readFileSync(sslCertFile),
      }
    : undefined;

const backendProtocol = enableHttps ? 'https' : 'http';
const singlePortDev = Boolean(process.env.RAGTIME_DEV_VITE_PORT);
const publicPort = parseInt(process.env.RAGTIME_DEV_PUBLIC_PORT || String(apiPort), 10);
const hmrPath = '/__ragtime_hmr';
const hmrServer = singlePortDev ? createHttpServer() : undefined;

function configuredHostname(value: string | undefined): string | undefined {
  if (!value) return undefined;
  try {
    return new URL(value.includes('://') ? value : `http://${value}`).hostname.toLowerCase();
  } catch {
    return undefined;
  }
}

const externalHost = configuredHostname(process.env.EXTERNAL_BASE_URL);
const previewDomains = [
  'userspace-preview.lvh.me',
  configuredHostname(process.env.USERSPACE_PREVIEW_BASE_DOMAIN),
  externalHost,
].filter((host): host is string => Boolean(host));
const appHosts = new Set(['app.lvh.me', 'localhost', '127.0.0.1', '[::1]', externalHost]);

function requestHostname(req: IncomingMessage): string {
  if (!req.headers.host || /[\s/@\\?#]/.test(req.headers.host)) return '';
  return configuredHostname(req.headers.host) || '';
}

function isAppHost(req: IncomingMessage): boolean {
  const hostname = requestHostname(req);
  return (
    appHosts.has(hostname) && !previewDomains.some((domain) => hostname.endsWith(`.${domain}`))
  );
}

function requestPathname(req: IncomingMessage): string | undefined {
  const url = req.url || '';
  if (!url.startsWith('/') || url.startsWith('//')) return undefined;
  try {
    return new URL(url, 'http://vite.local').pathname;
  } catch {
    return undefined;
  }
}

function isHmrRequest(req: IncomingMessage): boolean {
  const protocol = req.headers['sec-websocket-protocol'];
  return (
    isAppHost(req) &&
    requestPathname(req) === hmrPath &&
    (protocol === 'vite-hmr' || protocol === 'vite-ping')
  );
}

function isFrontendFile(pathname: string): boolean {
  const roots = [
    { prefix: '/src/', root: resolve(__dirname, 'src') },
    { prefix: '/node_modules/', root: resolve(__dirname, 'node_modules') },
    ...['fonts', 'agent-setup', 'licenses'].map((name) => ({
      prefix: `/${name}/`,
      root: resolve(__dirname, 'public', name),
    })),
  ];
  const match = roots.find(({ prefix }) => pathname.startsWith(prefix));
  if (!match) return false;
  try {
    const name = decodeURIComponent(pathname.slice(match.prefix.length));
    if (name.includes('\\') || name.includes('\0')) return false;
    const path = resolve(match.root, name);
    if (!path.startsWith(`${match.root}${sep}`)) return false;
    const root = fs.realpathSync(match.root);
    const file = fs.realpathSync(path);
    return file.startsWith(`${root}${sep}`) && fs.statSync(file).isFile();
  } catch {
    return false;
  }
}

function isFrontendRequest(req: IncomingMessage): boolean {
  if (!isAppHost(req) || !['GET', 'HEAD'].includes(req.method || '')) return false;
  const pathname = requestPathname(req);
  if (!pathname) return false;
  return (
    pathname === '/' ||
    pathname === '/index.html' ||
    pathname === '/@react-refresh' ||
    pathname === '/assets/share-theme.css' ||
    /^\/(?:@vite|@id|@fs)(?:\/|$)/.test(pathname) ||
    pathname.startsWith('/.vite/deps/') ||
    /^\/assets\/vendor\/.+\.[^/]+$/.test(pathname) ||
    isFrontendFile(pathname)
  );
}

function setClientAddress(req: IncomingMessage): void {
  for (const header of Object.keys(req.headers)) {
    if (header === 'forwarded' || header.startsWith('x-forwarded-')) delete req.headers[header];
  }
  if (req.socket.remoteAddress) req.headers['x-forwarded-for'] = req.socket.remoteAddress;
}

function proxyBackendRequest(req: IncomingMessage, res: ServerResponse): void {
  setClientAddress(req);
  const options = {
    hostname: '127.0.0.1',
    port: backendPort,
    method: req.method,
    path: req.url,
    headers: req.headers,
  };
  const upstream = enableHttps
    ? httpsRequest({ ...options, rejectUnauthorized: false })
    : httpRequest(options);
  upstream.on('response', (response) => {
    res.writeHead(response.statusCode || 502, response.headers);
    response.on('aborted', () => res.destroy());
    response.on('error', () => res.destroy());
    response.pipe(res);
  });
  upstream.on('error', () => {
    if (!res.headersSent) res.writeHead(502, { 'content-type': 'text/plain' });
    res.end('Backend unavailable');
  });
  res.on('close', () => upstream.destroy());
  req.pipe(upstream);
}

const singlePortPlugin: Plugin = {
  name: 'single-port-development-ingress',
  apply: 'serve',
  configureServer(server) {
    const httpServer = server.httpServer;
    if (httpServer) {
      const requestListeners = httpServer.listeners('request');
      for (const listener of requestListeners) httpServer.removeListener('request', listener);
      httpServer.on('request', (req, res) => {
        if (!requestPathname(req)) {
          res.writeHead(400).end();
          return;
        }
        for (const listener of requestListeners) listener.call(httpServer, req, res);
      });
    }
    server.httpServer?.on('upgrade', (req, socket, head) => {
      if (!requestPathname(req)) {
        req.url = '';
        socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
        return;
      }
      if (isHmrRequest(req)) hmrServer?.emit('upgrade', req, socket, head);
    });
    server.middlewares.use((req, res, next) => {
      if (!requestPathname(req)) {
        res.writeHead(400).end();
        return;
      }
      if (!isFrontendRequest(req)) {
        proxyBackendRequest(req, res);
        return;
      }
      const path = new URL(req.url || '/', 'http://vite.local');
      const hostname = requestHostname(req);
      if (
        req.method === 'GET' &&
        path.pathname === '/' &&
        !(
          path.searchParams.get('client_id') &&
          path.searchParams.get('redirect_uri') &&
          path.searchParams.get('response_type') === 'code' &&
          path.searchParams.get('code_challenge')
        ) &&
        ['localhost', '127.0.0.1', '[::1]'].includes(hostname) &&
        (req.headers.accept || '').includes('text/html') &&
        (!req.headers['sec-fetch-dest'] || req.headers['sec-fetch-dest'] === 'document')
      ) {
        res.writeHead(307, {
          Location: `${httpsConfig ? 'https' : 'http'}://app.lvh.me:${publicPort}${req.url}`,
        });
        res.end();
        return;
      }
      next();
    });
  },
};

const proxiedPathPattern =
  /^\/(?:indexes|auth|authorize|token|health|docs|redoc|openapi\.json|v1|mcp-routes|mcp-debug|mcp)(?:\/|$)/;

function hasHost(host: string | undefined, hostname: string, port: number): boolean {
  const normalizedHost = host?.toLowerCase();
  return normalizedHost === hostname || normalizedHost === `${hostname}:${port}`;
}

const localPreviewOriginPlugin: Plugin = {
  name: 'local-preview-origin-redirect',
  apply: 'serve',
  configureServer(server) {
    server.middlewares.use((req, res, next) => {
      const requestPath = req.url || '/';
      if (!requestPath.startsWith('/') || requestPath.startsWith('//')) {
        next();
        return;
      }
      const pathname = new URL(requestPath, 'http://vite.local').pathname;
      const accept = req.headers.accept || '';
      const fetchDestination = req.headers['sec-fetch-dest'];
      const isLoopbackHost =
        hasHost(req.headers.host, 'localhost', apiPort) ||
        hasHost(req.headers.host, '127.0.0.1', apiPort) ||
        hasHost(req.headers.host, '[::1]', apiPort);

      if (
        req.method !== 'GET' ||
        !isLoopbackHost ||
        !accept.includes('text/html') ||
        (fetchDestination && fetchDestination !== 'document') ||
        proxiedPathPattern.test(pathname)
      ) {
        next();
        return;
      }

      const protocol = httpsConfig ? 'https' : 'http';
      const redirectUrl = new URL(`${protocol}://app.lvh.me:${apiPort}${requestPath}`);
      res.writeHead(307, { Location: redirectUrl.toString() });
      res.end();
    });
  },
};

const modelLibraryFiles: Record<string, string> = {
  'jquery.min.js': 'jquery/dist/jquery.min.js',
  'jquery.dataTables.min.js': 'datatables.net/js/jquery.dataTables.min.js',
  'jquery.dataTables.min.css': 'datatables.net-dt/css/jquery.dataTables.min.css',
  'occt-import-js/occt-import-js-worker.js': 'occt-import-js/dist/occt-import-js-worker.js',
  'occt-import-js/occt-import-js.js': 'occt-import-js/dist/occt-import-js.js',
  'occt-import-js/occt-import-js.wasm': 'occt-import-js/dist/occt-import-js.wasm',
  'draco3d/draco_decoder_nodejs.min.js': 'draco3d/draco_decoder_nodejs.js',
  'draco3d/draco_decoder.wasm': 'draco3d/draco_decoder.wasm',
};
let modelLibraryPrefix = '/assets/vendor/';

const selfHostModelLibraries: Plugin = {
  name: 'self-host-model-libraries',
  configResolved(config) {
    modelLibraryPrefix = `${config.base.replace(/\/?$/, '/')}assets/vendor/`;
  },
  transform(code, id) {
    if (!id.split('?')[0].endsWith('/online-3d-viewer/build/engine/o3dv.module.js')) return;
    const modelLibraryUrls: Record<string, string> = {
      'https://cdn.jsdelivr.net/npm/occt-import-js@0.0.22/dist/': `${modelLibraryPrefix}occt-import-js/`,
      'https://cdn.jsdelivr.net/npm/draco3d@1.5.7/draco_decoder_nodejs.min.js': `${modelLibraryPrefix}draco3d/draco_decoder_nodejs.min.js`,
    };
    for (const [external, local] of Object.entries(modelLibraryUrls)) {
      if (!code.includes(external)) this.error(`Missing expected model library URL: ${external}`);
      if (external.includes('/occt-import-js@')) {
        if (!code.includes(`'${external}'`)) this.error('Unexpected OCCT library URL syntax');
        code = code.replaceAll(`'${external}'`, `new URL('${local}', window.location.origin).href`);
      } else {
        code = code.replaceAll(external, local);
      }
    }
    return { code, map: null };
  },
  configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (singlePortDev && !isAppHost(req)) return next();
      const pathname = new URL(req.url || '/', 'http://vite.local').pathname;
      const prefix = new URL(modelLibraryPrefix, 'http://vite.local').pathname;
      const name = pathname.startsWith(prefix) ? pathname.slice(prefix.length) : '';
      const file = Object.hasOwn(modelLibraryFiles, name) ? modelLibraryFiles[name] : undefined;
      if (!file) return next();
      res.setHeader(
        'Content-Type',
        file.endsWith('.wasm')
          ? 'application/wasm'
          : file.endsWith('.css')
            ? 'text/css'
            : 'text/javascript',
      );
      fs.createReadStream(resolve(__dirname, 'node_modules', file))
        .on('error', next)
        .pipe(res);
    });
  },
  generateBundle(_options, bundle) {
    for (const output of Object.values(bundle)) {
      if (
        output.type === 'chunk' &&
        /cdn\.jsdelivr\.net\/npm\/(?:occt-import-js|draco3d)/.test(output.code)
      ) {
        this.error(`External model library URL found in ${output.fileName}`);
      }
    }
    for (const [name, file] of Object.entries(modelLibraryFiles)) {
      this.emitFile({
        type: 'asset',
        fileName: `assets/vendor/${name}`,
        source: fs.readFileSync(resolve(__dirname, 'node_modules', file)),
      });
    }
  },
};

export default defineConfig(({ command }) => ({
  define: {
    'import.meta.env.VITE_LEGACY_API_PORT': JSON.stringify(
      command === 'serve' && !singlePortDev ? String(backendPort) : '',
    ),
  },
  plugins: [
    react(),
    singlePortDev ? singlePortPlugin : localPreviewOriginPlugin,
    selfHostModelLibraries,
  ],
  optimizeDeps: { exclude: ['online-3d-viewer'] },
  base: '/',
  appType: 'spa',
  cacheDir: resolve(__dirname, '.vite'),
  test: {
    environment: 'jsdom',
    maxWorkers: 4,
  },
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src'),
    },
  },
  build: {
    outDir: resolve(__dirname, 'dist'),
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 3500,
    rollupOptions: {
      input: {
        app: resolve(__dirname, 'index.html'),
        'share-theme': resolve(__dirname, 'src/styles/share-theme-entry.css'),
      },
      output: {
        assetFileNames: (assetInfo) => {
          const names = [
            ...(assetInfo.names ?? []),
            ...((assetInfo.originalFileNames as string[] | undefined) ?? []),
          ];
          if (
            names.some(
              (name) => name.endsWith('share-theme.css') || name.endsWith('share-theme-entry.css'),
            )
          ) {
            return 'assets/share-theme.css';
          }
          return 'assets/[name]-[hash][extname]';
        },
      },
    },
  },
  server: {
    host: '0.0.0.0',
    port: apiPort,
    strictPort: true,
    allowedHosts: singlePortDev ? true : ['app.lvh.me'],
    https: httpsConfig,
    ...(singlePortDev
      ? {
          cors: false,
          hmr: { server: hmrServer, path: hmrPath },
        }
      : {}),
    // Bind-mounted source on Docker/macOS does not deliver native FS events
    // reliably; enable polling so HMR detects edits made from the host.
    watch: {
      usePolling: true,
      interval: 300,
    },
    proxy: singlePortDev
      ? {
          '^/': {
            target: `${backendProtocol}://127.0.0.1:${backendPort}`,
            changeOrigin: false,
            ws: true,
            secure: false,
            bypass(req) {
              if (req.headers.upgrade) {
                if (isHmrRequest(req)) return req.url;
              } else if (isFrontendRequest(req)) {
                if (requestPathname(req) === '/assets/share-theme.css') {
                  const original = new URL(req.url || '/', 'http://vite.local');
                  const query = new URLSearchParams();
                  for (const key of ['v', 't']) {
                    for (const value of original.searchParams.getAll(key)) query.append(key, value);
                  }
                  return `/src/styles/share-theme-entry.css?direct${query.size ? `&${query}` : ''}`;
                }
                return req.url;
              }
              setClientAddress(req);
            },
          },
        }
      : {
          // Proxy all API calls to Python backend
          '^/(indexes|auth|authorize|token|health|docs|redoc|openapi.json|v1|mcp-routes|mcp-debug|mcp)':
            {
              target: `${backendProtocol}://127.0.0.1:${backendPort}`,
              changeOrigin: true,
              ws: true,
              secure: false, // Allow self-signed certs
              configure: (proxy) => {
                proxy.on('proxyReq', (proxyReq, req) => {
                  if (hasHost(req.headers.host, 'app.lvh.me', apiPort)) {
                    proxyReq.setHeader('host', `app.lvh.me:${backendPort}`);
                  }
                });
                // Suppress noisy WebSocket proxy errors (socket hang up, timeouts)
                // that occur during normal runtime startup/shutdown cycles
                proxy.on('error', (err, _req, res) => {
                  const msg = (err as NodeJS.ErrnoException).message || '';
                  if (
                    msg.includes('socket hang up') ||
                    msg.includes('ECONNRESET') ||
                    msg.includes('ECONNREFUSED')
                  ) {
                    return; // Expected during runtime transitions
                  }
                  // For non-WebSocket responses, send a 502 if headers haven't been sent
                  const httpRes = res as import('node:http').ServerResponse;
                  if (res && 'writeHead' in res && !httpRes.headersSent) {
                    httpRes.writeHead(502, { 'Content-Type': 'text/plain' });
                    httpRes.end('Proxy error');
                  }
                });
              },
            },
        },
  },
}));
