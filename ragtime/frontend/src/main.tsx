import { lazy, StrictMode, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { isDesktop } from './api/desktopTransport';

const Application = isDesktop()
  ? lazy(() => import('./DesktopApp').then(({ DesktopApp }) => ({ default: DesktopApp })))
  : App;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Suspense fallback={null}>
      <Application />
    </Suspense>
  </StrictMode>,
);
