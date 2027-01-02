import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '@/api';

const DEBUG_TOTP_REFRESH_MS = 15_000;

export function useDebugTotpPrefill(active: boolean, initialDebugCode?: string | null) {
  const [code, setCode] = useState(initialDebugCode || '');
  const debugEnabledRef = useRef(Boolean(initialDebugCode));
  const userEditedRef = useRef(false);
  const updateCode = useCallback((nextCode: string) => {
    userEditedRef.current = true;
    setCode(nextCode);
  }, []);
  const pollEnabled = active && debugEnabledRef.current && Boolean(initialDebugCode);

  useEffect(() => {
    if (!pollEnabled || userEditedRef.current) return;
    let disposed = false;

    const refreshDebugCode = async () => {
      try {
        if (disposed || userEditedRef.current) return;
        const { code: freshCode } = await api.getDebugTotpCode();
        if (disposed || !freshCode || userEditedRef.current) return;
        setCode(freshCode);
      } catch {
        // Best effort: transient failures keep the previous code in place.
      }
    };

    void refreshDebugCode();
    const timer = window.setInterval(refreshDebugCode, DEBUG_TOTP_REFRESH_MS);
    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [pollEnabled]);

  return [code, updateCode] as const;
}
