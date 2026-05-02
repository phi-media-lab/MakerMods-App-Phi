"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { websocketUrl } from "@/lib/client-url";

export function useWebSocket(processId: string | null) {
  const [logs, setLogs] = useState<string[]>([]);
  const [socketConnected, setSocketConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!processId) {
      return;
    }

    const ws = new WebSocket(websocketUrl(`/ws/logs/${processId}`));
    wsRef.current = ws;

    ws.onopen = () => setSocketConnected(true);

    ws.onmessage = (event) => {
      setLogs((prev) => [...prev.slice(-999), event.data]);
    };

    ws.onclose = () => setSocketConnected(false);

    ws.onerror = () => setSocketConnected(false);

    return () => {
      ws.close();
      wsRef.current = null;
    };
  }, [processId]);

  const clearLogs = useCallback(() => setLogs([]), []);

  return { logs, isConnected: processId ? socketConnected : false, clearLogs };
}
