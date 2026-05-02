export function apiUrl(path: string): string {
  const explicitBase = process.env.NEXT_PUBLIC_API_URL;
  return explicitBase ? `${explicitBase}${path}` : path;
}

export function websocketUrl(path: string): string {
  const explicitBase = process.env.NEXT_PUBLIC_WS_URL;
  if (explicitBase) return `${explicitBase}${path}`;

  if (typeof window === "undefined") {
    return path;
  }

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}
