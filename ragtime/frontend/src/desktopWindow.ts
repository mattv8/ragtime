export function desktopPlatform(): 'macos' | 'windows' | 'linux' {
  const agent = navigator.userAgent;
  if (/Windows/i.test(agent)) return 'windows';
  if (/Macintosh|Mac OS/i.test(agent)) return 'macos';
  return 'linux';
}
