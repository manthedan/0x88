export type BrowserLc0Runtime = 'onnx';

export function normalizeLc0Runtime(_value: string | null): BrowserLc0Runtime {
  return 'onnx';
}

export function initialLc0Runtime(_params: URLSearchParams): BrowserLc0Runtime {
  return 'onnx';
}

export function lc0RuntimeLabel(_runtime: BrowserLc0Runtime = 'onnx'): string {
  return 'ORT ONNX';
}

export function boundedIntValue(value: unknown, fallback: number, min: number, max: number): number {
  const parsed = Math.floor(Number(value ?? fallback));
  return Number.isFinite(parsed) ? Math.max(min, Math.min(max, parsed)) : fallback;
}
