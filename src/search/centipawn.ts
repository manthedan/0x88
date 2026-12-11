import { createMontyLitePuctPolicy, montyLitePuctPolicy, type SearchOptions } from './puct.ts';

// Native monty_lc0both constants; budgets and batching remain surface choices.
export const centipawnSearchOptions = {
  searchPolicy: montyLitePuctPolicy,
  cpuct: 1.5,
  cpuctSchedule: 'lc0-log',
  cpuctBase: 38739,
  cpuctFactor: 3.894,
  fpu: 0,
  fpuStrategy: 'lc0-reduction',
  fpuReduction: 0.33,
  avWeight: 0,
} satisfies SearchOptions;

const noGiniPolicy = createMontyLitePuctPolicy(0);

// Only accept the tested alternatives. Missing or malformed values keep the native preset.
export function centipawnSearchOptionsForParams(params: URLSearchParams) {
  const cpuct = Number(params.get('centipawnCpuct')) === 1 ? 1 : centipawnSearchOptions.cpuct;
  const gini = params.get('centipawnGini')?.trim();
  return { ...centipawnSearchOptions, cpuct, searchPolicy: gini && Number(gini) === 0 ? noGiniPolicy : montyLitePuctPolicy };
}

export function centipawnSearchOptionsForPlay(params: URLSearchParams, visits: number) {
  return {
    ...centipawnSearchOptionsForParams(params),
    visits,
    // Same visit-argmax once the leader cannot be caught. See docs/play_early_stop_2026-10.md.
    earlyStop: 'root-dominance',
    batchSize: Math.max(1, Math.min(32, visits)),
    includePv: true,
  } satisfies SearchOptions;
}
