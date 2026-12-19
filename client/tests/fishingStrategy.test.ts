import { describe, expect, it } from 'vitest';
import { compareStrategies, strategyScopes } from '@/utils/fishingStrategy';
import type { FishingStatsResponse } from '@/utils/fishingStats';

function sample(route = 'white_line', cast = 'flick_cast', catches = 8, casts = 10, duration = 300) {
  return {
    mode: 'inland_lake', status: 'completed', casts, catches, duration_secs: duration,
    meta: { target_quality: 'all', patrol_strategy: route, cast_strategy: cast },
    app_version: '0.3.0',
  };
}

function scopes(...sessions: ReturnType<typeof sample>[]) {
  return strategyScopes({ stats: { days: { '2026-01-01': { sessions } } } } as FishingStatsResponse);
}
const pond = (...sessions: ReturnType<typeof sample>[]) => scopes(...sessions).get('鱼塘 · 全部鱼影')!;

describe('island strategy comparisons', () => {
  it('keeps fish targets and venues separate and ignores running or short sessions', () => {
    const gold = sample();
    gold.meta.target_quality = 'gold_only';
    const data = scopes(gold, sample(), { ...sample(), mode: 'coastal' },
      { ...sample(), status: 'running' }, sample(undefined, undefined, 1, 1, 29),
      { ...sample(), mode: 'assist' }, sample('unknown', 'constructor'));
    expect(data.size).toBe(3);
    expect(data.get('鱼塘 · 全部鱼影')?.samples).toHaveLength(1);
    const sea = compareStrategies(data.get('海岸 · 全部鱼影')!, 'speed');
    expect(sea.route).toEqual([]);
    expect(sea.pair).toEqual(sea.cast);
  });

  it('weights by duration and casts including stopped sessions with zero fish', () => {
    const result = compareStrategies(pond(sample(), {
      ...sample('white_line', 'flick_cast', 0, 30, 900), status: 'stopped',
    }), 'speed');
    expect(result.overall).toMatchObject({ speed: 24, rate: 20, count: 2 });
    expect(result.version[0].speed).toBe(24);
    expect(result.winner).toBeNull();
  });

  it('changes the recommendation by goal and excludes a one-session outlier', () => {
    const a = sample();
    const b = sample('inner_bank', 'adaptive_flick', 10, 20);
    const group = pond(a, a, b, b, sample('water_edge', 'center_recheck', 20, 20));
    expect(compareStrategies(group, 'speed').winner?.name).toBe('分段环塘内岸 × 甩狙 2.0');
    expect(compareStrategies(group, 'rate').winner?.name).toBe('白线寻路 × 直推快瞄');
    expect(compareStrategies(group, 'speed').pair).toHaveLength(3);
  });

  it('does not invent pairings, break ties or recommend insufficient samples', () => {
    const a = sample();
    const b = sample('white_line_legacy', 'independent_reticle');
    const result = compareStrategies(pond(a, a, b, b, sample('', 'center_recheck')), 'speed');
    expect(result.pair).toHaveLength(2);
    expect(result.cast).toHaveLength(3);
    expect(result.winner).toBeNull();
    for (const weak of [sample('water_edge', 'adaptive_flick', 3, 5),
      sample('water_edge', 'adaptive_flick', 10, 10, 299)]) {
      expect(compareStrategies(pond(a, a, weak, weak), 'speed').winner).toBeNull();
    }
    expect(strategyScopes(null).size).toBe(0);
  });
});
