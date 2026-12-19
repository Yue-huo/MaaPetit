import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const css = readFileSync(new URL('../src/maapetit.css', import.meta.url), 'utf8');
const stats = readFileSync(new URL('../src/components/TaskStatsPage.tsx', import.meta.url), 'utf8');

describe('statistics page wide-screen content limit', () => {
  it('caps the statistics content at 1280px and centers it', () => {
    expect(css).toMatch(
      /\.mp-stats-scroll > \*\s*\{[^}]*width:\s*100%;[^}]*max-width:\s*1280px;[^}]*margin-inline:\s*auto;/s,
    );
  });

  it('keeps the cap outside @layer components so Tailwind utilities cannot win', () => {
    const layerEnd = css.indexOf('} /* end @layer components */');
    expect(layerEnd).toBeGreaterThan(0);
    expect(css.indexOf('.mp-stats-scroll > *')).toBeGreaterThan(layerEnd);
  });

  it('attaches the cap to the scroll area only, not the page header', () => {
    // 只统计滚动区一处使用该标记：顶栏与报告类型切换条不在限宽范围内。
    expect(stats.match(/mp-stats-scroll/g)).toHaveLength(1);
    expect(stats).toMatch(/className="[^"]*mp-stats-scroll[^"]*overflow-y-auto[^"]*"/);
  });
});
