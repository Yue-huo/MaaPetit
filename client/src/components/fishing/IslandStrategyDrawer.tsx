import { useMemo, useState } from 'react';
import clsx from 'clsx';
import { Trophy } from 'lucide-react';
import type { FishingStatsResponse } from '@/utils/fishingStats';
import {
  compareStrategies, minimum, strategyScopes, type Goal, type StrategyRow,
} from '@/utils/fishingStrategy';

type View = 'summary' | 'route' | 'cast' | 'pair';
const views = { summary: '总览', route: '寻路', cast: '抛竿', pair: '搭配' } as const;

export function IslandStrategyDrawer({ stats, isLight, onInteract }: {
  stats: FishingStatsResponse | null;
  isLight: boolean;
  onInteract: () => void;
}) {
  const [selected, setSelected] = useState('');
  const [goal, setGoal] = useState<Goal>('speed');
  const [view, setView] = useState<View>('summary');
  const scopes = useMemo(() => strategyScopes(stats), [stats]);
  const key = scopes.has(selected) ? selected : scopes.keys().next().value;
  const scope = key && scopes.get(key);
  const result = useMemo(() => scope && compareStrategies(scope, goal), [scope, goal]);
  if (!scope || !result) return (
    <div className="py-5 text-center text-[11px] leading-5">
      <strong>还没有可分析的策略记录</strong>
      <p className="opacity-75">在鱼塘或海岸完成一次至少 30 秒的抛竿钓鱼后查看。<br />
        缺少目标鱼影或策略的旧场次仍可在「场次对比」查看。</p>
    </div>
  );

  const { winner, eligible, overall, session, version, route, cast, pair } = result;
  const active = !scope.pond && (view === 'route' || view === 'pair') ? 'summary' : view;
  const unit = goal === 'speed' ? ' 条/时' : '%';
  const value = (row: StrategyRow) => row[goal].toFixed(1) + unit;
  const chip = (checked: boolean) => clsx(
    'rounded-lg px-2 py-1 font-semibold transition-colors',
    checked ? isLight ? 'bg-sky-100 text-sky-800' : 'bg-sky-400/20 text-sky-200'
      : 'opacity-75 hover:bg-slate-400/15 hover:opacity-100',
  );
  const highlights: [string, StrategyRow | undefined][] = [
    ['单场', session], ['版本', version[0]],
  ];
  if (scope.pond) highlights.push(['寻路', route[0]]);
  highlights.push(['抛竿', cast[0]]);
  if (scope.pond) highlights.push(['搭配', pair[0]]);
  const rows = active === 'summary' ? [] : result[active];
  const peak = rows[0]?.[goal] || 1;
  return (
    <div data-no-drag="true" onWheel={onInteract} onClick={onInteract}
      className="space-y-1.5 text-[10px] tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-1">
        <div className="flex flex-wrap">
          {Array.from(scopes.keys(), name => (
            <button type="button" key={name} aria-pressed={key === name}
              className={chip(key === name)} onClick={() => setSelected(name)}>{name}</button>
          ))}
        </div>
        <div className="flex rounded-xl bg-slate-500/10 p-0.5">
          {(['speed', 'rate'] as const).map(g => (
            <button type="button" key={g} aria-pressed={goal === g}
              className={chip(goal === g)} onClick={() => setGoal(g)}>
              {g === 'speed' ? '效率' : '上鱼率'}
            </button>
          ))}
        </div>
      </div>
      <div className={clsx('rounded-[14px] border px-3 py-2',
        isLight ? 'border-teal-500/25 bg-teal-400/10 text-teal-900'
          : 'border-teal-300/20 bg-teal-300/10 text-teal-100')}>
        <div className="flex items-center justify-between gap-1 font-semibold">
          <span className="flex items-center gap-1"><Trophy size={12} />
            {scope.pond ? '搭配推荐' : '抛竿推荐'} · {goal === 'speed' ? '效率优先' : '上鱼率优先'}
          </span>
          <span>历史 {overall.count} 场 · 均值 {value(overall)}</span>
        </div>
        {winner ? (
          <>
            <div className="my-1 flex items-center justify-between gap-1 text-xs font-bold">
              <span>{winner.name}</span><span className="shrink-0">{value(winner)}</span>
            </div>
            <div>{winner.count} 场 · {winner.attempts} 竿 · 比达标次名高 {(
              winner[goal] - eligible[1][goal]).toFixed(1)}{goal === 'speed' ? unit : ' 个百分点'}</div>
          </>
        ) : (
          <p className="mt-1 font-semibold">{eligible.length < 2
            ? '达标方案不足两组，暂不推荐。' : '达标方案并列第一，暂不推荐单一方案。'}</p>
        )}
      </div>
      <div className="flex items-center justify-between">
        <div className="flex gap-1">
          {(Object.keys(views) as View[]).filter(v => scope.pond || v === 'summary' || v === 'cast')
            .map(v => <button key={v} type="button" aria-pressed={active === v}
              className={chip(active === v)} onClick={() => setView(v)}>{views[v]}</button>)}
        </div>
        <span className="opacity-75">{active === 'summary' ? '各项最高值 · 含小样本' : '按所选指标排序'}</span>
      </div>
      {active === 'summary' ? (
        <div className="divide-y divide-slate-400/20 rounded-xl bg-slate-500/[0.07] px-2">
          {highlights.map(([title, row]) => (
            <div key={title} className="flex items-center gap-2 py-1.5">
              <span className="opacity-70">{title}</span>
              <strong className="min-w-0 flex-1 break-words">{row?.name || '未记录'}</strong>
              {row && <><span className="opacity-70">{row.count}场</span><b>{value(row)}</b></>}
            </div>
          ))}
        </div>
      ) : (
        <div key={active + key + goal} className="max-h-[156px] space-y-1.5 overflow-y-auto pr-1">
          {!rows.length && <p className="py-3 text-center">暂无完整的{views[active]}记录</p>}
          {rows.map(row => (
            <div key={row.name} className="space-y-1 rounded-xl bg-slate-500/[0.08] px-2.5 py-1.5">
              <div className="flex items-center gap-2 font-bold">
                <span className="flex-1 break-words">{row.name}</span>
                {!row.ready && <span className="font-normal opacity-70">样本少</span>}
                {winner === row && <span className={isLight ? 'text-teal-700' : 'text-teal-200'}>推荐</span>}
                <span>{value(row)}</span>
              </div>
              <div className="h-1 overflow-hidden rounded-full bg-slate-400/20">
                <div className="h-full rounded-full bg-gradient-to-r from-sky-400 to-teal-400"
                  style={{ width: (100 * row[goal] / peak) + '%' }} />
              </div>
              <div className="flex flex-wrap justify-between gap-1 opacity-80">
                <span>{row.count}场 · {(row.seconds / 60).toFixed(1)}分 · {row.attempts}竿 · {row.caught}条</span>
                <span>{goal === 'speed' ? '上鱼率 ' + row.rate + '%' : row.speed + ' 条/时'} · 失败率 {row.failure}%</span>
              </div>
            </div>
          ))}
        </div>
      )}
      <p className="text-[9.5px] leading-4 opacity-75">
        推荐门槛为每组至少 {minimum.sessions} 场、{minimum.casts} 竿、{minimum.seconds / 60} 分钟。跨版本统计已结束、满 30 秒且有抛竿的场次。
      </p>
    </div>
  );
}
