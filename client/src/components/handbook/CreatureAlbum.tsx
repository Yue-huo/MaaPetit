import { ChevronDown } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { albumKindLabel, filterCreatureAlbum } from '@/utils/creatureAlbum';
import { handbookName } from '@/utils/handbook';
import type { Creature } from '@/utils/handbookCreatures';
import { CreatureCard } from './CreatureCard';

interface Props {
  detailed: boolean;
  visible: readonly Creature[];
  owned: ReadonlySet<string>;
  onOpen: (id: string) => void;
  onToggle: (id: string) => void;
}

export function CreatureAlbum({ detailed, visible, owned, onOpen, onToggle }: Props) {
  const { t, i18n } = useTranslation();
  const language = i18n.resolvedLanguage ?? i18n.language;
  const groups = filterCreatureAlbum(visible, owned);
  return (
    <div className="@container flex flex-col gap-4">
      {groups.map(({ id, kind, names, collected, total, slots }) => (
        <details
          key={`${kind}:${id}`}
          open
          className="group rounded-[10px] border border-border bg-bg-elevated shadow-[var(--mp-card-shadow)]"
        >
          <summary className="flex flex-wrap cursor-pointer list-none items-center gap-2 px-3 py-3 text-sm [&::-webkit-details-marker]:hidden">
            <ChevronDown size={16} className="shrink-0 -rotate-90 group-open:rotate-0 text-text-secondary" />
            <span className="shrink-0 rounded bg-[var(--mp-accent-soft)] px-1.5 py-0.5 text-xs font-semibold text-accent">
              {t(albumKindLabel[kind])}
            </span>
            <span className="min-w-0 font-semibold text-text-primary [overflow-wrap:anywhere]">
              {names ? handbookName(names, language) : (id ?? t('handbook.otherCreatures'))}
            </span>
            <span className="ml-auto flex flex-wrap items-center gap-2 text-xs font-semibold tabular-nums text-text-secondary">
              <span className={collected === total ? 'text-emerald-700 dark:text-emerald-400' : 'text-accent'}>
                {collected === total ? t('handbook.albumComplete') : t('handbook.albumRemaining', { remaining: total - collected })}
              </span>
              <span aria-hidden="true" className="mp-dex-prog-bar">
                <span
                  className={collected === total ? 'mp-dex-prog-fill ok' : 'mp-dex-prog-fill'}
                  style={{ width: `${(collected / total) * 100}%` }}
                />
              </span>
              {collected} / {total}
            </span>
          </summary>
          <div className="grid grid-cols-2 @[420px]:grid-cols-3 @[780px]:grid-cols-6 gap-3 @[1200px]:gap-4 px-3 pt-2 pb-3">
            {slots.map(({ item, number }) => (
              <CreatureCard
                key={item.id}
                item={item}
                slot={number}
                compact={!detailed}
                checked={owned.has(item.id)}
                onOpen={onOpen}
                onToggle={onToggle}
              />
            ))}
          </div>
        </details>
      ))}
    </div>
  );
}
