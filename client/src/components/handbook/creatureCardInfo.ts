import type { TFunction } from 'i18next';
import type { Creature } from '@/utils/handbookCreatures';

export function creatureCardInfo(item: Creature, language: string, t: TFunction) {
  const label = (key: string) => t(`handbook.labels.${key}`, { defaultValue: key });
  const rankText = label(item.rank === 3 ? 'gold' : item.rank === 2 ? 'purple' : 'common');
  const area = item.where === 'hexia' || item.where === 'tafa' ? item.where
    : item.where.startsWith('starsea') ? 'starsea' : 'home';
  const whereText = t(`handbook.whereShort.${area}`);
  const locText = item.habitat ? `${whereText} · ${label(item.habitat)}` : whereText;
  const seasonPart = item.seasons.length === 0 || item.seasons.length >= 4
    ? label('yearRound')
    : item.seasons.map(label).join(language.toLowerCase().startsWith('zh') ? '' : '/');
  // Weather and time can both be required (e.g. daytime snow for the palm anemone).
  const restrictions = [item.time, item.weather].filter((value) => value !== 'all');
  const timePart = restrictions.length ? restrictions.map(label).join(' · ') : label('allDay');
  const isSeasonRestricted = item.seasons.length === 1;
  const isTimeRestricted = restrictions.length > 0;
  return { rankText, locText, seasonPart, timePart, isSeasonRestricted, isTimeRestricted };
}

export function creatureThumbClass(rank: number) {
  if (rank === 3) {
    return 'bg-[#fff8e6] border-[#f3d796] dark:bg-[rgba(245,177,74,0.14)] dark:border-[rgba(245,177,74,0.38)]';
  }
  if (rank === 2) {
    return 'bg-[#f5effe] border-[#decdf9] dark:bg-[rgba(168,122,255,0.15)] dark:border-[rgba(168,122,255,0.38)]';
  }
  return 'bg-[#edf5ff] border-[#c5ddfc] dark:bg-[rgba(96,165,250,0.16)] dark:border-[rgba(96,165,250,0.36)]';
}

export function creatureRankTagClass(rank: number) {
  if (rank === 3) {
    return 'bg-[#fff8e6] text-[#925c0b] dark:bg-[rgba(245,177,74,0.14)] dark:text-[#f7ca7c] font-semibold';
  }
  if (rank === 2) {
    return 'bg-[#f5effe] text-[#6d31c8] dark:bg-[rgba(168,122,255,0.15)] dark:text-[#d1b5ff] font-semibold';
  }
  return 'bg-[#edf5ff] text-[#2563eb] dark:bg-[rgba(96,165,250,0.16)] dark:text-[#93c5fd] font-semibold';
}
