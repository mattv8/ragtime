import { describe, expect, it } from 'vitest';
import type { AvailableModel } from '@/types';
import {
  formatContextWindowShort,
  initSelectedFromAllowed,
  parseScopedModelKey,
  selectNextDefaultModel,
  toggleScopedModelSelection,
  toScopedModelIdentifier,
} from './modelSelection';

const model = (provider: string, id: string, is_latest = false) =>
  ({ provider, id, name: id, is_latest }) as AvailableModel;
const models = [model('openai', 'vendor/a'), model('openai', 'b', true), model('other', 'b', true)];

describe('model selection', () => {
  it('creates and parses scoped keys at the first delimiter', () => {
    expect(toScopedModelIdentifier(models[0])).toBe('openai::vendor/a');
    expect(parseScopedModelKey('p::a::b')).toEqual({ provider: 'p', modelId: 'a::b' });
    expect(parseScopedModelKey('a')).toEqual({ provider: '', modelId: 'a' });
  });
  it('toggles with optional same-id replacement', () => {
    const selected = new Set(['other::b', 'b']);
    expect(toggleScopedModelSelection(selected, models[1])).toEqual(new Set(['openai::b']));
    expect(toggleScopedModelSelection(selected, models[1], { replaceSameModelId: false })).toEqual(
      new Set(['other::b', 'b', 'openai::b']),
    );
    expect(toggleScopedModelSelection(new Set(['openai::b']), models[1])).toEqual(new Set());
  });
  it('initializes legacy and scoped selections and empty policies', () => {
    expect(initSelectedFromAllowed(models, [])).toEqual(
      new Set(models.map(toScopedModelIdentifier)),
    );
    expect(initSelectedFromAllowed(models, [], { emptyMeansAll: false })).toEqual(new Set());
    expect(initSelectedFromAllowed(models, ['a'])).toEqual(new Set(['openai::vendor/a']));
    expect(initSelectedFromAllowed(models, ['openai::a', 'b'])).toEqual(
      new Set(['openai::vendor/a']),
    );
  });
  it('prioritizes preferred latest, preferred, latest, then first', () => {
    const all = new Set(models.map(toScopedModelIdentifier));
    expect(selectNextDefaultModel(models, all, 'openai')).toBe(models[1]);
    expect(
      selectNextDefaultModel(models, new Set(['openai::vendor/a', 'other::b']), 'openai'),
    ).toBe(models[0]);
    expect(selectNextDefaultModel(models, all, 'none')).toBe(models[1]);
    expect(selectNextDefaultModel(models, new Set(['openai::vendor/a']))).toBe(models[0]);
    expect(selectNextDefaultModel(models, new Set())).toBeNull();
  });
  it('formats context sizes', () => {
    expect(
      [null, undefined, 0, 999, 8192, 1_000_000, 1_500_000].map(formatContextWindowShort),
    ).toEqual([null, null, null, '999 context', '8K context', '1M context', '1.5M context']);
  });
});
