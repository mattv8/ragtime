import { describe, expect, it } from 'vitest';
import { groupStateChanges } from './solidworksPdmAccessGrant';

describe('groupStateChanges', () => {
  it('groups state changes by workflow and detects mixed rights', () => {
    const groups = groupStateChanges([
      { kind: 'state', target: 'A / One', add: ['read_file_contents'], remove: [] },
      { kind: 'state', target: 'A / Two', add: ['check_out_file'], remove: [] },
      { kind: 'state', target: 'B / One', add: [], remove: [] },
    ]);
    expect(groups.map(({ workflow, uniform }) => [workflow, uniform])).toEqual([
      ['A', false],
      ['B', true],
    ]);
  });
});
