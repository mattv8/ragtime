import type { PdmAccessChange } from '../api/solidworks';

export interface StateChangeGroup {
  workflow: string;
  changes: PdmAccessChange[];
  uniform: boolean;
}

export function groupStateChanges(changes: PdmAccessChange[]): StateChangeGroup[] {
  const groups = new Map<string, PdmAccessChange[]>();
  for (const change of changes) {
    if (change.kind !== 'state') continue;
    const separator = change.target.indexOf(' / ');
    const workflow = separator < 0 ? change.target : change.target.slice(0, separator);
    const group = groups.get(workflow) ?? [];
    group.push(change);
    groups.set(workflow, group);
  }
  const rightsKey = (change: PdmAccessChange) =>
    JSON.stringify([[...change.add].sort(), [...change.remove].sort()]);
  return Array.from(groups, ([workflow, group]) => ({
    workflow,
    changes: group,
    uniform: group.every((change) => rightsKey(change) === rightsKey(group[0])),
  }));
}
