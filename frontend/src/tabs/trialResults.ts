// Paper-to-trial matches for the trials tab: the label a trial row carries and the rows of each disagreement list.

export const NEGATIVE_RESULT_LABEL = "Negative result reported for this drug";

// [NCT id, PMIDs] rows of one match map, ordered by NCT id.
export function linkEntries(links: Record<string, string[]> | undefined): [string, string[]][] {
  return Object.entries(links ?? {}).sort(([left], [right]) => left.localeCompare(right));
}

// PMIDs of the negative primary report for one trial; empty when the trial carries no label.
export function negativeResultPmids(
  negativeResults: Record<string, string[]> | undefined,
  nctId: string,
): string[] {
  return negativeResults?.[nctId] ?? [];
}
