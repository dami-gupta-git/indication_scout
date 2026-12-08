// Literature PMID lists split for display.

// A mixed paper is in both stored lists (supporting = supporting+mixed, contradicting = contradicting+mixed). Show it
// once under its own heading so a supportive-on-balance paper does not read as contradicting.
export function splitByDirection(
  supporting: string[],
  contradicting: string[],
): [string, string[]][] {
  const against = new Set(contradicting);
  const mixed = supporting.filter((p) => against.has(p));
  const mixedSet = new Set(mixed);
  return [
    ["Supporting", supporting.filter((p) => !against.has(p))],
    ["Contradicting", contradicting.filter((p) => !mixedSet.has(p))],
    ["Mixed (supporting on some outcomes, contradicting on others)", mixed],
  ];
}
