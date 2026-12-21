import { describe, it, expect } from "vitest";
import { linkEntries, negativeResultPmids } from "./trialResults";

describe("linkEntries", () => {
  it("orders rows by NCT id", () => {
    expect(linkEntries({ NCT00000002: ["22222222"], NCT00000001: ["11111111", "33333333"] })).toEqual([
      ["NCT00000001", ["11111111", "33333333"]],
      ["NCT00000002", ["22222222"]],
    ]);
  });

  it("is empty when the map is absent", () => {
    expect(linkEntries(undefined)).toEqual([]);
  });
});

describe("negativeResultPmids", () => {
  it.each([
    ["NCT01101438", ["35608580"]],
    ["NCT00000002", []],
  ])("returns the PMIDs for %s", (nctId, pmids) => {
    expect(negativeResultPmids({ NCT01101438: ["35608580"] }, nctId)).toEqual(pmids);
  });

  it("is empty when no links were computed", () => {
    expect(negativeResultPmids(undefined, "NCT01101438")).toEqual([]);
  });
});
