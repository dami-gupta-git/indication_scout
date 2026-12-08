import { describe, it, expect } from "vitest";
import { splitByDirection } from "./pmidDirection";

describe("splitByDirection", () => {
  it("shows a paper in both stored lists once, under Mixed", () => {
    expect(splitByDirection(["1", "2", "3"], ["3", "4"])).toEqual([
      ["Supporting", ["1", "2"]],
      ["Contradicting", ["4"]],
      ["Mixed (supporting on some outcomes, contradicting on others)", ["3"]],
    ]);
  });
});
