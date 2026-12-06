import { describe, it, expect } from "vitest";
import type { Root } from "mdast";
import { linkIdentifiers } from "./linkIdentifiers";

describe("linkIdentifiers", () => {
  it("links ids in nested text and leaves existing links alone", () => {
    const tree: Root = {
      type: "root",
      children: [
        {
          type: "paragraph",
          children: [
            { type: "strong", children: [{ type: "text", value: "NCT00436618 done; PMID 12345678." }] },
            { type: "link", url: "https://x.org", children: [{ type: "text", value: "NCT11111111" }] },
          ],
        },
      ],
    };
    linkIdentifiers()(tree);
    expect(tree).toEqual({
      type: "root",
      children: [
        {
          type: "paragraph",
          children: [
            {
              type: "strong",
              children: [
                {
                  type: "link",
                  url: "https://clinicaltrials.gov/study/NCT00436618",
                  children: [{ type: "text", value: "NCT00436618" }],
                },
                { type: "text", value: " done; " },
                {
                  type: "link",
                  url: "https://pubmed.ncbi.nlm.nih.gov/12345678/",
                  children: [{ type: "text", value: "PMID: 12345678" }],
                },
                { type: "text", value: "." },
              ],
            },
            { type: "link", url: "https://x.org", children: [{ type: "text", value: "NCT11111111" }] },
          ],
        },
      ],
    });
  });
});
