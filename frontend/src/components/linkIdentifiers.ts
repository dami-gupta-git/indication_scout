// Remark plugin: turn NCT ids and PMIDs in markdown text into link nodes.
// Text already inside a link is left alone; code spans are not text nodes so they are untouched.

import type { Link, Parent, PhrasingContent, Root, Text } from "mdast";
import { nctUrl, pmidLabel, pmidUrl, splitIdentifiers } from "./identifiers";

function toNodes(text: string): PhrasingContent[] {
  return splitIdentifiers(text).map((seg): PhrasingContent => {
    if (seg.kind === "text") return { type: "text", value: seg.value } as Text;
    const url = seg.kind === "nct" ? nctUrl(seg.value) : pmidUrl(seg.value);
    const label = seg.kind === "nct" ? seg.value : pmidLabel(seg.value);
    return { type: "link", url, children: [{ type: "text", value: label }] } as Link;
  });
}

function walk(node: Parent): void {
  if (node.type === "link" || node.type === "linkReference") return;
  const children: Parent["children"] = node.children;
  node.children = children.flatMap((child): Parent["children"] => {
    if (child.type === "text") return toNodes(child.value);
    if ("children" in child) walk(child as Parent);
    return [child];
  });
}

export function linkIdentifiers() {
  return (tree: Root) => walk(tree);
}
