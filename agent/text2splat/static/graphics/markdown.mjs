// Minimal, zero-dependency, XSS-safe Markdown renderer using DOM nodes only.
// Never assigns innerHTML; only creates safe HTTPS/HTTP links without executing scripts.

function appendInline(doc, parent, text) {
  const pattern = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index;
    if (start > last) parent.append(doc.createTextNode(text.slice(last, start)));
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      const strong = doc.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.append(strong);
    } else if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      const code = doc.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.append(code);
    } else if (token.startsWith("[") && token.includes("](") && token.endsWith(")")) {
      const linkMatch = token.match(/^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)$/);
      if (linkMatch) {
        const [, label, url] = linkMatch;
        const a = doc.createElement("a");
        a.textContent = label;
        a.href = url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        parent.append(a);
      } else {
        parent.append(doc.createTextNode(token));
      }
    } else {
      parent.append(doc.createTextNode(token));
    }
    last = start + token.length;
  }
  if (last < text.length) parent.append(doc.createTextNode(text.slice(last)));
}

export function renderMarkdown(doc, text) {
  const fragment = doc.createDocumentFragment();
  const normalized = String(text ?? "").replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }
    if (line.trimStart().startsWith("```")) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !lines[index].trimStart().startsWith("```")) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const pre = doc.createElement("pre");
      const code = doc.createElement("code");
      code.textContent = codeLines.join("\n");
      pre.append(code);
      fragment.append(pre);
      continue;
    }
    if (/^\s*[-*•]\s+/.test(line)) {
      const ul = doc.createElement("ul");
      while (index < lines.length && /^\s*[-*•]\s+/.test(lines[index])) {
        const li = doc.createElement("li");
        appendInline(doc, li, lines[index].replace(/^\s*[-*•]\s+/, ""));
        ul.append(li);
        index += 1;
      }
      fragment.append(ul);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const ol = doc.createElement("ol");
      while (index < lines.length && /^\s*\d+\.\s+/.test(lines[index])) {
        const li = doc.createElement("li");
        appendInline(doc, li, lines[index].replace(/^\s*\d+\.\s+/, ""));
        ol.append(li);
        index += 1;
      }
      fragment.append(ol);
      continue;
    }
    const paragraphLines = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      !lines[index].trimStart().startsWith("```") &&
      !/^\s*[-*•]\s+/.test(lines[index]) &&
      !/^\s*\d+\.\s+/.test(lines[index])
    ) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    const p = doc.createElement("p");
    paragraphLines.forEach((part, idx) => {
      if (idx > 0) p.append(doc.createElement("br"));
      appendInline(doc, p, part);
    });
    fragment.append(p);
  }
  return fragment;
}
