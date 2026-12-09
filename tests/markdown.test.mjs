import test from 'node:test';
import assert from 'node:assert/strict';
import { renderMarkdown } from '../agent/text2splat/static/graphics/markdown.mjs';

function makeDoc() {
  const node = (tag, text = '') => {
    const el = { tag, children: [], textContent: text };
    el.append = (...items) => {
      for (const item of items) {
        if (item.tag === '#fragment') el.children.push(...item.children);
        else el.children.push(item);
      }
    };
    return el;
  };
  return {
    createDocumentFragment: () => node('#fragment'),
    createElement: (tag) => node(tag),
    createTextNode: (text) => ({ tag: '#text', textContent: text }),
  };
}

function collectText(el) {
  if (el.tag === '#text' || !el.children?.length) return el.textContent || '';
  return el.children.map(collectText).join('');
}

test('renderMarkdown builds structured lists, bold, inline code and code blocks', () => {
  const doc = makeDoc();
  const root = renderMarkdown(doc, [
    '建议采用 **哑光青瓷** 搭配 `卷草纹`。',
    '',
    '- 轮廓保持完整对称',
    '- 增加清晰浮雕纹理',
    '',
    '1. 先出参考图',
    '2. 再环拍 12 张视图',
    '',
    '```text',
    '记住我的偏好：哑光青瓷。',
    '```',
  ].join('\n'));
  assert.deepEqual(root.children.map((c) => c.tag), ['p', 'ul', 'ol', 'pre']);
  assert.equal(root.children[0].children.some((c) => c.tag === 'strong' && c.textContent === '哑光青瓷'), true);
  assert.equal(root.children[0].children.some((c) => c.tag === 'code' && c.textContent === '卷草纹'), true);
  assert.equal(root.children[1].children.length, 2);
  assert.equal(root.children[2].children.length, 2);
  assert.equal(root.children[3].children[0].tag, 'code');
  assert.equal(root.children[3].children[0].textContent, '记住我的偏好：哑光青瓷。');
});

test('renderMarkdown neutralizes raw HTML and script payloads as text', () => {
  const doc = makeDoc();
  const payload = '<script>alert(1)</script><img src=x onerror=alert(2)>';
  const root = renderMarkdown(doc, payload);
  assert.deepEqual(root.children.map((c) => c.tag), ['p']);
  assert.equal(root.children[0].children.every((c) => c.tag === '#text'), true);
  assert.equal(collectText(root), payload);
});
