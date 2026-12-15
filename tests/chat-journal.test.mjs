import test from 'node:test';
import assert from 'node:assert/strict';
import {
  readPendingChat,
  preparePendingChat,
  clearPendingChat,
  discardPendingChat,
  isDeterministicChatRejection,
  readPromptDraft,
  savePromptDraft,
  clearPromptDraft,
} from '../agent/text2splat/static/graphics/chat-journal.mjs';
const memory = () => { const data = new Map(); return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k)}; };
const body = JSON.stringify({message:'你好', conversationId:null});
test('chat journal restores original message and idempotency key',()=>{
  const store=memory(), first=preparePendingChat(store,body);
  assert.deepEqual(readPendingChat(store),first);
  assert.deepEqual(preparePendingChat(store,body),first);
  clearPendingChat(store,'another-key');
  assert.deepEqual(readPendingChat(store),first);
  clearPendingChat(store,first.key);
  assert.equal(readPendingChat(store),null);
});
test('an unresolved message cannot be silently replaced by a different send',()=>{
  const store=memory(), first=preparePendingChat(store,body);
  assert.throws(()=>preparePendingChat(store,JSON.stringify({message:'生成花瓶',conversationId:null})),/尚未确认/);
  assert.deepEqual(readPendingChat(store),first);
});
test('corrupted storage and unavailable storage fail before a send',()=>{
  assert.throws(()=>readPendingChat({getItem:()=>'{'}),/无法读取/);
  assert.throws(()=>preparePendingChat({getItem:()=>null,setItem:()=>{throw new Error('unavailable');}},body),/unavailable/);
});
test('deterministic 4xx rejections are distinguished from ambiguous failures',()=>{
  for (const status of [400, 403, 404, 422]) {
    assert.equal(isDeterministicChatRejection(status), true);
  }
  for (const status of [undefined, null, 0, 200, 408, 429, 500, 502, 503]) {
    assert.equal(isDeterministicChatRejection(status), false);
  }
});
test('explicit discard clears pending and corrupted chat journal records',()=>{
  const store=memory();
  preparePendingChat(store,body);
  discardPendingChat(store);
  assert.equal(readPendingChat(store),null);
  store.setItem('text2splat.pending-chat.v1','{corrupted');
  discardPendingChat(store);
  assert.equal(readPendingChat(store),null);
});
test('prompt drafts preserve multiline content across simulated refresh', () => {
  const store = memory();
  const multiline = '第一行：红木材质，哑光漆面。\n第二行：边缘倒角 2mm，底部刻字。';
  savePromptDraft(store, null, multiline);
  assert.equal(readPromptDraft(store, null), multiline);
  clearPromptDraft(store, null);
  assert.equal(readPromptDraft(store, null), '');
});
test('prompt drafts are scoped per conversation and new draft', () => {
  const store = memory();
  savePromptDraft(store, null, '新对话草稿');
  savePromptDraft(store, 'conv-123', '会话123草稿');
  savePromptDraft(store, 'conv-456', '会话456草稿');
  assert.equal(readPromptDraft(store, null), '新对话草稿');
  assert.equal(readPromptDraft(store, 'conv-123'), '会话123草稿');
  assert.equal(readPromptDraft(store, 'conv-456'), '会话456草稿');
  clearPromptDraft(store, 'conv-123');
  assert.equal(readPromptDraft(store, 'conv-123'), '');
  assert.equal(readPromptDraft(store, null), '新对话草稿');
  assert.equal(readPromptDraft(store, 'conv-456'), '会话456草稿');
});
test('prompt draft handles empty saves and storage exceptions gracefully', () => {
  const store = memory();
  savePromptDraft(store, 'c1', 'test');
  savePromptDraft(store, 'c1', '');
  assert.equal(readPromptDraft(store, 'c1'), '');

  const brokenStore = {
    getItem: () => { throw new Error('storage error'); },
    setItem: () => { throw new Error('quota error'); },
    removeItem: () => { throw new Error('remove error'); },
  };
  assert.doesNotThrow(() => savePromptDraft(brokenStore, null, 'draft'));
  assert.equal(readPromptDraft(brokenStore, null), '');
  assert.doesNotThrow(() => clearPromptDraft(brokenStore, null));
});

