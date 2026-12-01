import json
import sqlite3

from text2splat.chat_store import ChatStore


def test_equal_timestamp_legacy_turns_keep_acceptance_order_after_upgrade(tmp_path, monkeypatch):
    cid = 'c' * 32
    stamp = '2026-12-01T10:00:00Z'
    old = []
    with sqlite3.connect(tmp_path / 'chat.sqlite3') as db:
        db.execute('CREATE TABLE conversations (id TEXT PRIMARY KEY, created TEXT NOT NULL)')
        db.execute('CREATE TABLE turns (id TEXT PRIMARY KEY, conversation TEXT NOT NULL, '
                   'request_key TEXT UNIQUE NOT NULL, payload TEXT NOT NULL, created TEXT NOT NULL)')
        db.execute('CREATE INDEX conversation_turns ON turns(conversation, created)')
        db.execute('INSERT INTO conversations VALUES (?,?)', (cid, stamp))
        for tid, key, message in [('f' * 32, 'first', '青瓷花瓶'), ('a' * 32, 'revision', '改成陶土')]:
            turn = dict(id=tid, conversationId=cid, requestConversationId=cid, requestKey=key,
                        status='COMPLETED', message=message, createdAt=stamp, assistant='收到', jobId=None)
            old.append(turn)
            db.execute('INSERT INTO turns VALUES (?,?,?,?,?)', (tid, cid, key, json.dumps(turn), stamp))

    monkeypatch.setattr('text2splat.chat_store.now', lambda: stamp)
    store = ChatStore(tmp_path)
    assert store.conversation(cid)['turns'] == old
    assert store.create('改成陶土', cid, 'revision') == (old[1], False)
    new, created = store.create('沿用刚才的材质', cid, 'next')
    assert created
    with store.connection() as db:
        db.execute('VACUUM')
    reopened = ChatStore(tmp_path)
    assert reopened.conversation(cid)['turns'] == [*old, new]
    assert reopened.pending() == [new]
    assert reopened.by_request('next') == new
