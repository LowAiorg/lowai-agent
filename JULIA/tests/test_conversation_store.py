import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conversation_store import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def test_one_file_per_conversation_with_title_and_restore(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / 'conversations'
            store = ConversationStore(directory)
            store.new('Primera')
            store.append('user', 'hola')
            cid = store.conversation_id
            store.set_title(cid, 'Título del modelo')
            path = directory / f'{cid}.json'
            self.assertTrue(path.exists())
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            restored = ConversationStore(directory)
            self.assertEqual(restored.conversation_id, cid)
            self.assertEqual(restored.title, 'Título del modelo')
            self.assertEqual([message['text'] for message in restored.messages], ['hola'])

    def test_multiple_conversations_are_listed_and_selectable(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConversationStore(Path(d) / 'conversations')
            first = store.new('Primera')
            store.append('user', 'uno')
            second = store.new('Segunda')
            store.append('user', 'dos')
            titles = [item['title'] for item in store.list()]
            self.assertIn('Primera', titles)
            self.assertIn('Segunda', titles)
            store.select(first['id'])
            self.assertEqual([message['text'] for message in store.messages], ['uno'])
            store.select(second['id'])
            self.assertEqual([message['text'] for message in store.messages], ['dos'])

    def test_migrates_legacy_chat_history(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            legacy = home / 'chat' / 'history.json'
            legacy.parent.mkdir(parents=True)
            legacy.write_text(json.dumps({
                'version': 1,
                'legacy_imported': True,
                'messages': [
                    {'role': 'user', 'text': 'antes', 'timestamp': '2026-01-01T10:00:00+00:00'},
                    {'role': 'assistant', 'text': 'respuesta', 'timestamp': '2026-01-01T10:00:01+00:00'},
                ],
            }), encoding='utf-8')
            store = ConversationStore(home / 'conversations')
            self.assertEqual(store.title, 'Historial anterior')
            self.assertEqual([message['text'] for message in store.messages], ['antes', 'respuesta'])
            self.assertTrue(store.legacy_imported)

    def test_legacy_import_dedups_and_sets_marker(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConversationStore(Path(d) / 'conversations')
            store.append('user', 'hola')
            store.append('assistant', 'buenas')
            self.assertTrue(store.import_legacy([
                {'role': 'user', 'text': 'hola'},
                {'role': 'assistant', 'text': 'buenas'},
                {'role': 'user', 'text': 'nuevo'},
            ]))
            legacy = next(item for item in store.list() if item['title'] == 'Historial anterior')
            store.select(legacy['id'])
            self.assertEqual([message['text'] for message in store.messages], ['nuevo'])
            self.assertFalse(store.import_legacy([{'role': 'user', 'text': 'otra'}]))

    def test_corrupt_conversation_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / 'conversations'
            directory.mkdir()
            broken = directory / 'broken.json'
            broken.write_text('{no json', encoding='utf-8')
            store = ConversationStore(directory)
            self.assertTrue(store.active is not None)
            self.assertEqual(broken.read_text(encoding='utf-8'), '{no json')

    def test_malformed_json_shapes_do_not_break_startup(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / 'conversations'
            directory.mkdir()
            (directory / 'null.json').write_text('null', encoding='utf-8')
            (directory / 'list.json').write_text('[]', encoding='utf-8')
            (directory / 'text.json').write_text('"x"', encoding='utf-8')
            (directory / 'bad_messages.json').write_text(json.dumps({
                'version': 1, 'id': 'bad', 'messages': ['hola']
            }), encoding='utf-8')
            (directory / 'bad_title.json').write_text(json.dumps({
                'version': 1, 'id': 'ok', 'title': 7, 'messages': []
            }), encoding='utf-8')
            store = ConversationStore(directory)
            self.assertTrue(store.active is not None)
            self.assertEqual(store.active['id'], 'ok')
            self.assertEqual(store.title, 'Nueva conversación')
            self.assertEqual((directory / 'null.json').read_text(), 'null')


if __name__ == '__main__':
    unittest.main()
