"""One atomic JSON file per conversation under a private directory."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import uuid

DEFAULT_TITLE = 'Nueva conversación'
LEGACY_TITLE = 'Historial anterior'


def _now():
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.directory, 0o700)
        except OSError:
            pass
        self._items = {}
        self.active = None
        self.legacy_marker = self.directory / '.legacy_imported'
        self.legacy_imported = self.legacy_marker.exists()
        self._load()
        self._migrate_old_history()
        if not self._items:
            self.new()
        else:
            self.active = max(self._items.values(), key=lambda item: item.get('updated', ''))

    def _load(self):
        for path in sorted(self.directory.glob('*.json')):
            try:
                item = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(item, dict):
                continue
            messages = item.get('messages')
            if (item.get('version') != 1 or not item.get('id')
                    or not isinstance(messages, list)
                    or not all(isinstance(message, dict) for message in messages)):
                continue
            if not isinstance(item.get('title'), str):
                item['title'] = DEFAULT_TITLE
            if not isinstance(item.get('created'), str):
                item['created'] = _now()
            if not isinstance(item.get('updated'), str):
                item['updated'] = item['created']
            self._items[item['id']] = item

    def _migrate_old_history(self):
        if self._items:
            return
        legacy = self.directory.parent / 'chat' / 'history.json'
        if not legacy.exists():
            return
        try:
            data = json.loads(legacy.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('version') != 1:
                return
            messages = data.get('messages')
            if (not isinstance(messages, list)
                    or not all(isinstance(message, dict) for message in messages)):
                return
            item = self._new_conversation(LEGACY_TITLE)
            item['messages'] = [message for message in messages
                                if message.get('role') in ('user', 'assistant', 'tool', 'error')
                                and isinstance(message.get('text'), str)]
            if item['messages']:
                item['created'] = item['messages'][0].get('timestamp') or item['created']
                item['updated'] = item['messages'][-1].get('timestamp') or item['updated']
            self._save(item)
            self._items[item['id']] = item
            if data.get('legacy_imported'):
                self.legacy_marker.write_text('1\n', encoding='utf-8')
                self.legacy_imported = True
        except (OSError, ValueError, TypeError):
            return

    def _new_conversation(self, title=DEFAULT_TITLE):
        now = _now()
        return {'version': 1, 'id': str(uuid.uuid4()), 'title': title,
                'created': now, 'updated': now, 'messages': []}

    def new(self, title=DEFAULT_TITLE):
        item = self._new_conversation(title)
        self._save(item)
        self._items[item['id']] = item
        self.active = item
        return item

    def select(self, conversation_id):
        item = self._items.get(conversation_id)
        if item is not None:
            self.active = item
        return item

    @property
    def messages(self):
        return self.active['messages'] if self.active else []

    @property
    def title(self):
        return self.active.get('title', DEFAULT_TITLE) if self.active else DEFAULT_TITLE

    @property
    def conversation_id(self):
        return self.active.get('id') if self.active else None

    def list(self):
        result = []
        for item in sorted(self._items.values(), key=lambda value: value.get('updated', ''), reverse=True):
            result.append({'id': item['id'], 'title': item.get('title', DEFAULT_TITLE),
                           'created': item.get('created', ''), 'updated': item.get('updated', ''),
                           'message_count': len(item.get('messages', []))})
        return result

    def append(self, role, text, **metadata):
        if self.active is None:
            self.new()
        if role not in ('user', 'assistant', 'tool', 'error') or not isinstance(text, str):
            raise ValueError('Mensaje de historial no válido')
        message = {'id': str(uuid.uuid4()), 'role': role, 'text': text,
                   'timestamp': _now(), **metadata}
        updated = dict(self.active, messages=self.active['messages'] + [message],
                       updated=message['timestamp'])
        self._save(updated)
        self._items[updated['id']] = updated
        self.active = updated
        return message

    def set_title(self, conversation_id, title):
        item = self._items.get(conversation_id)
        if item is None:
            return False
        clean = ' '.join(str(title).strip().strip('"“”\'').split())[:80]
        if not clean:
            return False
        updated = dict(item, title=clean)
        self._save(updated)
        self._items[conversation_id] = updated
        if self.active and self.active['id'] == conversation_id:
            self.active = updated
        return True

    def import_legacy(self, messages):
        if self.legacy_imported:
            return False
        target = self.active
        if target is None or (target['messages'] and target.get('title') != LEGACY_TITLE):
            target = self._legacy_conversation()
        existing = Counter((message.get('role'), message.get('text'))
                           for item in self._items.values()
                           for message in item.get('messages', []))
        imported = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = item.get('role')
            text = item.get('text')
            if role not in ('user', 'assistant') or not isinstance(text, str):
                continue
            if existing[(role, text)]:
                existing[(role, text)] -= 1
                continue
            imported.append({'id': str(uuid.uuid4()), 'role': role, 'text': text,
                             'timestamp': item.get('timestamp') or _now(), 'source': 'memvid'})
        if imported:
            title = LEGACY_TITLE if not target['messages'] and target.get('title') == DEFAULT_TITLE else target.get('title', DEFAULT_TITLE)
            updated = dict(target, title=title, messages=imported + target['messages'], updated=_now())
            self._save(updated)
            self._items[updated['id']] = updated
            if self.active and self.active['id'] == updated['id']:
                self.active = updated
        self.legacy_marker.write_text('1\n', encoding='utf-8')
        self.legacy_imported = True
        return bool(imported)

    def _legacy_conversation(self):
        for item in self._items.values():
            if item.get('title') == LEGACY_TITLE:
                return item
        item = self._new_conversation(LEGACY_TITLE)
        self._save(item)
        self._items[item['id']] = item
        return item

    def _save(self, item):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.directory, 0o700)
        except OSError:
            pass
        path = self.directory / f"{item['id']}.json"
        fd, temp = tempfile.mkstemp(prefix='.conversation-', dir=self.directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(item, handle, ensure_ascii=False)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp, 0o600)
            os.replace(temp, path)
            directory = os.open(self.directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
