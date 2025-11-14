from collections import defaultdict

class InMemorySessionStore:
 def __init__(self):
    self._store = defaultdict(list)# session_id -> list of message dicts

 def append(self, session_id: str, role: str, content: str):
    self._store[session_id].append({"role": role, "content": content})

 def get(self, session_id: str):
    return self._store[session_id]

 def clear(self, session_id: str):
    self._store.pop(session_id, None)