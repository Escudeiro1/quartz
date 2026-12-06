import json
import os

from .models import Task


class Store:
    """Tasks kept in a JSON file: {"next_id": N, "tasks": [...]}."""

    def __init__(self, path):
        self.path = path
        self.next_id = 1
        self.tasks = []
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            self.next_id = data['next_id']
            self.tasks = [Task.from_dict(t) for t in data['tasks']]

    def save(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({'next_id': self.next_id, 'tasks': [t.to_dict() for t in self.tasks]}, f, indent=1)
        os.replace(tmp, self.path)

    def add(self, title):
        title = title.strip()
        if not title:
            raise ValueError('empty title')
        t = Task(self.next_id, title)
        self.next_id += 1
        self.tasks.append(t)
        self.save()
        return t

    def get(self, task_id):
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise KeyError(task_id)

    def done(self, task_id):
        self.get(task_id).done = True
        self.save()

    def list(self, include_done=False):
        return [t for t in self.tasks if include_done or not t.done]
