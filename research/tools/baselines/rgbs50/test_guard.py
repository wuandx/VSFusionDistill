"""Offline fault injection, no service operations."""
from unittest.mock import patch
import unittest, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from . import guard as g

class TestGuard(unittest.TestCase):
    def test_policy(self):
        q=dict(status='running')
        self.assertEqual(g.action(q,'active',8000,0),'monitor')
        self.assertEqual(g.action(q,'inactive',3000,0),'low_memory')
        self.assertEqual(g.action(q,'inactive',8000,5),'retry_limit')
        self.assertEqual(g.action(q,'',8000,0),'unknown')
        self.assertEqual(g.action(dict(status='completed'),'inactive',8000,0),'completed')
        self.assertEqual(g.action(dict(status='failed',error='data changed'),'inactive',8000,0),'needs_review')

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(g,'OUT',Path(tmp)), \
                patch.object(g,'headroom',return_value=8000) as memory, \
                patch.object(g,'wsl',return_value=SimpleNamespace(stdout='inactive',returncode=0)) as system, \
                patch.object(g,'launch',return_value=SimpleNamespace(returncode=0,stderr='')) as launch:
            q=dict(status='failed',error='RuntimeError: CUDA error: unknown error',current='A0-s11')
            (g.OUT/'queue.json').write_text(json.dumps(q))
            s={}
            self.assertEqual(g.tick(s),'backoff')
            s['down_since']=0
            self.assertEqual(g.tick(s),'starting')
            launch.assert_called_once()
            self.assertEqual(g.tick(s),'backoff')
            system.return_value.stdout='active'
            memory.return_value=1500
            self.assertEqual(g.tick(s),'memory_hold')
            memory.return_value=3500
            self.assertEqual(g.tick(s),'memory_hold')
            memory.return_value=5000
            self.assertEqual(g.tick(s),'monitor')
            (g.OUT/'guard.pause').touch()
            self.assertEqual(g.tick(s),'paused')
            launch.assert_called_once()
