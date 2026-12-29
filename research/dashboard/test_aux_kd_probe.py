"""Regression coverage for stale running state and resumed epoch records."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from aux_kd_probe import collect
from monitor import Monitor

class AuxKDTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.out=self.root/'runs/uxo-sonar-regime-aux-kd'
        self.base=self.out/'a0-seed8';self.base.mkdir(parents=True)
        (self.out/'logs').mkdir()
        self.write(self.out/'queue-state.json',{'status':'running','current':'a0-seed8','arms':{'a0-seed8':{'status':'running'}}})
        self.write(self.base/'progress.json',{'epoch':13,'step':2353,'loss_det':1.6})
        os.utime(self.base/'progress.json',(950,950))
    def tearDown(self):self.tmp.cleanup()
    def write(self,p,v):p.write_text(json.dumps(v),encoding='utf-8')
    def live(self,start=900):return [{'kind':'queue','pid':1,'started':start},{'kind':'trainer','pid':2,'started':start,'arm':'A0','seed':'8'}]
    def test_dead_process_overrules_running_json(self):
        d=collect(self.root,proc=[],now=1000)
        self.assertEqual(d['state'],'stopped')
        self.assertEqual(d['current']['state'],'stopped')
        self.assertEqual(d['groups'][1]['state'],'blocked')
    def test_running_and_all_fifteen_registered(self):
        d=collect(self.root,proc=self.live(),now=1000)
        self.assertEqual(len(d['views']),15)
        self.assertEqual(d['current']['state'],'training')
        self.assertEqual(d['groups'][1]['state'],'queued')
    def test_old_progress_after_restart_is_starting(self):
        d=collect(self.root,proc=self.live(start=975),now=1000)
        self.assertEqual(d['current']['state'],'starting')
        self.assertFalse(d['views']['aux_kd_a0_s8']['progress_written_by_current_run'])
    def test_replayed_log_is_deduplicated_and_future_steps_hidden(self):
        self.write(self.base/'progress.json',{'epoch':11,'step':1991})
        os.utime(self.base/'progress.json',(990,990))
        (self.out/'logs/a0-seed8.log').write_text('[A0/s8] ep=11 step=1991/9050 det=1.7 aux=0 kd=0 20s\n[A0/s8] ep=13 step=2353/9050 det=1.6 aux=0 kd=0 20s\n\x00[A0/s8] ep=11 step=1991/9050 det=1.7 aux=0 kd=0 30s\n')
        rows=collect(self.root,proc=self.live(),now=1000)['views']['aux_kd_a0_s8']['raw']['rows']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['time'],30/181)
    def test_no_final_score_until_verified_endpoint(self):
        self.write(self.base/'status.json',{'updates':1810,'final_pooled':{'mAP':.9}})
        d=collect(self.root,proc=[],now=1000)
        self.assertIsNone(d['current']['final'])
        self.assertEqual(d['completed'],0)
    def test_monitor_snapshot_has_correct_budget_and_no_test_scores(self):
        (self.root/'dashboard').mkdir()
        d=collect(self.root,proc=self.live(),now=1000)
        m=Monitor(workflow=self.root,remote=False);m.apply_aux_snapshot(d)
        v=m.items['aux_kd_a0_s8']
        self.assertEqual(v['progress']['total'],9050)
        self.assertEqual(v['configuration']['val_images'],1531)
        self.assertEqual(v['configuration']['batch'],8)
        self.assertIsNone(v['test885'])

if __name__=='__main__':unittest.main()
