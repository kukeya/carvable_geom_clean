"""Independent fixed-401 session adapter for local finishing."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from acceptance import counts
from growth_session import Session
from readiness import LocalityPolicy, qualify, residual_areas


def load_rejection(path, checkpoint, model, round_number, event):
    if (checkpoint.get('status'), checkpoint.get('round'), checkpoint.get('event')) != (
            'FROZEN_FINISH_READY', round_number, event):
        raise ValueError('The rejection does not refer to the current saved finish candidate')
    receipt = json.loads(path.read_text())
    if (receipt.get('model'), receipt.get('round'), receipt.get('event')) != (
            model, round_number, event) or receipt.get('accepted') is not False:
        raise ValueError('A matching explicitly rejected finish is required')
    return receipt


class LocalizedSession(Session):
    """The same growth operator, with a separate entry and retry contract."""

    def resume_entry_window(self):
        checkpoint = self.out/'final.json'
        latest = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        current = self.history[-1]
        event = current['event']
        pending = ((latest.get('status'), latest.get('round'), latest.get('event')) ==
                   ('FROZEN_FINISH_READY', self.round, event) and
                   current.get('localized_entry', {}).get('eligible') is True)
        marker = self.out/f'finish_rejected_{event:04d}.json'
        receipt_path = os.environ.get('FOGAS_LOCALIZED_FINISH_RECEIPT')
        if receipt_path:
            if not pending:
                raise ValueError('A rejected finish receipt needs a pending localized finish')
            receipt = load_rejection(Path(receipt_path), latest, self.info['model'], self.round, event)
            self.dump(marker.name, receipt)
        if pending and not marker.exists():
            raise ValueError('Finish acceptance is pending for this checkpoint')

        # Leave the saved growth field intact. On restart, only replay count
        # observations committed after the most recent rejected finish.
        rejected_events = {
            int(path.stem.rsplit('_', 1)[-1]) for path in self.out.glob('finish_rejected_*.json')
        }
        rejected_indices = [i for i, row in enumerate(self.history)
                            if row.get('event') in rejected_events]
        if not rejected_indices:
            return False
        index = rejected_indices[-1]
        self.reset_window()
        for row in self.history[index+1:]:
            if row.get('reset_window'):
                self.reset_window()
            if row.get('window'):
                self.window.observe(row['window'])
        return index == len(self.history)-1

    def run(self, *unused):
        self.load()
        self.end = self.args.limit if self.args.limit is not None else min(200, self.round+self.args.rounds)
        radius = self.state.Rclose/self.state.scale
        pitch = 2 / (self.cfg['field_resolution'] - 1)
        scale = self.state.scale
        cut = self.top + pitch*1e-4 if self.fixture else None
        policy = LocalityPolicy()
        self.dump('localized_entry_policy.json', dict(
            locality=asdict(policy), pitch_mm=pitch/scale, radius_mm=radius,
            sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
                     (Path(__file__), Path(__file__).with_name('readiness.py'),
                      Path(__file__).with_name('growth_entry.py'))},
        ))
        if self.resume_entry_window():
            if self.round >= self.end:
                self.stop('ROUND_LIMIT')
                return
            self.grow()

        while True:
            if self.model_clear():
                self.stop('MODEL_SURFACE_QUERY_CLEAR')
                return
            current = counts(self.obs)
            row = dict(round=self.round, bad=current['model_bad'], unknown=current['model_unknown'],
                       count=current['model_count'])
            last = self.history[-1]
            prior = self.window.long.rows
            if prior and prior[-1]['round'] == self.round:
                decision = last['plateau']
            else:
                decision = self.window.observe(row)

            def measure():
                status = np.where(self.obs['uncertain_mask'], 2, self.obs['unreachable_mask'])
                return residual_areas(self.mesh, self.obs['points'], status,
                                      self.obs['base_shadow_mask'], scale, cut)

            readiness = qualify(decision, measure, pitch/scale, radius, policy)
            last.update(window=row, plateau=decision, localized_entry=readiness)
            self.dump('history.json', self.history)
            if readiness['eligible']:
                # Reference the committed snapshot, even if an interrupted
                # attempt left later uncommitted visualization files.
                if self.event != last['event']:
                    self.event = last['event']
                self.stop('FROZEN_FINISH_READY')
                return
            if self.round >= self.end:
                self.stop('ROUND_LIMIT')
                return
            self.grow()
