"""Causal robust plateau detection; no geometry, future data, or model names."""
from dataclasses import dataclass,asdict
import math
import numpy as np

@dataclass(frozen=True)
class PlateauPolicy:
    window:int=12
    patience:int=3
    relative_progress:float=.01
    cooldown:int=12
    def __post_init__(self):
        if self.window<4 or self.window%2 or self.patience<1 or self.cooldown<1:
            raise ValueError('Even window >=4, positive patience and cooldown required')
        if not 0<=self.relative_progress<1:raise ValueError('Invalid relative progress')


def window_statistics(rows,policy):
    if rows and rows[-1]['bad']==0 and rows[-1].get('unknown',0)==0:
        return dict(state='PRIMARY_CLEAR',candidate=False)
    if len(rows)<policy.window:return dict(state='WARMUP',candidate=False)
    a=rows[-policy.window:];x=np.array([r['round'] for r in a],float)
    n=np.array([r['count'] for r in a],float);bad=np.array([r['bad'] for r in a],float)
    unknown=np.array([r.get('unknown',0) for r in a],float)
    if not np.all(np.diff(x)==1):return dict(state='HISTORY_GAP',candidate=False)
    if (not np.isfinite(np.r_[x,n,bad,unknown]).all() or np.any(n<=0) or np.any(bad<0)
          or np.any(bad>n) or np.any(unknown<0) or np.any(unknown>bad)):
        raise ValueError('Invalid committed count record')
    if bad[-1]==0 and unknown[-1]==0:return dict(state='PRIMARY_CLEAR',candidate=False)
    y=bad/n;ii,jj=np.triu_indices(len(x),1)
    slope=float(np.median((y[jj]-y[ii])/(x[jj]-x[ii])))
    intercept=float(np.median(y-slope*x));residual=y-(intercept+slope*x)
    sigma=float(1.4826*np.median(np.abs(residual-np.median(residual))))
    one_contact=float(1/np.min(n));level=float(np.median(y))
    practical=max(one_contact,policy.relative_progress*level)
    tolerance=max(practical,sigma)
    predicted_gain=max(0.,-slope)*(x[-1]-x[0])
    half=policy.window//2
    block_gain=max(0.,float(np.median(y[:half])-np.median(y[half:])))*(x[-1]-x[0])/half
    trend_change=slope*(x[-1]-x[0])
    block_change=float(np.median(y[half:])-np.median(y[:half]))*(x[-1]-x[0])/half
    candidate=max(abs(trend_change),abs(block_change))<=tolerance+64*np.finfo(float).eps
    state='PLATEAU_CANDIDATE' if candidate else 'DETERIORATING' if trend_change>tolerance or block_change>tolerance else 'DESCENDING'
    return dict(state=state,candidate=bool(candidate),trend_change=trend_change,block_change=block_change,
        round=int(x[-1]),median_bad_rate=level,slope_per_round=slope,
        predicted_gain=predicted_gain,block_gain=block_gain,noise_mad=sigma,
        practical_gain_floor=practical,tolerance=tolerance,
        constant_fit_mse=float(np.mean((y-np.mean(y))**2)),trend_fit_mse=float(np.mean(residual**2)),
        count_equivalent_tolerance=tolerance*float(n[-1]),
        predicted_gain_in_current_points=predicted_gain*float(n[-1]),
        window_begin=int(x[0]),window_end=int(x[-1]))


class PlateauGate:
    def __init__(self,policy=None):
        self.policy=policy or PlateauPolicy();self.rows=[];self.streak=0;self.last_attempt=None
        self.in_plateau=False;self.anchor=None;self.exit_streak=0
    def observe(self,row):
        if (any(not math.isfinite(row[k]) for k in ['round','bad','count']) or row['count']<=0
            or row['bad']<0 or row['bad']>row['count'] or not 0<=row.get('unknown',0)<=row['bad']):
            raise ValueError('Invalid committed count record')
        if self.rows and row['round']<=self.rows[-1]['round']:raise ValueError('Observe each committed round once, in order')
        if self.rows and row['round']!=self.rows[-1]['round']+1:
            self.streak=0;self.in_plateau=False;self.anchor=None;self.exit_streak=0
        self.rows.append(dict(row));stat=window_statistics(self.rows,self.policy)
        self.streak=self.streak+1 if stat['candidate'] else 0
        if stat['state']=='PRIMARY_CLEAR':
            self.in_plateau=False;self.anchor=None;self.exit_streak=0
        elif self.in_plateau and 'median_bad_rate' in stat:
            # Hysteresis: one noisy slope does not end a plateau episode.
            # Leave only after a sustained level change beyond both windows' bands.
            moved=abs(stat['median_bad_rate']-self.anchor['level'])>self.anchor['tolerance']+stat['tolerance']
            self.exit_streak=self.exit_streak+1 if moved and not stat['candidate'] else 0
            if self.exit_streak>=self.policy.patience:
                self.in_plateau=False;self.anchor=None;self.streak=0;self.exit_streak=0
        elif self.streak>=self.policy.patience:
            self.in_plateau=True;self.anchor=dict(level=stat['median_bad_rate'],tolerance=stat['tolerance'],round=row['round'])
        plateau=self.in_plateau
        cooled=self.last_attempt is None or row['round']-self.last_attempt>=self.policy.cooldown
        trigger=bool(plateau and cooled)
        state='TRIGGER' if trigger else 'COOLDOWN' if plateau and not cooled else stat['state']
        return dict(stat,state=state,plateau=plateau,trigger=trigger,streak=self.streak,
                    last_attempt=self.last_attempt,round=row['round'],episode_anchor=self.anchor,exit_streak=self.exit_streak)
    def attempted(self,round_number):
        if not self.rows or round_number!=self.rows[-1]['round']:raise ValueError('Attempt must reference the current committed round')
        self.last_attempt=int(round_number)
    def state_dict(self):return dict(policy=asdict(self.policy),rows=self.rows,streak=self.streak,last_attempt=self.last_attempt,
                                    in_plateau=self.in_plateau,anchor=self.anchor,exit_streak=self.exit_streak)


def normalize_rows(rows,count=80000):
    return [dict(round=int(r['round']),bad=int(r.get('unreachable',r.get('bad',0))),
                 unknown=int(r.get('unknown',0)),count=int(r.get('query_count',count)))
            for r in rows if r.get('status') in ['COMMON_INITIAL','COMMITTED']]
