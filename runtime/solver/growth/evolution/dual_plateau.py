"""Short-window transition cue plus the existing long-window confirmation."""
from dataclasses import replace
from detector import PlateauGate,PlateauPolicy
class DualPlateauGate:
 def __init__(self,policy=None):
  self.policy=policy or PlateauPolicy();self.long=PlateauGate(self.policy);self.short=PlateauGate(replace(self.policy,window=self.policy.window//2));self.last_attempt=None
 def observe(self,row):
  slow=self.long.observe(row);fast=self.short.observe(row);result=dict(slow,long_window=slow,short_window=fast)
  if slow['state']=='PRIMARY_CLEAR':return result
  allowed=slow['state']!='DETERIORATING'
  if fast.get('plateau') and allowed:
   result.update(state='EARLY_PLATEAU' if fast['trigger'] else 'COOLDOWN',plateau=True,trigger=fast['trigger'],trigger_basis='short_window_persistent')
  elif fast.get('candidate') and allowed and not slow.get('plateau'):
   result.update(state='PLATEAU_TRANSITION',trigger_basis='short_window_candidate')
  else:result['trigger_basis']='long_window'
  return result
 def attempted(self,number):
  self.long.attempted(number);self.short.attempted(number);self.last_attempt=number
