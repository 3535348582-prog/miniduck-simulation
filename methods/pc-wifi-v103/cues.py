"""V103-only extension of the existing board heartbeat, for NO-MOTOR modes."""
from wifi_keys import Lease,WifiKeyboard
CHOICES=('normal','crest','valley','runout','plateau','crest_fast','flat_fast','flat_straight','flat_endurance')
class ProfileLease(Lease):
    def __init__(self,timeout=.25):
        super().__init__(timeout);self.profile='normal'
    def accept(self,line,t):
        fields=line.split()
        if len(fields)!=2:raise ValueError('Expected token and key state')
        token,event=fields
        motion,sep,profile=event.partition(':')
        if not sep:profile='normal'
        if profile not in CHOICES:raise ValueError('Unknown terrain hint')
        # UI only changes profile with no motion keys held. Heartbeats confirm it.
        # A lost idle packet must never silently apply a profile mid-step.
        if motion=='idle':
            name=super().accept(token+' '+motion,t)
            self.profile=profile
            return name
        name=super().accept(token+' '+motion,t)
        if name in ('quit','brake','conflict'):return name
        return name if profile==self.profile else 'conflict'
class ProfileKeys(WifiKeyboard):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.lease=ProfileLease(self.command_timeout)
