"""Adaptive concurrency for independent questions. Same Terra body and ledger as the batch adapter."""
from collections import Counter
import os
import re
import threading
import time
from .inputs import lt, lb, provider, L, M, save


class Flow:
    def __init__(self,ceiling):
        assert 1<=ceiling<=640
        self.ceiling=ceiling
        self.limit=min(ceiling,128 if ceiling>384 else 64)
        self.busy=0
        self.stats=Counter()
        self.gate=threading.Condition()
        self.clients=[lb._client() for _ in range((ceiling+63)//64)]
        self.next=0
        self.report=time.monotonic()+8
        self.pause=0
        self.raise_after=0
        self.bounds={}

    def enter(self):
        with self.gate:
            while self.busy>=self.limit or time.monotonic()<self.pause:
                self.gate.wait(timeout=.8)
            self.busy+=1
            c=self.clients[self.next%len(self.clients)]
            self.next+=1
            return c

    def leave(self,result):
        with self.gate:
            self.busy-=1
            now=time.monotonic()
            if result is not None:
                self.stats[result.status_code]+=1
                for name in ('limit-requests','limit-tokens','remaining-requests','remaining-tokens'):
                    raw=result.headers.get('x-ratelimit-'+name,'')
                    if raw.isdigit():self.bounds[name]=int(raw)
                if result.status_code==429:
                    if now>self.pause:
                        self.limit=max(4,int(self.limit*.7))
                    after=result.headers.get('retry-after','')
                    seconds=float(after) if re.fullmatch('[0-9]+([.][0-9]+)?',after) else 2
                    self.pause=now+max(1,seconds)
                    self.raise_after=self.pause+35
            if now>=self.report:
                self.report=now+10
                if now>self.raise_after and result is not None and result.is_success:
                    self.limit=min(self.ceiling,self.limit+(96 if self.ceiling>384 else 32))
                save(getattr(self,'output',L)/'network.json',dict(time=time.strftime('%T'),limit=self.limit,running=self.busy,
                    statuses=dict(self.stats),bounds=self.bounds))
            self.gate.notify(max(1,self.limit-self.busy))

    def create(self,**params):
        body=lt.payload(params)
        assert body['model']==M and body['reasoning']=={'effort':'none'}
        client=self.enter()
        reply=None
        try:
            assert str(client.base_url)=='https://api.openai.com/v1/' and lt.URL=='https://api.openai.com/v1/responses'
            reply=client.post('responses',json=body)
        finally:
            self.leave(reply)
        if not reply.is_success:raise lt.LunaError("Terra HTTP failure",reply.status_code)
        response=reply.json()
        if not re.fullmatch(re.escape(M)+r'(-\d{4}-\d\d-\d\d)?',response.get('model') or ''):
            raise RuntimeError("Unexpected judge model")
        provider.record_usage(response,batch=False)
        return lt.message(response)

