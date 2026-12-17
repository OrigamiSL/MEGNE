"""Event-local process-increment supervision with the production architecture.

The caller supplies the original state *before* a normal model chunk. This
helper replays only the four-dimensional memory, under no_grad, to capture the
actual pre-event state. It adds no forward inference input or trainable module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


@torch.jit.script
def replay_memory(recovery: torch.Tensor, transition: torch.Tensor,
                  injection: torch.Tensor, active: torch.Tensor):
    """Original scan's memory arithmetic; snapshots precede each observation."""
    before = torch.jit.annotate(list[torch.Tensor], [])
    for i in range(active.size(1)):
        before.append(recovery)
        advanced=torch.matmul(transition[:, i],recovery[..., None]).squeeze(-1)
        recovery=torch.where(active[:, i, None],advanced+injection[:, i],recovery)
    return torch.stack(before,1),recovery


@torch.no_grad()
def memory_replay_snapshots(model,batch,state_before):
    """Return actual r_(i-1) for each position, independently of Gaussian means."""
    recovery=(model.base.initial_memory(batch) if state_before is None
              else state_before[2].detach())
    _immediate,_variance,amplitude=model.base.event_terms(batch)
    delayed=(model.memory.transition(batch["event_age"])@amplitude[..., None]).squeeze(-1)
    injection=(delayed*batch["event_mask"][...,None]).sum(-2)
    return replay_memory(recovery,model.memory.transition(batch["dt"]),
                         injection,batch["active"])


@torch.no_grad()
def background_increments(model,batch):
    """Original control/drift, using only the previously available sensors."""
    previous=torch.cat([batch["previous_x"][:,None],batch["x"][:,:-1]],1)
    condition=model.base.process_condition(previous,batch["initial"])
    drift=model.base.drift(condition).squeeze(-1)/model.base.target_scale
    return drift*batch["dt"]


@dataclass
class _EventSnapshot:
    r_pre: torch.Tensor
    background_total: torch.Tensor
    last_index: int


class EventLocalObjective:
    """Stateful per-pass loss calculator, including windows crossing chunks.

    Required plan fields::

        events_by_engine[engine] = [{event_id, pre_index, first_post_index,
            post_indices, pre_target, expected_context,
            post_elapsed_days, post_age_days}, ...]
        eligible_counts[engine] = sum(len(event.post_indices) for event in ...)

    Indices address the complete physical-engine series including its known
    first record. All targets/pre_target use the original normalized margin.
    post_elapsed_days and post_age_days come from actual datetime differences.
    J/A are re-encoded at the current optimizer step, never cached with a graph.
    Old r, background, initial recovery, and all D matrices are detached; this
    auxiliary objective has gradients only through the original event writer's
    J/A output paths. The Q output has no direct auxiliary gradient.
    """

    def __init__(self,plan:dict[str,Any],target_scale:float):
        self.target_scale=float(target_scale)
        if not math.isfinite(self.target_scale) or self.target_scale<=0:
            raise ValueError("Original target_scale must be positive and finite")
        self.plan=plan
        self.eligible_counts={str(k):int(v) for k,v in plan["eligible_counts"].items()}
        self.events_by_engine={str(k):list(v) for k,v in plan["events_by_engine"].items()}
        self._first={};self._points={};self._cache={};self._next_offset={}
        for engine,events in self.events_by_engine.items():
            first={};points={};count=0
            for event in events:
                indices=list(map(int,event["post_indices"]))
                pre=int(event["pre_index"])
                if (not indices or len(indices)>3 or indices[0]!=pre+1
                        or int(event["first_post_index"])!=indices[0]
                        or indices!=list(range(indices[0],indices[-1]+1))):
                    raise ValueError("Expected at most3 consecutive actual post-event records")
                for key in ("post_elapsed_days","post_age_days"):
                    if len(event[key])!=len(indices):
                        raise ValueError("Actual event durations do not align with post_indices")
                    if any(not math.isfinite(float(v)) or float(v)<0 for v in event[key]):
                        raise ValueError("Event durations must be finite and nonnegative")
                if not math.isfinite(float(event["pre_target"])):
                    raise ValueError("Auxiliary pre-event label is missing")
                if len(event["expected_context"])!=2:
                    raise ValueError("Retained event writer has exactly2 metadata inputs")
                identifier=str(event["event_id"])
                if indices[0] in first:
                    raise ValueError("Multiple independently supervised events share an observation gap")
                first[indices[0]]=event
                for position,index in enumerate(indices):
                    if index in points:
                        raise ValueError("An auxiliary endpoint is counted twice")
                    points[index]=(event,position,identifier)
                    count+=1
            if count!=self.eligible_counts.get(engine,0):
                raise ValueError("Per-engine auxiliary normalization count is inconsistent")
            self._first[engine]=first;self._points[engine]=points
        self.points_seen={engine:0 for engine in self.events_by_engine}

    def loss_multipliers(self,engine_ids,batch_lengths):
        """Multiply the original engine weight by n_e/M_e, masking aux points.

        Original weight average_length/n_e becomes average_length/M_e. Zero
        eligible events receive zero auxiliary weight, without a new scale.
        """
        counts=batch_lengths.new_tensor([self.eligible_counts.get(str(e),0) for e in engine_ids])
        return torch.where(counts>0,batch_lengths/counts.clamp_min(1),torch.zeros_like(batch_lengths))

    def __call__(self,model,batch,state_before,engine_ids,offset):
        if not math.isclose(float(model.base.target_scale),self.target_scale,rel_tol=1e-12,abs_tol=0):
            raise ValueError("Auxiliary loss must use the unchanged original margin units")
        b,t=batch["active"].shape
        if len(engine_ids)!=b:
            raise ValueError("Engine ordering does not match the production batch")
        offset=int(offset)
        local=[];need_snapshot=False
        for row,engine in enumerate(map(str,engine_ids)):
            if engine in self._next_offset and offset!=self._next_offset[engine]:
                raise ValueError("Use one EventLocalObjective per sequential full pass")
            self._next_offset[engine]=offset+t
            points=self._points.get(engine,{})
            indices=sorted(index for index in points if offset<=index<offset+t)
            for index in indices:
                event,position,identifier=points[index]
                local.append((row,engine,index,event,position,identifier))
                need_snapshot|=(position==0)
        loss=batch["target"].new_zeros((b,t))
        mask=torch.zeros((b,t),dtype=torch.bool,device=loss.device)
        audit=dict(eligible_points=len(local),events_started=0,events_completed=0,
                   auxiliary_updates="event writer J/A paths only; D/background/old-r detached",
                   current_sensor_used=False,point_units="original normalized margin squared")
        if not local:
            return loss,mask,audit
        with torch.no_grad():
            background=background_increments(model,batch)
            before=(memory_replay_snapshots(model,batch,state_before)[0] if need_snapshot else None)
        contexts=[];old_terms=[];background_terms=[];targets=[];locations=[];ages=[]
        for row,engine,index,event,position,identifier in local:
            column=index-offset;key=(engine,identifier)
            if position==0:
                if key in self._cache:
                    raise ValueError("The same event window was started twice")
                self._cache[key]=_EventSnapshot(before[row,column].detach(),loss.new_zeros(()),index-1)
                audit["events_started"]+=1
            if key not in self._cache:
                raise ValueError("A cross-chunk event lacks its actual pre-event memory snapshot")
            cached=self._cache[key]
            if cached.last_index!=index-1:
                raise ValueError("An auxiliary window skipped an actual observation")
            cached.background_total=(cached.background_total+background[row,column]).detach()
            cached.last_index=index
            elapsed=loss.new_tensor(float(event["post_elapsed_days"][position]))
            age=loss.new_tensor(float(event["post_age_days"][position]))
            with torch.no_grad():
                transition=model.memory.transition(elapsed)
                remaining=(transition@cached.r_pre[...,None]).squeeze(-1)
                old=(cached.r_pre-remaining).sum().detach()
            contexts.append(loss.new_tensor(event["expected_context"]).detach())
            old_terms.append(old);background_terms.append(cached.background_total)
            targets.append((batch["target"][row,column]-float(event["pre_target"])).detach())
            locations.append((row,column));ages.append(age)
            mask[row,column]=True
            self.points_seen[engine]=self.points_seen.get(engine,0)+1
            if position==len(event["post_indices"])-1:
                del self._cache[key];audit["events_completed"]+=1
        context=torch.stack(contexts)
        immediate,_unused_variance,amplitude=model.base.event_terms({"event_context":context})
        with torch.no_grad():
            transition=model.memory.transition(torch.stack(ages))
        remaining=(transition@amplitude[...,None]).squeeze(-1)
        event_increment=immediate+(amplitude-remaining).sum(-1)
        predicted=torch.stack(background_terms)+torch.stack(old_terms)+event_increment
        target=torch.stack(targets)
        squared=(predicted-target).square()
        row_index=torch.tensor([x[0] for x in locations],device=loss.device)
        col_index=torch.tensor([x[1] for x in locations],device=loss.device)
        loss=loss.index_put((row_index,col_index),squared)
        # No loss gradients flow through the compact diagnostic values.
        audit.update(predicted_increment=predicted.detach(),target_increment=target,
            background_increment=torch.stack(background_terms),old_tail_increment=torch.stack(old_terms),
            new_event_increment=event_increment.detach(),locations=locations)
        return loss,mask,audit

    def assert_complete(self):
        if self._cache:
            raise AssertionError("A planned auxiliary event window was left unfinished")
        for engine,count in self.eligible_counts.items():
            if self.points_seen.get(engine,0)!=count:
                raise AssertionError("Planned and observed auxiliary endpoint counts differ: "+engine)
