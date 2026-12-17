"""Retained local total-increment objective plus cached first-post compensation.

Plan/eligibility/weights remain the retained definitions. The first observed
20D sensor difference is cached detached; its jump is re-encoded at the current
optimizer step and remains a constant in this event's first3 cumulative terms.
"""
from __future__ import annotations
import math
import torch
from scripts.experiments.event_local_response.objective import (
    EventLocalObjective as RetainedObjective,_EventSnapshot,
    background_increments,memory_replay_snapshots,
)
from .model import sensor_differences


class EventLocalObjective(RetainedObjective):
    def __init__(self,plan,target_scale):
        super().__init__(plan,target_scale)
        self._first_sensor_differences={}

    def __call__(self,model,batch,state_before,engine_ids,offset):
        if not math.isclose(float(model.base.target_scale),self.target_scale,rel_tol=1e-12,abs_tol=0):
            raise ValueError('Auxiliary loss must use unchanged original margin units')
        b,t=batch['active'].shape
        if len(engine_ids)!=b:raise ValueError('Engine ordering does not match batch')
        offset=int(offset)
        local=[];need_snapshot=False
        for row,engine in enumerate(map(str,engine_ids)):
            if engine in self._next_offset and offset!=self._next_offset[engine]:
                raise ValueError('Use one objective per sequential full pass')
            self._next_offset[engine]=offset+t
            points=self._points.get(engine,{})
            indices=sorted(index for index in points if offset<=index<offset+t)
            for index in indices:
                event,position,identifier=points[index]
                local.append((row,engine,index,event,position,identifier))
                need_snapshot|=position==0
        loss=batch['target'].new_zeros((b,t))
        mask=torch.zeros((b,t),dtype=torch.bool,device=loss.device)
        audit=dict(eligible_points=len(local),events_started=0,events_completed=0,
            auxiliary_updates='J/A and first-post20D compensation; D/background/old-r detached',
            current_sensor_used='Only the causal first-post20D features; cached for later endpoints',
            point_units='original normalized margin squared')
        if not local:return loss,mask,audit
        with torch.no_grad():
            background=background_increments(model,batch)
            before=memory_replay_snapshots(model,batch,state_before)[0]if need_snapshot else None
            first_features=sensor_differences(batch)
        contexts=[];old_terms=[];background_terms=[];targets=[];locations=[];ages=[];compensation_features=[]
        for row,engine,index,event,position,identifier in local:
            column=index-offset;key=(engine,identifier)
            if position==0:
                if key in self._cache:raise ValueError('Event window started twice')
                self._cache[key]=_EventSnapshot(before[row,column].detach(),loss.new_zeros(()),index-1)
                self._first_sensor_differences[key]=first_features[row,column].detach().clone()
                audit['events_started']+=1
            if key not in self._cache or key not in self._first_sensor_differences:
                raise ValueError('A cross-chunk event lacks a first-post snapshot')
            cached=self._cache[key]
            if cached.last_index!=index-1:raise ValueError('Auxiliary window skipped an observation')
            cached.background_total=(cached.background_total+background[row,column]).detach()
            cached.last_index=index
            elapsed=loss.new_tensor(float(event['post_elapsed_days'][position]))
            age=loss.new_tensor(float(event['post_age_days'][position]))
            with torch.no_grad():
                transition=model.memory.transition(elapsed)
                remaining=(transition@cached.r_pre[...,None]).squeeze(-1)
                old=(cached.r_pre-remaining).sum().detach()
            contexts.append(loss.new_tensor(event['expected_context']).detach())
            old_terms.append(old);background_terms.append(cached.background_total)
            targets.append((batch['target'][row,column]-float(event['pre_target'])).detach())
            locations.append((row,column));ages.append(age)
            compensation_features.append(self._first_sensor_differences[key])
            mask[row,column]=True
            self.points_seen[engine]=self.points_seen.get(engine,0)+1
            if position==len(event['post_indices'])-1:
                del self._cache[key];del self._first_sensor_differences[key]
                audit['events_completed']+=1
        context=torch.stack(contexts)
        immediate,_variance,amplitude=model.base.event_terms({'event_context':context})
        with torch.no_grad():transition=model.memory.transition(torch.stack(ages))
        remaining=(transition@amplitude[...,None]).squeeze(-1)
        original_increment=immediate+(amplitude-remaining).sum(-1)
        compensation=torch.tanh(model.sensor_jump(torch.stack(compensation_features)).squeeze(-1))
        event_increment=original_increment+compensation
        predicted=torch.stack(background_terms)+torch.stack(old_terms)+event_increment
        target=torch.stack(targets);squared=(predicted-target).square()
        row_index=torch.tensor([x[0]for x in locations],device=loss.device)
        col_index=torch.tensor([x[1]for x in locations],device=loss.device)
        loss=loss.index_put((row_index,col_index),squared)
        audit.update(predicted_increment=predicted.detach(),target_increment=target,
            background_increment=torch.stack(background_terms),old_tail_increment=torch.stack(old_terms),
            new_event_increment=event_increment.detach(),metadata_event_increment=original_increment.detach(),
            sensor_compensation=compensation.detach(),locations=locations)
        return loss,mask,audit

    def assert_complete(self):
        super().assert_complete()
        if self._first_sensor_differences:raise AssertionError('A cached first-post feature was left unfinished')
