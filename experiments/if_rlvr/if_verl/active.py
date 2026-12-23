"""Retain complete groups with nonzero GRPO advantage."""

def active_indices(prompt_ids, scores):
    groups = {}
    for i, (prompt, score) in enumerate(zip(prompt_ids, scores, strict=True)):
        indices, values = groups.setdefault(prompt, ([], set()))
        indices.append(i)
        values.add(score)
    indices = sorted(i for group, values in groups.values() if len(values) > 1 for i in group)
    # Keep a single zero-loss group on an all-uniform step so collectives and
    # the optimizer schedule still run in the same order.
    if not indices:
        indices = next(iter(groups.values()))[0]
    return indices

def install_dynamic_minibatch(trainer_class):
    """Keep exactly one optimizer update, with no padding back to 1,536 samples."""
    def wrap(method):
        def apply(self, batch, *args, **kwargs):
            if self.config.trainer.project_name != "if_rlvr":
                return method(self, batch, *args, **kwargs)
            actor = self.config.actor_rollout_ref.actor
            n = self.config.actor_rollout_ref.rollout.n
            original = actor.ppo_mini_batch_size
            if not len(batch) or len(batch) % n or len(batch) > original * n:
                raise ValueError("Expected complete IF-RLVR groups")
            actor.ppo_mini_batch_size = len(batch) // n
            try:
                return method(self, batch, *args, **kwargs)
            finally:
                actor.ppo_mini_batch_size = original
        return apply
    trainer_class._balance_batch = wrap(trainer_class._balance_batch)
    trainer_class._update_actor = wrap(trainer_class._update_actor)
