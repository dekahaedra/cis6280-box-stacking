"""The course's evaluator (assignment/training/planning/evaluate.py, unmodified) on our agent (stack/agent.py).

    MUJOCO_GL=egl uv run python eval_course.py course/replan_h80_k20_i1_ft3.agent --kind df \\
        --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --workers 4 --gpus 0 --out-dir results/run

The arguments are the evaluator's own: this file only calls its ``main``. One name of the evaluator's module is replaced
before that, here and in every worker process (the workers are spawned, so they import this file again):

    make_agent      returns stack.agent.FilterReplanAgent instead of the course's LatentPolicyAgent / GoalPlanningAgent.

Scene selection, the episode loop, the environment, the score, agent_s, the summary and the JSON report are the course's code.

Our agent needs neither a policy checkpoint, nor the course's world model, nor goal images. So the positional "checkpoint"
is not read (it only names the report), ``--world-model`` and ``--goals`` are accepted and not used, and both ``--kind df``
and ``--kind goal`` work. Of ``--configs`` only the keys that are arguments of our agent are passed on; the keys of the
baseline planner (candidates, execute, generate, tau, ...) are ignored.
"""
import inspect
import json
import sys

import assignment.training.planning.evaluate as evaluate

_agents = {}


def make_agent(kind, checkpoint, world_model, config):
    from stack.agent import FilterReplanAgent
    known = set(inspect.signature(FilterReplanAgent.__init__).parameters) - {'self'}
    ours = {key: value for key, value in config.items() if key in known}
    key = json.dumps(ours, sort_keys = True)
    if key not in _agents:
        if len(ours) < len(config):
            print(f'[eval_course] config keys not used by our agent: {sorted(set(config) - set(ours))}', file = sys.stderr, flush = True)
        _agents.clear()
        _agents[key] = FilterReplanAgent(**ours)
    return _agents[key]


evaluate.make_agent = make_agent

if __name__ == '__main__':
    evaluate.main()
