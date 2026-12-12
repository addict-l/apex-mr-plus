"""Build admissible remaining-makespan estimates independently of proposals."""
from collections import OrderedDict
from copy import copy
from dataclasses import replace
from functools import lru_cache
from threading import Lock
from time import monotonic

from skillnet.capability.oracle import CapabilityOracle, Status
from skillnet.core.engine import Engine
from skillnet.core.logic import Condition, Fact
from skillnet.cost.model import DistanceCost, _calibration
from skillnet.domains.blocks import BlocksHooks

from .bounds import HMaxBound
from .abstraction import PatternDatabase, EventPatternDatabase


_PDB_CACHE = OrderedDict()
_PDB_LOCK = Lock()
_PDB_CACHE_LIMIT = 8


def _immutable(value):
    if isinstance(value, dict):
        return frozenset((key, _immutable(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(map(_immutable, value))
    return value


def _pattern_key(engine, goal):
    """Capture the inputs to projection, transition costs, invariants and goals.

    Only the built-in semantics have a known fingerprint. Start is a coverage
    check on the completed table. Cuts/allowed/protected constrain the concrete
    search and cannot add edges to this full-space abstraction.
    """
    hooks, oracle = engine.hooks, engine.oracle
    if (type(engine) is not Engine or type(hooks) is not BlocksHooks
            or type(oracle) is not CapabilityOracle or engine.cost is not None
            and (type(engine.cost) is not DistanceCost or engine.cost.hooks is not hooks)):
        return None
    if (vars(engine).keys() & {'is_static', 'satisfied', 'holds', 'finish'}
            or vars(hooks).keys() & {'invariant', 'evaluate', 'speed'}
            or vars(oracle).keys() & {'check', 'evaluate'}):
        return None
    skills = tuple((s.name, tuple(s.params.items()), s.pre, s.add, s.delete, s.occupies,
                    s.structural) for s in engine.library.skills)
    actions = frozenset((a.key, a.pre, a.add, a.delete, a.capability, a.occupies,
                         frozenset(a.move_to.items()), a.structural, a.op_time)
                        for a in engine.actions.values())
    evidence = frozenset((fact, value.status) for fact, value in oracle.entries.items())
    return (skills, actions, engine.static, frozenset(engine.dynamic_predicates),
            frozenset(goal), _immutable(engine.problem.objects), hooks.arms,
            _immutable(hooks.slots), _immutable(hooks.above), _immutable(hooks.platforms),
            _immutable(hooks.positions), _immutable(hooks.speeds),
            frozenset(oracle.defaults.items()), evidence)


def _pattern_database(engine, start, goal, time_limit):
    deadline = monotonic() + time_limit
    initial = engine.initial if start is None else frozenset(start)
    goals = tuple(engine.goal if goal is None else goal)
    key = _pattern_key(engine, goals)
    work = None
    event_budget = 0.
    if key is not None:
        with _PDB_LOCK:
            entry = _PDB_CACHE.get(key)
            if entry is not None and entry[0].project(initial) in entry[0].state_ids:
                _PDB_CACHE.move_to_end(key)
                work = copy(entry[0])
                event_budget = entry[1]
                work.engine = engine
    cache_hit = work is not None
    if work is None:
        work = PatternDatabase(engine, start=initial, goal=goals,
            time_limit=max(0., min(3., time_limit / 3, deadline - monotonic())))
    remaining = deadline - monotonic()
    extend_events = (work.enabled and work.states <= 1000 and not getattr(work, 'event_enabled', False)
                     and remaining > 1.5 * event_budget)
    if extend_events:
        event = EventPatternDatabase.extend(work, start=initial, quantum=0.5,
            max_states=200_000, time_limit=remaining)
        event_budget = remaining
        if event.event_enabled:
            work = event
    if work.enabled and key is not None and (not cache_hit or extend_events):
        # Do not retain mutable caller engines or incomplete event tables.
        snapshot = copy(work)
        snapshot.engine = None
        with _PDB_LOCK:
            _PDB_CACHE[key] = (snapshot, event_budget)
            _PDB_CACHE.move_to_end(key)
            if len(_PDB_CACHE) > _PDB_CACHE_LIMIT:
                _PDB_CACHE.popitem(last=False)
    return work, cache_hit


def relaxed_reachability(engine, *, start=None, goal=None, allowed=None,
                         protected=(), initial_running=()):
    """A necessary-condition graph, with goal-support UNKNOWN provenance.

    Positive and negative facts are independent rails: both may become true.
    Deletes therefore add a negative rail without removing the positive one.
    Resources, ordering, invariants and arbitrary derived conditions are fully
    relaxed. State-specific cuts must not remove a producer in other states.
    Already running effects are unconditional, including implicit arm moves.
    """
    initial = engine.initial if start is None else frozenset(start)
    goals = tuple(Condition(item) if isinstance(item, Fact) else item
                  for item in (engine.goal if goal is None else goal))
    allowed = None if allowed is None else frozenset(allowed)
    protected = frozenset(protected)
    actions = tuple(engine.actions.values())
    facts = set(initial | engine.static)
    facts.update(condition.fact for condition in goals)
    for action in actions:
        facts.update(condition.fact for condition in action.pre)
        facts.update(action.add)
        facts.update(action.delete)
        facts.update(Fact("arm_at", (arm, place)) for arm, place in action.move_to.items())
    arm_facts = [fact for fact in facts if fact.predicate == "arm_at" and len(fact.args) == 2]
    effects = {}
    for action in actions:
        positive = set(action.add) | {Fact("arm_at", (arm, place)) for arm, place in action.move_to.items()}
        negative = set(action.delete) | {fact for fact in arm_facts
            if fact.args[0] in action.move_to and fact.args[1] != action.move_to[fact.args[0]]}
        effects[action.key] = tuple(Condition(fact) for fact in positive) + tuple(Condition(fact, True) for fact in negative)
    proofs = {}
    for fact in facts:
        if fact.predicate in engine.hooks.derived_predicates:
            # Nonmonotone/custom derivations cannot be evaluated on a union of
            # mutually inconsistent relaxed facts. Both values are possible.
            proofs[Condition(fact)] = proofs[Condition(fact, True)] = frozenset()
        else:
            present = fact in (engine.static if engine.is_static(fact.predicate) else initial)
            proofs[Condition(fact, not present)] = frozenset()
    for key, _ in initial_running:
        for effect in effects[key]:
            proofs[effect] = frozenset()
    rules = []
    rejected = {name: 0 for name in ("capability_invalid", "capability_unknown", "invariant", "cut", "protected")}
    for action in actions:
        if allowed is not None and action.key not in allowed:
            continue
        if protected.intersection(action.delete):
            rejected["protected"] += 1
            continue
        status, evidence = engine.oracle.evaluate(action.capability)
        if status == Status.INVALID:
            rejected["capability_invalid"] += 1
            continue
        unknown = frozenset(item.fact for item in evidence if item.status == Status.UNKNOWN)
        rules.append((action.pre, effects[action.key], unknown))

    def close(include_unknown):
        changed = True
        while changed:
            changed = False
            for prerequisites, additions, unknown in rules:
                if unknown and not include_unknown or not all(pre in proofs for pre in prerequisites):
                    continue
                support = unknown.union(*(proofs[pre] for pre in prerequisites))
                for effect in additions:
                    if effect not in proofs:
                        proofs[effect] = support
                        changed = True

    close(False)
    if all(goal in proofs for goal in goals):
        return None, frozenset(), rejected
    close(True)
    if not all(goal in proofs for goal in goals):
        return "no_plan", frozenset(), rejected
    unknown = frozenset().union(*(proofs[goal] for goal in goals))
    rejected["capability_unknown"] = len(unknown)
    return "unknown", unknown, rejected


class _OriginalActionHooks:
    """Keep domain callbacks on original actions while raising cost floors."""
    def __init__(self, hooks, actions):
        self.hooks, self.actions = hooks, actions

    def __getattr__(self, name):
        target = getattr(self.hooks, name)
        if name == "invariant_needs":
            return lambda action: target(self.actions[action.key])
        if name == "optimistic_effect_time":
            return lambda effect, earliest, times, action: target(effect, earliest, times, self.actions[action.key])
        return target


def _operation_floor_view(engine):
    if engine.cost is not None and (type(engine.cost) is not DistanceCost
                                    or engine.cost.hooks is not engine.hooks):
        return engine
    actions = {}
    for key, action in engine.actions.items():
        delta = _calibration(action).get("fixed_delta", 0.)
        actions[key] = (replace(action, skill=replace(action.skill, op_time=action.op_time+delta))
                        if delta else action)
    if all(actions[key] is action for key, action in engine.actions.items()):
        return engine
    view = copy(engine)
    view.actions = actions
    view.hooks = _OriginalActionHooks(engine.hooks, engine.actions)
    return view


def build_heuristic(engine, *, start=None, goal=None, time_limit=8.0, allowed=None,
                    enable_hmax=True, enable_pdb=True):
    """Build a bound for the given action space (None means the full space).

    A restricted relaxation is valid for that subproblem only; final search
    certificates must use a full-space instance. PDB remains a full-space
    lower bound, including unconditional effects of already running work.
    """
    began = monotonic()
    goal = None if goal is None else tuple(goal)
    floor_view = _operation_floor_view(engine)
    if not enable_hmax and not enable_pdb:
        return lambda state, running=(): 0.0
    hmax = HMaxBound(floor_view, goal=goal, coarse=True, allowed=allowed) if enable_hmax else None
    if not enable_pdb:
        return hmax
    # PDB transitions use raw_op plus the old optimistic d/speed, never the
    # concrete DistanceCost estimator. Thus fixed_delta appears once and the
    # travel multiplier is conservatively omitted. Keep exact domain hooks for
    # PDB's compatibility check; HMax alone needs the original-action proxy.
    pattern_view = engine
    if floor_view is not engine and type(engine.hooks) is BlocksHooks:
        pattern_view = copy(floor_view)
        pattern_view.hooks = engine.hooks
    database, cache_hit = _pattern_database(pattern_view, start, goal,
                                            max(0., time_limit - (monotonic() - began)))

    if not enable_hmax:
        # This public mode historically returns a mutable PatternDatabase.
        # The combined bound keeps its table private and needs no such copy.
        return database.mutable_copy()

    @lru_cache(maxsize=20_000)
    def pattern_floor(state, keys):
        # Both PDBs project the effects of in-flight actions immediately.
        # Their only use of remaining durations is max(remaining), already
        # included by HMax. Repeated event states can share the lookup.
        return database(state, tuple((key, 0.) for key in keys))

    def estimate(state, running=()):
        relaxed = hmax(state, running)
        pattern = pattern_floor(state, tuple(key for key, _ in running))
        if pattern > relaxed:
            estimate.pdb_improvements += 1
        return max(relaxed, pattern)

    estimate.pdb_states = database.states if database.enabled else 0
    estimate.pdb_cache_hit = cache_hit
    estimate.pdb_improvements = 0
    return estimate
