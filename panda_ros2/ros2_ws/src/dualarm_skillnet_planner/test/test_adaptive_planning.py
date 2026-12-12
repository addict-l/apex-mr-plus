"""Optimality and abstraction reuse across independent Panda planning requests."""

from collections import OrderedDict
from pathlib import Path

import pytest

from skillnet.capability.oracle import Status
from skillnet.core.engine import Engine
from skillnet.core.logic import Fact
from skillnet.domains.blocks import load_problem, problem_from_data, tomllib
from skillnet.pipeline import run
from skillnet.planning import heuristic
from skillnet.planning.search import search

ASSETS = Path(__file__).resolve().parents[4] / 'assets'


def problem(name):
    return load_problem(ASSETS / 'panda_workcell' / (name + '.toml'),
                        ASSETS / 'skills/blocks_v1.toml')


# Reference makespans measured on the original planner, with a unit certificate.
@pytest.mark.parametrize('name,expected', [
    ('single_pick_place', 38.290960714),
    ('handover', 56.706274417),
    ('tower', 108.149300666),
    ('cantilever', 108.497664883),
])
def test_fixture_optima(name, expected, monkeypatch):
    if name == 'tower':
        # Keep the production expansion cap. This tests search complexity
        # independently of CPU time available to a concurrent CI worker.
        monkeypatch.setattr('skillnet.planning.search._HMAX_PROBE_SECONDS', 10.)
    answer = run(problem(name)).schedule
    assert answer.status == 'solved'
    assert answer.makespan == expected
    assert answer.lower_bound == expected
    assert answer.suboptimality_bound == 1.
    assert answer.stages[0]['phase'] == 'hmax_probe'
    if name == 'tower':
        assert len(answer.stages) == 1
        assert answer.expanded <= answer.stages[0]['expansion_budget'] == 2000
    if name == 'cantilever':
        assert any(stage.get('pdb_improvements', 0) > 0 for stage in answer.stages)


def test_pdb_cache_replans_and_invalidates(monkeypatch):
    monkeypatch.setattr(heuristic, '_PDB_CACHE', OrderedDict())
    first = Engine(problem('single_pick_place'))
    cold = heuristic.build_heuristic(first, time_limit=3.)
    assert cold.pdb_states and not cold.pdb_cache_hit

    # Service requests create fresh engines. A measured completed pick is a
    # different start but lies in the completed abstraction.
    second = Engine(problem('single_pick_place'))
    pick = next(a for a in second.actions.values() if a.name == 'pick'
                and second.satisfied(a.pre, second.initial)
                and second.oracle.evaluate(a.capability)[0] == Status.VALID)
    measured = second.execute(pick, second.initial)
    warm = heuristic.build_heuristic(second, start=measured, time_limit=3.)
    assert warm.pdb_cache_hit and warm(measured) == cold(measured)
    assert warm(second.start(pick, second.initial), ((pick.key, .5),)) == cold(
        first.start(pick, first.initial), ((pick.key, .5),))

    second.hooks.speeds['A'] /= 2
    speed_changed = heuristic.build_heuristic(second, time_limit=3.)
    assert not speed_changed.pdb_cache_hit and speed_changed.pdb_states
    second.oracle.update(Fact('reach', ('A', pick.args[-1])), Status.UNKNOWN, 'measured')
    assert not heuristic.build_heuristic(second, time_limit=3.).pdb_cache_hit
    goal = [Fact('held', ('A', pick.args[1]))]
    assert not heuristic.build_heuristic(second, goal=goal, time_limit=3.).pdb_cache_hit


def test_incomplete_pdb_never_poisons_future_request(monkeypatch):
    monkeypatch.setattr(heuristic, '_PDB_CACHE', OrderedDict())
    engine = Engine(problem('single_pick_place'))
    timed_out = heuristic.build_heuristic(engine, time_limit=0.)
    assert not timed_out.pdb_cache_hit and not timed_out.pdb_states
    recovered = heuristic.build_heuristic(engine, time_limit=3.)
    assert not recovered.pdb_cache_hit and recovered.pdb_states
    assert heuristic.build_heuristic(engine, time_limit=3.).pdb_cache_hit


def test_public_pdb_mutations_are_isolated_across_requests(monkeypatch):
    monkeypatch.setattr(heuristic, '_PDB_CACHE', OrderedDict())
    engine = Engine(problem('single_pick_place'))
    options = dict(goal=[Fact('held', ('A', 'red'))], time_limit=3.)
    first = heuristic.build_heuristic(engine, enable_hmax=False, **options)
    second = heuristic.build_heuristic(engine, enable_hmax=False, **options)
    expected = first(engine.initial)
    assert first.event_enabled and expected > 0.
    for db in (first, second):
        initial = db.project(engine.initial)
        db.distances[0][db.state_ids[initial]] = 1.e6
        db.event_distances[db.event_ids[initial, ()]] = 1.e6
        assert db(engine.initial) >= 1.e6
        db.state_ids.clear()
        db.event_ids.clear()
        db.regions.clear()
        db.position_classes.clear()
        next(iter(db.class_positions.values())).clear()
        db.travel_cache.clear()
        warm = heuristic.build_heuristic(engine, **options)
        assert warm.pdb_cache_hit
        clean = heuristic.build_heuristic(engine, enable_hmax=False, **options)
        assert clean(engine.initial) == expected
        assert all(clean.class_positions.values())


def test_pdb_cache_misses_uncovered_measured_start(monkeypatch):
    monkeypatch.setattr(heuristic, '_PDB_CACHE', OrderedDict())
    engine = Engine(problem('single_pick_place'))
    picked = engine.execute(engine.parse_action('pick(A, red, stock_c)'), engine.initial)
    cold = heuristic.build_heuristic(engine, start=picked, time_limit=3.)
    assert cold.pdb_states and not cold.pdb_cache_hit
    # No action moves the arm back to home. The graph built after the pick
    # therefore cannot cover the newly observed arm_at(A, home_A).
    returned_home = heuristic.build_heuristic(engine, start=engine.initial, time_limit=3.)
    assert returned_home.pdb_states and not returned_home.pdb_cache_hit
    assert heuristic.build_heuristic(engine, start=picked, time_limit=3.).pdb_cache_hit


def test_slot_dependency_change_requires_fresh_pdb(monkeypatch):
    monkeypatch.setattr(heuristic, '_PDB_CACHE', OrderedDict())
    with (ASSETS / 'panda_workcell/single_pick_place.toml').open('rb') as source:
        task = tomllib.load(source)
    task['fill_all_slots'] = False
    task['slot'] = [dict(id='base', type='2x4', pos=[0., .1, 0.]),
                    dict(id='top', type='2x4', pos=[0., .1, .04])]
    task['capabilities']['reach']['valid']['A'].extend(('base', 'top'))
    library = problem('single_pick_place').library

    def build():
        return heuristic.build_heuristic(Engine(problem_from_data(task, library)), time_limit=3.)

    first = build()
    assert first.pdb_states and not first.pdb_cache_hit
    assert build().pdb_cache_hit
    task['slot'][1]['below'] = ['base']
    changed = build()
    assert changed.pdb_states and not changed.pdb_cache_hit
    assert build().pdb_cache_hit


def test_probe_and_fallback_share_one_expansion_budget():
    answer = search(Engine(problem('cantilever')), max_expansions=12, time_limit=.5)
    assert answer.status == 'budget'
    assert answer.expanded == sum(s['expanded'] for s in answer.stages) <= 12
    assert answer.stages[0]['phase'] == 'hmax_probe'
    assert all(s['expanded'] <= s['expansion_budget'] for s in answer.stages)
