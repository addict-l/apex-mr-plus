"""Exercise independent DDS lifecycle-response and status arrival order."""
from types import SimpleNamespace

import pytest
from dualarm_recovery_bringup import bag_capture


@pytest.mark.parametrize("publish_idle",[True,False])
def test_mock_activation_when_lifecycle_reply_is_lost(monkeypatch,publish_idle):
    clock = [0.]
    monkeypatch.setattr(bag_capture.time,"monotonic",lambda:clock[0])
    statuses,queries,discarded = [],[],[]
    lost = SimpleNamespace(done=lambda:False)
    def query(request):
        queries.append(request)
        return lost
    def spin_once(timeout_sec):
        clock[0] += timeout_sec
        if publish_idle and queries and not statuses:
            statuses.append(SimpleNamespace(state="IDLE"))
    current = SimpleNamespace(call_async=query,remove_pending_request=discarded.append)
    change = SimpleNamespace(call_async=lambda _:pytest.fail("No observed state authorized a transition"))
    executor = SimpleNamespace(spin_once=spin_once)
    if publish_idle:
        bag_capture.wait_for_mock_activation(executor,statuses,current,change,())
        assert len(queries)==1 and discarded==[lost]
    else:
        with pytest.raises(TimeoutError,match="IDLE"):
            bag_capture.wait_for_mock_activation(executor,statuses,current,change,())
        assert queries and len(discarded)==len(queries)
