from types import SimpleNamespace

import numpy as np
import panda_geometry as pg
from std_msgs.msg import String
import json

from dualarm_motion_tpg.compiler import translation
from dualarm_recovery_bringup.mock_scene_observer import MockObjects
from dualarm_recovery_bringup.scene import SceneNode
from dualarm_recovery_bringup.state_estimator import Facts
from test_estimator_facts import fixture, observed


def test_observed_relay_pose_is_bound_to_the_active_compilation():
    cell = fixture("relay_zone")
    state = pg.State()
    objects = MockObjects(cell)
    row = {"plan_id":cell.plan,"revision":cell.revision,"site":"buffer_zone",
           "world_xyz":[.06,-.12,.4],"yaw_rad":0.}
    data = String(data=json.dumps(dict(sha256="compiled",relay_pose=row)))
    client = SimpleNamespace(workcell=cell,relay_graph="other",relay_poses={})
    client.apply_relay = lambda: SceneNode.apply_relay(client)
    old = cell.sites["buffer_zone"].copy()
    SceneNode.receive_compiled_relay(client,data)
    np.testing.assert_equal(cell.sites["buffer_zone"],old)
    client.relay_graph = "compiled"
    client.apply_relay()
    obj = objects.objects["red"]
    assert np.array_equal(cell.sites["buffer_zone"],row["world_xyz"])
    obj.pose = translation(cell.sites["buffer_zone"] + [0.,0.,obj.size[2]/2])
    facts,_,stable = Facts(cell).summarize(observed(objects,state),state)
    assert stable and "at(red, buffer_zone)" in facts
