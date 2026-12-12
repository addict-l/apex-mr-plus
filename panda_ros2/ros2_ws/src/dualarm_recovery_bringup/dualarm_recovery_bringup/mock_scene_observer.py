"""Opt-in mock observations for workpieces in the GenericSystem workcell."""
from dualarm_interfaces.msg import WorldFactState
import numpy as np

from .scene import (ARM_NAMES, EPS, SNAPSHOT_QOS, SceneNode, observed_object, pose_message,
                    scene_object, seconds, spin, translation)


class MockObjects:
    def __init__(self, cell):
        self.cell = cell
        self.objects = {}
        self.external_stamps = {}
        for name,row in cell.blocks.items():
            size = np.asarray(cell.types[row["type"]]["size"])
            site = row.get("at",row.get("installed_in"))
            pose = translation(cell.sites[site] + [0.,0.,size[2]/2])
            self.objects[name] = scene_object(name,size,pose)

    def observe(self, packet, now):
        if packet.header.frame_id != "world" or not -.05 <= now-seconds(packet.header.stamp) <= .5:
            raise ValueError("Stale mock scene observation or unknown frame")
        updates = {}
        for msg in packet.objects:
            obj = observed_object(msg)
            t = seconds(msg.pose.header.stamp)
            if msg.attached or not -.05 <= now-t <= .5 or t < self.external_stamps.get(obj.id,0):
                raise ValueError("Mock camera update requires a fresh, free object")
            if obj.id not in self.cell.blocks and not obj.id.startswith("obstacle_"):
                raise ValueError("Unknown fixture object")
            if obj.id in updates:
                raise ValueError("Duplicate mock observation")
            if obj.id in self.objects and not np.array_equal(obj.size,self.objects[obj.id].size):
                raise ValueError("Observed size disagrees with the fixture")
            updates[obj.id] = obj,t
        for name,(obj,t) in updates.items():
            self.objects[name],self.external_stamps[name] = obj,t

    def measure(self, state):
        for arm,row in self.cell.events.items():
            obj = self.objects.get(row["block_id"])
            if obj is None:
                continue
            measured = getattr(state,arm+"_finger")
            width = self.cell.geo.finger_opening(obj.size[1])/2
            kind = row["action_type"]
            receiver = (kind == "handover" and
                        self.cell.steps[row["skill_step_id"]]["args"][1] == ARM_NAMES[arm])
            if (kind == "pick" or receiver) and obj.attached_arm != arm and abs(measured-width) <= EPS:
                if self.cell.bilateral(arm,obj,state):
                    world = self.cell.world(obj,state)
                    obj.pose = np.linalg.inv(self.cell.geo.fk(arm,state)) @ world
                    obj.attached_arm = arm
            elif kind == "place" and obj.attached_arm == arm and measured > width + EPS:
                obj.pose = self.cell.world(obj,state)
                obj.attached_arm = ""


class MockSceneObserver(SceneNode):
    def __init__(self):
        super().__init__("mock_scene_observer")
        self.create_subscription(WorldFactState,"/mock/scene_observations",self.observe,10)
        self.pub = self.create_publisher(WorldFactState,"/scene/object_poses",SNAPSHOT_QOS)
        self.create_timer(.05,self.publish)

    def reset(self):
        self.scene=MockObjects(self.workcell)

    def observe(self, msg):
        if self.workcell:
            try:
                self.scene.observe(msg,self.now())
            except ValueError as exc:
                self.get_logger().warning(str(exc))

    def on_sample(self, state):
        self.scene.measure(state)

    def publish(self):
        if not self.samples or self.now()-self.samples[-1][0] > .5:
            return
        _,stamp,state = self.samples[-1]
        items=[pose_message(obj,self.workcell.world(obj,state),stamp) for obj in self.scene.objects.values()]
        self.pub.publish(self.snapshot(items,stamp))


def main():
    spin(MockSceneObserver)
