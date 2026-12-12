"""Reconstruct SkillNet facts from synchronized object poses and Panda feedback."""
import json

from dualarm_interfaces.msg import WorldFactState
from dualarm_motion_tpg.compiler import TABLE_Z
import numpy as np
import panda_geometry as pg

from .scene import (ARM_NAMES, EPS, SNAPSHOT_QOS, SceneNode, observed_object,
                    scene_object, seconds, spin, translation)


def footprints_overlap(a, b):
    offset = b.pose[:2,3]-a.pose[:2,3]
    for axis in [*a.pose[:2,:2].T,*b.pose[:2,:2].T]:
        span = sum(np.abs(box.pose[:2,:2].T @ axis) @ (box.size[:2]/2) for box in (a,b))
        if abs(axis @ offset) >= span-EPS:
            return False
    return True


def horizontal(obj):
    return np.linalg.norm(obj.pose[:3,2]-[0.,0.,1.]) <= EPS


def bottom(obj):
    return obj.pose[2,3] - obj.size[2]/2


def top(obj):
    return obj.pose[2,3] + obj.size[2]/2


class Facts:
    def __init__(self, cell):
        self.cell = cell
        self.drops = {}

    def support_tip(self, arm, site, obj, state):
        if obj is None:
            slot = self.cell.slots[site]
            size = np.asarray(self.cell.types[slot["type"]]["size"])
            obj = scene_object(site+"_witness",size,translation(self.cell.sites[site]+[0,0,size[2]/2]))
        gaps = [self.cell.geo.bearing_gap(state,f"{arm}_panda_{f}finger",obj) for f in ("left","right")]
        return abs(min(gaps)) <= EPS

    def summarize(self, observations, state):
        boxes, held, installed, occupied = {}, {}, {}, {}
        facts, locations = set(), {}
        stable = True
        for msg in observations:
            obj = observed_object(msg)
            if obj.id in boxes:
                raise ValueError("Duplicate perceived object")
            if obj.id in self.cell.blocks and not np.array_equal(
                    obj.size,self.cell.types[self.cell.blocks[obj.id]["type"]]["size"]):
                raise ValueError("Observed dimensions disagree with the workcell")
            boxes[obj.id] = obj
            if not msg.attached:
                continue
            arm = msg.attached_arm
            if arm in held or arm not in self.cell.arms or obj.id not in self.cell.blocks:
                raise ValueError("Conflicting observed ownership")
            local = np.linalg.inv(self.cell.geo.fk(arm,state)) @ obj.pose
            attached = scene_object(obj.id,obj.size,local,arm)
            stable &= self.cell.bilateral(arm,attached,state)
            held[arm] = obj.id
            facts.add(f"held({ARM_NAMES[arm]}, {obj.id})")
        if not self.cell.blocks.keys() <= boxes.keys():
            raise ValueError("Incomplete object observation")

        for name,row in self.cell.blocks.items():
            if name in held.values():
                continue
            obj = boxes[name]
            stable &= horizontal(obj)
            target = obj.pose[:3,3] - [0.,0.,obj.size[2]/2]
            matches = [site for site,xyz in self.cell.sites.items()
                       if np.max(abs(target-xyz)) <= EPS and
                       (site not in self.cell.slots or self.cell.slots[site]["type"] == row["type"])]
            if len(matches)>1:
                raise ValueError("Ambiguous measured placement")
            if matches and matches[0] in self.cell.slots:
                site = matches[0]
                if site in installed:
                    raise ValueError("Double installation")
                installed[site] = obj
                facts.update([f"installed({name}, {site})",f"filled({site})"])
                continue
            # A dropped workpiece has a measured table-frame bottom position.
            # It can only become pickable once it is seated and within the table.
            on_table = (horizontal(obj) and abs(bottom(obj)-TABLE_Z) <= EPS and
                        np.all(np.abs(obj.pose[:2,3])+np.abs(obj.pose[:2,:2]) @ (obj.size[:2]/2)
                               <= [.750,.575]))
            stable &= on_table
            if matches:
                site = matches[0]
            else:
                site = "dyn_"+name
                yaw = float(np.arctan2(obj.pose[1,0],obj.pose[0,0]))
                if on_table:
                    self.drops[site] = dict(id=site,pos=(target-[0.,0.,TABLE_Z]).tolist(),yaw=yaw)
                else:
                    continue
            if site in occupied:
                raise ValueError("Double occupancy")
            occupied[site] = obj
            facts.add(f"at({name}, {site})")
        locations.update(self.drops)
        for site in self.drops.keys() | self.cell.locations.keys():
            if site not in occupied and self.cell.locations.get(site,{}).get("kind") != "handover":
                facts.add(f"empty({site})")
        supporting = {}
        for arm,label in ARM_NAMES.items():
            if arm not in self.cell.arms:
                continue
            site = self.cell.support.get(arm)
            if site and self.support_tip(arm,site,installed.get(site),state):
                if arm in held:
                    raise ValueError("Supporting hand also holds a workpiece")
                supporting[arm] = site
                facts.add(f"supporting({label}, {site})")
            elif arm not in held:
                facts.add(f"free({label})")
            xyz = self.cell.geo.fk(arm,state)[:3,3]
            known = self.cell.events.get(arm,{}).get("slot_id") or self.cell.last_site.get(arm)
            if np.max(np.abs(np.asarray(getattr(state,arm))-pg.State().left)) < 1.e-8:
                place = "home_"+label
            elif known in self.cell.sites and np.linalg.norm(xyz[:2]-self.cell.sites[known][:2]) < .045:
                place = known
            else:
                place = "paused_"+label
                locations[place] = dict(id=place,pos=(xyz-[0.,0.,TABLE_Z]).tolist(),yaw=0.)
            facts.add(f"arm_at({label}, {place})")

        for site,obj in installed.items():
            slot = self.cell.slots[site]
            bases = [installed[s] for s in slot["support_surfaces"] if s in installed]
            seated = any(abs(bottom(obj)-top(base)) <= EPS and footprints_overlap(base,obj)
                         for base in bases)
            stable &= seated or ("worktable" in slot["support_surfaces"] and abs(bottom(obj)-TABLE_Z)<=EPS)
            if slot.get("overhang") and site not in supporting.values() and len(bases)<2:
                # Releasing support requires positive stability margin for the
                # installed beam and all of its configured counterweights.
                anchors = [installed[a] for a in slot.get("anchors",[]) if a in installed]
                masses = [self.cell.types[self.cell.blocks[b.id]["type"]]["mass"] for b in [obj,*anchors]]
                com = np.average([b.pose[:2,3] for b in [obj,*anchors]], axis=0, weights=masses)
                stable &= any(np.all(np.abs(base.pose[:2,:2].T @ (com-base.pose[:2,3])) < base.size[:2]/2)
                              for base in bases)
        free = [b for b in boxes.values() if b.id not in held.values()]
        for i,a in enumerate(free):
            for b in free[:i]:
                if min(top(a),top(b))-max(bottom(a),bottom(b)) > EPS and footprints_overlap(a,b):
                    stable = False
        return sorted(facts),[json.dumps(v) for v in locations.values()],bool(stable)


class StateEstimator(SceneNode):
    def __init__(self):
        super().__init__("state_estimator")
        self.scene = None
        self.create_subscription(WorldFactState,"/scene/object_poses",self.receive,SNAPSHOT_QOS)
        self.pub = self.create_publisher(WorldFactState,"/world_fact_state",SNAPSHOT_QOS)
        self.create_timer(.1,self.estimate)

    def reset(self):
        self.scene = None
        self.start_stamp = self.now()
        self.facts = Facts(self.workcell)

    def receive(self,msg):
        if (self.workcell and msg.header.frame_id=="world" and seconds(msg.header.stamp)>=self.start_stamp
                and (not self.scene or seconds(msg.header.stamp)>=seconds(self.scene.header.stamp))):
            self.scene = msg

    def estimate(self):
        if not self.scene or not self.samples:
            return
        t = seconds(self.scene.header.stamp)
        if self.now()-t>.5:
            return
        stamp,_,state = min(self.samples,key=lambda row:abs(row[0]-t))
        if abs(t-stamp)>.015:
            return
        msg = self.snapshot(self.scene.objects,self.scene.header.stamp)
        try:
            msg.facts,msg.dynamic_locations,msg.structural_stable = self.facts.summarize(msg.objects,state)
        except (ValueError,KeyError) as exc:
            self.get_logger().warning(f"Incomplete fact snapshot: {exc}",throttle_duration_sec=1.)
            msg.structural_stable = False
        self.pub.publish(msg)


def main():
    spin(StateEstimator)
