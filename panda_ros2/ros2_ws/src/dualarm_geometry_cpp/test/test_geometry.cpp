#include "dualarm_geometry_cpp/geometry.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <set>
#include <string>

namespace geo = dualarm_geometry_cpp;
namespace {

std::string model_path(const std::string& filename) {
  return ament_index_cpp::get_package_share_directory("dualarm_geometry_cpp") + "/models/" + filename;
}

class GeometryTest : public ::testing::Test {
 protected:
  geo::Geometry geometry{model_path("dual.urdf"), model_path("dual.srdf")};
  geo::State state;
};

TEST_F(GeometryTest, HomeTransformsAndClearanceMatchPandaReference) {
  for (const std::string side : {"left", "right"}) {
    const auto tcp = geometry.fk(side, state);
    EXPECT_NEAR(tcp.translation().x(), side == "left" ? -0.2829956 : 0.2829956, 1e-5);
    EXPECT_NEAR(tcp.translation().y(), 0.1429956, 1e-5);
    EXPECT_NEAR(tcp.translation().z(), 0.88688205, 1e-5);
  }
  const auto result = geometry.inspect(state);
  EXPECT_TRUE(result.collisionFree());
  // Independent exhaustive distance calculation on all non-SRDF mesh pairs.
  EXPECT_NEAR(result.distance, 0.02213568, 1e-4);
  EXPECT_NEAR(geometry.interarmDistance(state), 0.40092596, 1e-6);
}

TEST_F(GeometryTest, SevenJointIkReachesPerturbedTarget) {
  for (const std::string side : {"left", "right"}) {
    auto target_state = state;
    auto& q = side == "left" ? target_state.left : target_state.right;
    q[0] += 0.13;
    q[2] -= 0.07;
    q[6] += 0.12;
    const auto target = geometry.fk(side, target_state);
    const auto solution = geometry.ik(side, target, state, {q[6]});
    ASSERT_TRUE(solution.success) << side;
    auto reached = state;
    (side == "left" ? reached.left : reached.right) = solution.solution;
    const auto actual = geometry.fk(side, reached);
    EXPECT_LT((target.translation() - actual.translation()).norm(), 3e-4);
    EXPECT_LT(Eigen::AngleAxisd(actual.linear().transpose() * target.linear()).angle(), 0.002);
    EXPECT_GT(solution.distance, 0);
  }
}

TEST_F(GeometryTest, NonAdjacentSelfCollision) {
  state.left = {1.472, 0.4426, 0.2976, -1.4073, -1.089, 0.2113, -0.3515};
  const auto result = geometry.inspect(state);
  ASSERT_FALSE(result.collisionFree());
  EXPECT_EQ((std::set<std::string>{result.first, result.second}),
            (std::set<std::string>{"left_panda_link5", "left_panda_hand"}));
}

TEST_F(GeometryTest, WorktableCollision) {
  state.left = {-2.0899, 1.4048, -0.5689, -2.1206, -0.0634, 2.4424, 2.5308};
  const auto result = geometry.inspect(state);
  ASSERT_FALSE(result.collisionFree());
  const std::set<std::string> pair{result.first, result.second};
  EXPECT_EQ(pair.count("worktable"), 1u);
  EXPECT_TRUE(pair.count("left_panda_link5") || pair.count("left_panda_link7"));
}

TEST_F(GeometryTest, OppositeArmCollision) {
  state.left = {1.7359, 0.7766, -1.5444, -1.7055, -0.2066, 3.0197, 1.0212};
  const auto result = geometry.inspect(state);
  ASSERT_FALSE(result.collisionFree());
  const std::set<std::string> pair{result.first, result.second};
  EXPECT_TRUE(pair.count("left_panda_leftfinger") || pair.count("left_panda_rightfinger"));
  EXPECT_TRUE(pair.count("right_panda_link7") || pair.count("right_panda_hand"));
  const auto batch = geometry.checkTrajectoryBatch("left",geo::State{}, {geo::kHome,state.left},false);
  ASSERT_FALSE(batch.success);
  EXPECT_EQ(batch.first_invalid,1u);
  EXPECT_NEAR(batch.min_distance,result.distance,1.e-12);
  EXPECT_NEAR(batch.min_interarm_distance,geometry.interarmDistance(state),1.e-12);
  EXPECT_LE(batch.min_interarm_distance,0.);
}

TEST_F(GeometryTest, PayloadContactExemptionIsLocalToItsFingertips) {
  geo::SceneObject block;
  block.id = "block";
  block.size = Eigen::Vector3d(0.060, 0.008, 0.040);
  state.left_finger = geometry.fingerOpening(0.045) / 2;
  geo::Pose relative = geo::Pose::Identity();
  relative.translation() = Eigen::Vector3d(0., 0.0225 - 0.004, 0.);
  block.pose = geometry.fk("left", state) * relative;
  auto contact = geometry.inspect(state, {block});
  EXPECT_FALSE(contact.collisionFree());
  EXPECT_TRUE(contact.first == "left_panda_leftfinger" || contact.second == "left_panda_leftfinger");
  EXPECT_TRUE(geometry.inspect(state, {block}, {"left_panda_leftfinger:block"}).collisionFree());
  EXPECT_FALSE(geometry.inspect(state, {block}, {"left_panda_rightfinger:block"}).collisionFree());
  EXPECT_THROW(geometry.inspect(state, {block}, {"worktable:block"}), std::invalid_argument);
  block.attached_arm = "left";
  block.pose = relative;
  EXPECT_TRUE(geometry.inspect(state, {block}).collisionFree());
  block.pose.translation().y() += 1e-6;
  EXPECT_FALSE(geometry.inspect(state, {block}).collisionFree());
  // The home TCP's positive Z axis points down toward the worktable at world Z = 0.40 m.
  block.pose.translation().z() = 0.49;
  block.size = Eigen::Vector3d::Constant(0.20);
  EXPECT_FALSE(geometry.inspect(state, {block}).collisionFree());
}

TEST_F(GeometryTest, SupportRequiresHorizontalFaceOverlapAndZeroGap) {
  geo::SceneObject bottom, top;
  bottom.id = "base";
  bottom.size = Eigen::Vector3d(0.060,0.045,0.040);
  bottom.pose.translation() = Eigen::Vector3d(0.,0.1,0.42);
  top = bottom;
  top.id = "middle";
  top.pose.translation().z() = 0.46;
  const std::vector<std::string> seat{"seat:worktable:base","seat:base:middle"};
  ASSERT_TRUE(geometry.inspect(state,{bottom,top},seat).collisionFree());
  EXPECT_FALSE(geometry.inspect(state,{bottom,top}).collisionFree());
  for (double dz : {-1e-9, 1e-9}) {
    top.pose.translation().z() = 0.46 + dz;
    EXPECT_FALSE(geometry.inspect(state,{bottom,top},seat).collisionFree());
    EXPECT_EQ(dz > 0,geometry.inspect(state,{bottom,top},{"seat:worktable:base","support:base:middle"}).collisionFree());
  }
  top.pose.translation().z() = 0.46;
  top.pose.translation().x() = 0.061;
  EXPECT_FALSE(geometry.inspect(state,{bottom,top},seat).collisionFree());
}

TEST_F(GeometryTest, ApproachingTablePreservesCertifiedGapBelowGjkTolerance) {
  geo::SceneObject block;
  block.id = "approaching";
  block.size = Eigen::Vector3d(0.060,0.045,0.040);
  block.pose.linear() = Eigen::AngleAxisd(1.e-9,Eigen::Vector3d::UnitX()).toRotationMatrix();
  const double radius = block.pose.linear().row(2).cwiseAbs().dot(block.size/2.);
  for (double gap : {8.8e-9, -8.8e-9}) {
    block.pose.translation() = Eigen::Vector3d(0.1,0.1,0.4+radius+gap);
    auto r = geometry.inspect(state,{block},{"support:worktable:approaching"});
    EXPECT_EQ(r.collisionFree(),gap>0) << r.distance;
    if (gap>0) EXPECT_GE(r.distance, gap-1e-14);
    EXPECT_FALSE(geometry.inspect(state,{block},{"seat:worktable:approaching"}).collisionFree());
  }
}

TEST_F(GeometryTest, InclinedFingerUnderBeamCertifiesApproachAndRejectsPenetration) {
  state.left = {0.6891341422105678, 0.5968929984471478, -0.08935828957069678,
                -2.389875219922129, -1.6769128862879017, 1.9912014636950464,
                -2.5161355702336192};
  state.left_finger = geometry.fingerOpening(0.006)/2.;
  geo::SceneObject beam;
  beam.id = "beam";
  beam.size = Eigen::Vector3d(0.220,0.045,0.030);
  beam.pose.translation() = Eigen::Vector3d(-0.026,0.1,0.455);
  beam.pose.linear() = Eigen::AngleAxisd(3.1e-9,Eigen::Vector3d::UnitX()).toRotationMatrix();
  const std::string finger = "left_panda_rightfinger";
  const std::vector<std::string> bearing{"bearing:"+finger+":beam"};
  for (double gap : {3.1352e-7,-1.316669e-4}) {
    const double before = geometry.bearingGap(state,finger,beam);
    ASSERT_TRUE(std::isfinite(before));
    beam.pose.translation() += (gap-before)*beam.pose.linear().col(2);
    ASSERT_NEAR(geometry.bearingGap(state,finger,beam),gap,1e-14);
    const auto result = geometry.inspect(state,{beam},bearing);
    EXPECT_EQ(result.collisionFree(),gap>0) << result.first << ":" << result.second;
    if (gap>0) {
      EXPECT_GT(result.distance,0.);
      EXPECT_LE(result.distance,gap+1e-14);
    }
    EXPECT_FALSE(geometry.inspect(state,{beam},{"seated_tip:"+finger+":beam"}).collisionFree());
  }
}

TEST_F(GeometryTest, BilateralGraspChecksBothPhysicalPads) {
  geo::SceneObject piece;
  piece.id = "workpiece";
  piece.size = Eigen::Vector3d(0.060,0.045,0.040);
  piece.pose = geometry.fk("left",state);
  const auto opening = geometry.fingerOpening(0.045)/2;
  state.left_finger = opening;
  EXPECT_TRUE(geometry.inspect(state,{piece},{"grasp:left:workpiece"}).collisionFree());
  for (double error : {-1e-8, 1e-8}) {
    state.left_finger = opening+error;
    EXPECT_FALSE(geometry.inspect(state,{piece},{"grasp:left:workpiece"}).collisionFree());
  }
}

TEST_F(GeometryTest, RejectsInvalidJointPositionsAndInactiveArm) {
  state.left[3] = 0.1;  // Joint 4's upper position limit is negative.
  EXPECT_THROW(geometry.inspect(state), std::invalid_argument);
  geo::Geometry single(model_path("single.urdf"), model_path("single.srdf"));
  EXPECT_FALSE(single.hasArm("right"));
  EXPECT_THROW(single.fk("right", geo::State{}), std::invalid_argument);
}

TEST_F(GeometryTest, NativeMultiSeedKeepsBothArmsInsideFenceAndMargins) {
  auto goal = state;
  goal.left[0] += .17;
  goal.left[2] -= .12;
  const auto pose = geometry.fk("left",goal);
  auto solution = geometry.solveIkMultiSeed("left",pose,state,true);
  ASSERT_TRUE(solution.success);
  auto sample = state;
  sample.left=solution.solution;
  EXPECT_TRUE(geometry.fk("left",sample).matrix().isApprox(pose.matrix(),1.e-12));
  EXPECT_TRUE(geometry.inspect(sample).collisionFree());
  state.right[0]=2.85; // Hard-legal, outside first-bringup margin.
  EXPECT_FALSE(geometry.solveIkMultiSeed("left",pose,state,true).success);
}

TEST_F(GeometryTest, BatchDetectsMidpathAndSceneChangesWithoutMisses) {
  std::vector<geo::JointArray> samples;
  for (int i=0;i<=100;++i) {
    auto q=state.left;
    q[0]+=.9*i/100.;
    samples.push_back(q);
  }
  auto frame=state;
  frame.left=samples[50];
  geo::SceneObject obstacle;
  obstacle.id="blocked";
  obstacle.size=Eigen::Vector3d::Constant(.06);
  obstacle.pose=geometry.fk("left",frame);
  size_t first=samples.size();
  for (size_t i=0;i<samples.size();++i) {
    frame.left=samples[i];
    const auto one=geometry.inspect(frame,{obstacle});
    const auto batch=geometry.checkTrajectoryBatch("left",state,{samples[i]},false,{obstacle});
    ASSERT_EQ(one.collisionFree(),batch.success) << i;
    if (!one.collisionFree()) first=std::min(first,i);
    if (one.collisionFree()) {
      EXPECT_NEAR(one.distance,batch.min_distance,1e-12);
      EXPECT_NEAR(geometry.interarmDistance(frame),batch.min_interarm_distance,1e-12);
    }
  }
  ASSERT_GT(first,0u);
  ASSERT_LT(first,samples.size()-1);
  const auto blocked=geometry.checkTrajectoryBatch("left",state,samples,false,{obstacle});
  EXPECT_FALSE(blocked.success);
  EXPECT_EQ(first,blocked.first_invalid);
  obstacle.pose.translation().z()+=2.;
  const auto clear=geometry.checkTrajectoryBatch("left",state,samples,false,{obstacle});
  EXPECT_TRUE(clear.success) << clear.error;
  EXPECT_EQ(samples.size(),clear.tcp_positions.size());
}

TEST_F(GeometryTest, HotSceneMatchesColdGeometryAfterEverySceneInputChanges) {
  state.left_finger = geometry.fingerOpening(.045) / 2.;
  geo::SceneObject piece;
  piece.id = "piece";
  piece.size = Eigen::Vector3d(.060,.045,.040);
  const auto grasp_pose = geometry.fk("left",state);
  piece.pose = grasp_pose;
  const std::vector<std::string> grasp{"grasp:left:piece"};

  auto compare = [&](bool expected_free, const std::vector<std::string>& rules) {
    // Each oracle starts with no prior scene, placements or distance results.
    geo::Geometry cold(model_path("dual.urdf"),model_path("dual.srdf"));
    const auto reference = cold.inspect(state,{piece},rules);
    const auto hot = geometry.checkTrajectoryBatch("left",state,{state.left},false,{piece},rules);
    EXPECT_EQ(reference.collisionFree(),expected_free);
    EXPECT_EQ(hot.success,reference.collisionFree());
    EXPECT_NEAR(hot.min_distance,reference.distance,1.e-12);
    EXPECT_NEAR(hot.min_interarm_distance,cold.interarmDistance(state),1.e-12);
  };

  compare(true,grasp);
  compare(false,{});  // Same contact, no permission.
  piece.pose.translation().z() += 2.;
  compare(true,{});   // Same box clear of the closed fingers.
  piece.pose = grasp_pose;
  compare(true,grasp);
  piece.size.y() = .047;
  compare(false,grasp);  // Two millimetres wider at the same pose.
  piece.size.y() = .045;
  piece.pose = geo::Pose::Identity();
  piece.pose.translation().y() = .005;
  piece.attached_arm = "left";
  compare(false,{});     // Offset inside the closed donor finger.
  piece.attached_arm = "right";
  compare(true,{});      // Same relative transform inside the open receiver.
}

TEST_F(GeometryTest, DeterministicNativeRouteDetoursAroundBlockedEdge) {
  geo::Geometry single(model_path("single.urdf"),model_path("single.srdf"));
  auto goal=state.left;
  goal[0]+=1.4;
  geo::State midpoint=state;
  midpoint.left[0]+=.7;
  geo::SceneObject obstacle;
  obstacle.id="midpoint";
  obstacle.pose=single.fk("left",midpoint);
  obstacle.size=Eigen::Vector3d::Constant(.09);
  ASSERT_FALSE(single.inspect(midpoint,{obstacle}).collisionFree());
  const auto route=single.planRoute("left",state,goal,false,{obstacle},{},.01);
  ASSERT_GE(route.size(),2u);
  EXPECT_EQ(route.back(),goal);
  EXPECT_EQ(route,single.planRoute("left",state,goal,false,{obstacle},{},.01));
  auto from=state.left;
  for (const auto& to:route) {
    double span=0.;
    for (size_t j=0;j<from.size();++j) span=std::max(span,std::abs(to[j]-from[j]));
    const int count=std::max(1,static_cast<int>(std::ceil(span/.01)));
    for (int i=0;i<=count;++i) {
      auto sample=state;
      for (size_t j=0;j<from.size();++j) sample.left[j]=from[j]+(to[j]-from[j])*double(i)/count;
      ASSERT_TRUE(single.inspect(sample,{obstacle}).collisionFree()) << i;
    }
    from=to;
  }
}
}  // namespace
