import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from embodied_agent_harness.skills.navigation import grid_route, expanded_obstacles, oriented_obstacle
from embodied_agent_harness.skills.robot_skills import RobotSkills


class NavigationTests(unittest.TestCase):
    def test_rotated_door_does_not_block_empty_corners_of_its_aabb(self):
        rotation=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
        obstacle=oriented_obstacle([0.,0.],rotation*np.array([.5,.05]),np.eye(2)*.1,padding=0.)
        point=np.array([.4,-.4])
        route=grid_route(point,point,[obstacle],resolution=.04)
        np.testing.assert_allclose(route[-1],point)

    def test_route_avoids_rotated_door_and_robot_footprint(self):
        rotation=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
        obstacle=oriented_obstacle([0.,0.],rotation*np.array([.5,.05]),np.eye(2)*.1,padding=.015)
        points=grid_route([-.8,-.8],[.8,.8],[obstacle],resolution=.04)
        for a,b in zip(points,points[1:]):
            samples=np.linspace(a,b,100)-obstacle['centre']
            blocked=np.all(abs(samples@obstacle['axes'].T)<=obstacle['radii'],axis=1)
            self.assertFalse(blocked.any())

    def test_reaching_snapped_point_does_not_report_requested_waypoint_success(self):
        arm = SimpleNamespace(origin_ori=np.eye(3))
        robot = SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={"right":arm}))
        env = SimpleNamespace(steps=0,raw={"robot0_base_pos":np.array([0.,0.,.7])},
                              env=SimpleNamespace(objects={},robots=[robot]))
        skills=RobotSkills(env,SimpleNamespace(context=None))
        skills.recover=lambda max_steps: {"ok":True}
        skills._pose=lambda: (np.array([.3,0.,1.25]),np.eye(3))
        def reach(point,yaw,max_steps):
            env.raw["robot0_base_pos"][:2]=point
            return {"ok":True,"data":{}}
        skills._base_servo=reach
        with patch("embodied_agent_harness.skills.navigation.plan_route",return_value=[np.array([.8,0.])]):
            result=skills.move({"base_position":[1.,0.],"yaw":0.})
        self.assertFalse(result["ok"])
        self.assertAlmostEqual(result["data"]["requested_error"],.2)
        self.assertEqual(result["data"]["position"],[.8,0.])

    def test_high_handle_uses_support_width_not_chassis_width(self):
        fixture = [(np.array([1.,0.,.7]),np.array([.02,.02,.05]))]
        parts = [(np.array([-.2,0.,.2]),np.array([.35,.25,.19])),
                 (np.array([-.05,0.,.6]),np.array([.12,.12,.2]))]
        rectangles = expanded_obstacles(fixture,parts,padding=0.)
        self.assertEqual(len(rectangles),1)
        np.testing.assert_allclose(rectangles[0][0],[.91,-.14])
        np.testing.assert_allclose(rectangles[0][1],[1.19,.14])

    def test_floor_obstacle_uses_full_chassis_width(self):
        fixture = [(np.array([1.,0.,.1]),np.array([.02,.02,.05]))]
        parts = [(np.array([-.2,0.,.2]),np.array([.35,.25,.19])),
                 (np.array([-.05,0.,.6]),np.array([.12,.12,.2]))]
        rectangles = expanded_obstacles(fixture,parts,padding=0.)
        self.assertEqual(len(rectangles),1)
        np.testing.assert_allclose(rectangles[0][0],[.83,-.27])
        np.testing.assert_allclose(rectangles[0][1],[1.57,.27])

    def test_route_avoids_table_between_start_and_goal(self):
        rectangle = (np.array([-.5,-.5]),np.array([.5,.5]))
        points = grid_route([-1.,0.],[1.,0.],[rectangle])
        self.assertGreater(len(points),2)
        for a,b in zip(points,points[1:]):
            samples = np.linspace(a,b,100)
            self.assertFalse(np.any(np.all((samples>=rectangle[0])&(samples<=rectangle[1]),axis=1)))
        np.testing.assert_allclose(points[-1],[1.,0.])

    def test_blocked_target_is_reported(self):
        with self.assertRaisesRegex(ValueError,"inside an obstacle"):
            grid_route([-1.5,0.],[0.,0.],[(np.array([-1.,-1.]),np.array([1.,1.]))])
