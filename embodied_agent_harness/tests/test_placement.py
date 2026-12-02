import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from embodied_agent_harness.skills.placement import nearby_support_point
from embodied_agent_harness.skills.robot_skills import RobotSkills
from embodied_agent_harness.environments.robocasa_env import RoboCasaEnvironment


class PlacementTests(unittest.TestCase):
    def test_object_pose_feedback_corrects_pivot_and_translation(self):
        from scipy.spatial.transform import Rotation
        from embodied_agent_harness.skills.placement import held_tool_goal
        hand_position=np.array([.1,.2,1.2]);hand_rotation=Rotation.from_euler('xyz',[.1,.5,.2]).as_matrix()
        object_position=np.array([.2,.3,1.1]);object_rotation=Rotation.from_euler('xyz',[.2,-.1,.3]).as_matrix()
        target_position=np.array([.5,.6,1.]);target_rotation=Rotation.from_euler('z',.3).as_matrix()
        target_hand,target_hand_rotation=held_tool_goal(hand_position,hand_rotation,object_position,object_rotation,target_position,target_rotation)
        offset=hand_rotation.T@(object_position-hand_position)
        np.testing.assert_allclose(target_hand+target_hand_rotation@offset,target_position,atol=1e-12)
        np.testing.assert_allclose(target_hand_rotation@hand_rotation.T@object_rotation,target_rotation,atol=1e-12)
        unchanged=held_tool_goal(hand_position,hand_rotation,object_position,object_rotation,object_position,object_rotation)
        np.testing.assert_allclose(unchanged[0],hand_position,atol=1e-12)
        np.testing.assert_allclose(unchanged[1],hand_rotation,atol=1e-12)

    def test_carry_lifts_bottom_above_neighbor_before_retraction(self):
        from embodied_agent_harness.skills.placement import carry_clearance
        objects={name:SimpleNamespace(size=np.array(size),bottom_offset=-np.array(size)/2,
                    top_offset=np.array(size)/2) for name,size in
                 [('held',[.05,.05,.20]),('neighbor',[.07,.07,.30]),('far',[.1,.1,2.])]}
        positions={'held':np.array([0.,.5,1.18]),'neighbor':np.array([0.,.35,1.07]),'far':np.array([3.,3.,2.])}
        env=SimpleNamespace(env=SimpleNamespace(objects=objects,obj_body_id={name:i for i,name in enumerate(objects)},
            sim=SimpleNamespace(data=SimpleNamespace(body_xmat=np.tile(np.eye(3).reshape(1,9),(3,1))))),
            position=lambda name:positions[name].copy())
        height=carry_clearance(env,['held'],np.array([0.,.5,1.25]),np.array([0.,.1,1.4]))
        self.assertAlmostEqual(height,1.45)

    def test_fixture_view_uses_loaded_pose_without_changing_metadata(self):
        import xml.etree.ElementTree as ET
        from scipy.spatial.transform import Rotation
        class Fixture:
            root_body='machine_main'
            def __init__(self):self._obj=ET.Element('body',pos='2 -1.5 1',euler='0 0 0')
            @property
            def pos(self):return np.fromstring(self._obj.get('pos'),sep=' ')
            @property
            def rot(self):return np.fromstring(self._obj.get('euler'),sep=' ')[2]
        fixture=Fixture();original=ET.tostring(fixture._obj)
        env=RoboCasaEnvironment.__new__(RoboCasaEnvironment)
        env.env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(body_name2id=lambda name:0),
            data=SimpleNamespace(body_xpos=np.array([[2.,-1.3,1.]]),body_xmat=Rotation.from_euler('z',.3).as_matrix().reshape(1,9))))
        view=env.measured_fixture(fixture)
        np.testing.assert_allclose(view.pos,[2.,-1.3,1.])
        self.assertAlmostEqual(view.rot,.3)
        self.assertEqual(ET.tostring(fixture._obj),original)

    def scene(self):
        obj=SimpleNamespace(size=np.array([.08,.08,.20]))
        positions={'held':np.array([0.,-.5,1.2]),'reference':np.array([.1,0.,1.1]),
                   'neighbor':np.array([.1,-.16,1.1])}
        fixture=SimpleNamespace(pos=np.array([0.,0.,.5]),rot=.6,
            get_reset_regions=lambda env:{'top':{'offset':[0.,0.,.5],'size':[.8,.8]}})
        env=SimpleNamespace(env=SimpleNamespace(objects={k:obj for k in positions}),
            position=lambda name:positions[name].copy(),raw={'robot0_base_pos':np.array([0.,-1.,.5])})
        return env,fixture

    def test_upright_placement_rotation_preserves_rigid_grasp(self):
        from scipy.spatial.transform import Rotation
        from embodied_agent_harness.skills.placement import upright_tool_rotation
        hand=Rotation.from_euler('xyz',[.2,1.1,.6]).as_matrix()
        for angle in (0.,1.2,3.141592653589793):
            body=Rotation.from_euler('x',angle).as_matrix()
            corrected=upright_tool_rotation(hand,body)
            np.testing.assert_allclose((corrected@hand.T@body)[:,2],[0.,0.,1.],atol=1e-10)

    def test_measured_grasp_searches_between_coarse_yaw_angles(self):
        from scipy.spatial.transform import Rotation
        from embodied_agent_harness.skills.placement import appliance_placement_goals
        obj=SimpleNamespace(bottom_offset=np.array([0.,0.,-.05]),
                            top_offset=np.array([0.,0.,.05]),size=np.array([.08,.08,.1]))
        env=SimpleNamespace(env=SimpleNamespace(objects={'cup':obj},obj_body_id={'cup':0},
            sim=SimpleNamespace(model=SimpleNamespace(site_name2id=lambda name:0),
                data=SimpleNamespace(site_xpos=np.array([[.5,.1,1.]]),body_xmat=np.eye(3).reshape(1,9)))),
            position=lambda name:np.array([0.,0.,1.]))
        fixture=SimpleNamespace(naming_prefix='machine_',rot=0.)
        def ik(env,position,rotation):
            yaw=Rotation.from_matrix(rotation).as_euler('xyz')[2]
            return dict(position_error=0.,orientation_error=0.,joint_margin=.2,joints=[yaw,float(position[2])])
        def contacts(env,joints,**kwargs):
            return [] if -.95<joints[0]<-.70 and joints[1]<1.20 else [['machine','wrist']]
        with patch('embodied_agent_harness.skills.placement.support_clearance',return_value=0.), \
                patch('embodied_agent_harness.skills.kinematics.pose_ik',side_effect=ik), \
                patch('embodied_agent_harness.skills.grasp_geometry.collision_pairs',side_effect=contacts):
            goals=appliance_placement_goals(env,'cup',fixture,np.array([0.,0.,1.1]),np.eye(3),allow_settling=True)
        self.assertEqual(len(goals),1)
        yaw=Rotation.from_matrix(goals[0]['rotation']).as_euler('xyz')[2]
        self.assertTrue(-.95<yaw<-.70)
        self.assertAlmostEqual(yaw,-np.pi/4)
        with patch('embodied_agent_harness.skills.placement.support_clearance',return_value=.06), \
                patch('embodied_agent_harness.skills.kinematics.pose_ik',side_effect=ik), \
                patch('embodied_agent_harness.skills.grasp_geometry.collision_pairs',side_effect=contacts):
            self.assertEqual(appliance_placement_goals(env,'cup',fixture,np.array([0.,0.,1.1]),np.eye(3),allow_settling=True),[])

    def test_support_clearance_uses_proposed_hand_orientation(self):
        import mujoco
        from scipy.spatial.transform import Rotation
        from embodied_agent_harness.skills.placement import support_clearance
        model=SimpleNamespace(geom_name2id=lambda name:0,geom_type=[mujoco.mjtGeom.mjGEOM_BOX],
                              geom_size=np.array([[.04,.02,.08]]))
        data=SimpleNamespace(site_xpos=np.array([[0.,0.,1.]]),site_xmat=np.eye(3).reshape(1,9),
                             geom_xpos=np.array([[0.,0.,1.]]),geom_xmat=np.eye(3).reshape(1,9))
        robot=SimpleNamespace(eef_site_id={'right':0},gripper={'right':SimpleNamespace(contact_geoms=['finger'])})
        env=SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),robots=[robot]))
        destination=np.array([0.,0.,.05]);floor=np.zeros(3)
        self.assertAlmostEqual(support_clearance(env,destination,floor),.038)
        self.assertAlmostEqual(support_clearance(env,destination,floor,margin=.002),.032)
        self.assertEqual(support_clearance(env,destination,floor,rotation=Rotation.from_euler('x',np.pi/2).as_matrix()),0.)

    def test_near_placement_fits_rotated_support_and_clears_neighbors(self):
        from scipy.spatial.transform import Rotation
        env,fixture=self.scene()
        point=nearby_support_point(env,'held',fixture,'reference')
        self.assertLessEqual(np.linalg.norm(point[:2]-env.position('reference')[:2]),.25+1e-9)
        self.assertAlmostEqual(point[2],1.)
        local=Rotation.from_euler('z',fixture.rot).as_matrix().T@(point-fixture.pos)
        self.assertTrue(np.all(abs(local[:2]) < .4-.08/2))
        for name in ('reference','neighbor'):
            self.assertGreater(np.linalg.norm(point[:2]-env.position(name)[:2]),.08*np.sqrt(2)+.025)

    def test_no_free_region_fails_without_actions(self):
        env,fixture=self.scene()
        fixture.get_reset_regions=lambda env:{'top':{'offset':[0,0,.5],'size':[.05,.05]}}
        with self.assertRaisesRegex(ValueError,'No clear'):
            nearby_support_point(env,'held',fixture,'reference')

    def test_appliance_placement_uses_official_alignment_predicate(self):
        fx=SimpleNamespace(check_receptacle_placement_for_pouring=lambda env,obj:True)
        env=RoboCasaEnvironment.__new__(RoboCasaEnvironment)
        env.env=SimpleNamespace(fixture_refs={'machine':fx})
        env.grasped=lambda name:False
        self.assertTrue(env.condition('inside:cup:machine'))
        env.grasped=lambda name:True
        self.assertFalse(env.condition('inside:cup:machine'))

    def test_millimetre_sampling_region_is_a_point_target_for_appliance(self):
        obj=SimpleNamespace(bottom_offset=np.array([0.,0.,-.05]),top_offset=np.array([0.,0.,.05]),size=np.array([.08,.08,.1]))
        fx=SimpleNamespace(naming_prefix='machine_',check_receptacle_placement_for_pouring=lambda *a:False,rot=0.,pos=np.array([.5,.1,1.]),size=np.array([.2,.2,.2]))
        env=SimpleNamespace(steps=0,env=SimpleNamespace(objects={'cup':obj},fixture_refs={'machine':fx},
            sim=SimpleNamespace(model=SimpleNamespace(site_name2id=lambda name:0),
                data=SimpleNamespace(site_xpos=np.array([[.5,.1,1.]]),body_xmat=np.eye(3).reshape(1,9)),),obj_body_id={"cup":0}),
            fixtures={'machine':fx},condition=lambda p:False,grasped=lambda name:True,
            raw={'robot0_base_pos':np.array([0.,0.,.5])},position=lambda name:np.array([0.,0.,1.1]))
        skill=RobotSkills(env,SimpleNamespace(context=None))
        skill._pose=lambda:(np.array([0.,0.,1.2]),np.eye(3))
        with patch('embodied_agent_harness.skills.placement.appliance_placement_goals',return_value=[{'rotation':np.eye(3)}]), \
                patch('embodied_agent_harness.skills.placement.upright_alignment_pose',return_value={'position':np.array([0.,0.,1.2]),'rotation':np.eye(3)}), \
                patch('embodied_agent_harness.skills.kinematics.pose_ik',return_value={'joint_path':[{'position':np.array([0.,0.,1.2]),'rotation':np.eye(3)}]}), \
                patch('embodied_agent_harness.skills.placement.support_clearance',return_value=0.), \
                patch('embodied_agent_harness.skills.placement.reachable_placement_approach',side_effect=lambda e,n,p,r,o,**kwargs:p+o), \
                patch.object(skill,'_servo',side_effect=[{'ok':True},{'ok':True},{'ok':False}]) as servo:
            skill.place('cup','machine')
        self.assertEqual(servo.call_count,3)
        self.assertAlmostEqual(servo.call_args.args[0][2],1.153)


if __name__=='__main__':
    unittest.main()
