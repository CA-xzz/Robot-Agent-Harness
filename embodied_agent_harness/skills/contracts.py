"""Task-independent skill semantics supplied to the planner."""
from .vla_tasks import TASK_LABELS

CONTRACTS = {
    "observe": {
        "success": "Returns current images, physical state, named objects and measured predicates.",
        "effect": "No simulation steps.",
    },
    "move": {
        "limits": "max_steps: integer 1..1000.",
        "inputs": "Name: base approach. xyz or position dictionary: arm motion in world coordinates. base_position plus yaw: base waypoint.",
        "success": "Requested Cartesian or base waypoint reached. A named target reaches a collision-aware approach, which may still require a different grasp approach.",
        "options": "Cartesian dictionaries accept position, rotation (3x3), speed (0.02..0.5), tolerance (0.001..0.03), gripper (-1 open, 1 close), adjust_torso (boolean, default false). Arm-only targets are checked for reachability before execution.",
        "carrying": "An arm carry pose is used before travel. During navigation the arm retains its posture relative to the base and finger contact is monitored. A held object whose last grasp call failed validation cannot be transported until regrasped successfully or set down.",
        "failure": "Blocked waypoint, joint limit, lost object, or exhausted budget. Actual position and error are returned when available.",
    },
    "grasp": {
        "placement": "placement_target optionally names an appliance with a placement site. It filters mesh grasps by whether an upright placement pose can fit the destination. Use this when regrasping after regrasp_needed. If none fit, change base approach or use another support point.",
        "limits": "max_steps: integer 60..1000; the stable hold uses 40..180 steps within this budget.",
        "options": "backend='geometry' selects a collision-checked pinch from the mesh, including side access, and uses Cartesian control. Allow about 500 steps for a confined grasp. backend='vla' runs SmolVLA conditioned on the episode task label and stops at a stable grasp of this object. The checkpoint was trained on task labels; this option cannot condition it on an arbitrary object instruction.",
        "requires": "A reachable named object and an empty gripper. Navigate before attempting distant objects.",
        "success": "Object physically lifted at least 6 cm, then held for at least 40 steps. During the last 20, relative drift must be below 3 mm and drift speed below 0.5 mm/s, with opposing contact. ",
        "failure": "No reachable grasp, obstructed approach, missing opposing contact, unstable lift, or exhausted budget. Contact on a supporting surface is insufficient.",
        "contact_predicate": "grasped:OBJECT reports opposing finger contact only. It does not override a failed stable-lift result.",
        "retry": "Geometry grasps remember pinches that slipped, failed opposing contact, or could not fit appliance placement. Later attempts in this episode exclude those same object-relative poses, including after setting down and moving the object.",
    },
    "place": {
        "limits": "max_steps: integer 30..1000.",
        "requires": "The named object is held and the target is within arm reach. Does not navigate. A closed fixture must be opened first.",
        "inputs": "A receptacle/fixture name, or {fixture: NAME, near: OBJECT, radius: metres (default 0.25, range 0.10..0.50)}. The dictionary selects a clear point on the support surface beside the reference object. A support dictionary can instead use position: [world_x,world_y]; the height is obtained from the surface. Appliance placement sites are respected.",
        "success": "Object released, gripper withdrawn, and measured placement verified. Near placement checks support contact and horizontal distance.",
        "failure": "Object not held, closed fixture, blocked motion, unsuitable grasp orientation, failed containment, or exhausted budget. data.reason='regrasp_needed' means set down using one of data.staging_targets when provided, then grasp again before retrying. Each staging target is a valid place target dictionary. This rejection excludes the previous pinch from future geometry grasps in this episode.",
    },
    "open": {
        "limits": "max_steps: integer 30..1200.",
        "requires": "Empty gripper and a named fixture with a physical hinged door. Optional joint_name must be an observed door joint of that fixture.",
        "success": "Without joint_name, the official fixture open predicate holds. With joint_name, only that hinge must reach its open threshold; predicate_satisfied reports the whole fixture. Navigates to the handle and follows its hinge.",
        "failure": "Unreachable handle, failed grasp, lost contact, obstructed motion, or exhausted budget. Joint position and failure reason are returned when available.",
    },
    "close": {
        "limits": "max_steps: integer 30..1200.",
        "requires": "Empty gripper and a named fixture with a physical hinged door. Optional joint_name must be an observed door joint of that fixture.",
        "success": "Without joint_name, the official fixture closed predicate holds. With joint_name, only that hinge must reach its closed threshold; predicate_satisfied reports the whole fixture.",
        "failure": "Unreachable handle, obstructed motion, door stopped moving, or exhausted budget.",
    },
    "press": {
        "limits": "max_steps: integer 30..1000.",
        "requires": "Empty gripper, nearby appliance, and control start, stop, or lever.",
        "success": "Physical contact changes the measured appliance on/off state as requested, then the arm withdraws. predicate_satisfied reports appliance state even if withdrawal fails.",
        "failure": "Missing control, unreachable button, unchanged appliance state, or exhausted budget.",
    },
    "recover": {
        "limits": "max_steps: integer 30..1000.",
        "requires": "Empty gripper.",
        "success": "Arm returns toward its nominal posture through physical Cartesian actions.",
        "failure": "Object held, obstructed withdrawal, joint-limit recovery failed, or exhausted budget.",
    },
    "wait_until": {
        "limits": "max_steps: integer 0..3000.",
        "requires": "A predicate present in the observation and a finite step budget.",
        "success": "The requested predicate becomes true while simulation advances without a new motion goal.",
        "failure": "The requested predicate remains false when the wait budget ends.",
    },
    "call_vla": {
        "limits": "max_steps: integer 1..3000. instruction: nonempty string of at most 2000 characters.",
        "requires": "A requested instruction to log, finite step budget and optional observed predicate.",
        "conditioning": "The checkpoint receives task_label (default: current episode task), not the logged instruction text. Choose an appropriate trained label and use until to stop at the desired physical state. No free-form subtask language support is assumed.",
        "task_labels": list(TASK_LABELS),
        "success": "The requested predicate holds. The pretrained vision-action policy supplies robot actions.",
        "failure": "Predicate remains false at the budget limit; inspect the returned state before choosing another action.",
    },
}
