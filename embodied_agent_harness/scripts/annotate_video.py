"""Add event-aligned Chinese captions to a successful autonomous RoboCasa episode."""
import argparse
from contextlib import nullcontext
import json
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TASK = {"GetToastedBread": "烤吐司并装盘", "PrepareCoffee": "用咖啡机制作咖啡",
        "RecycleBottlesByType": "按材质整理瓶子"}
NAMES = {"toaster": "烤面包机", "lever": "压杆", "plate": "餐盘", "coffee_machine": "咖啡机",
         "start": "启动键", "dining_counter": "餐台", "counter": "台面",
         "bottle_plastic_middle": "中间的塑料瓶", "bottle_glass_middle": "中间的玻璃瓶",
         "mystery_middle": "中间的待分类瓶", "finished:toaster": "烤面包机弹起"}
MESSAGES = {"Stable lift verified": "已确认物体稳定抬起", "Placement verified": "已确认物体放置到位",
            "Predicate reached": "VLA 已达到停止条件，控制权交回 Harness",
            "VLA step budget ended before predicate": "VLA 步数已用完，停止条件未达到，控制权交回 Harness",
            "VLA grasp did not reach a stable lift": "VLA 尚未完成稳定抬升，控制权交回 Harness",
            "No stable lift": "尚未检测到稳定抬升",
            "No collision-free grasp from this base pose": "当前站位没有找到可行抓姿",
            "Grasp search reached its time budget before finding a feasible pose": "抓姿搜索已用完时间，未找到可行方案",
            "Placement not reached": "放置位置尚未通过检查",
            "Object is not held": "夹爪当前没有持有所需物体",
            "Already placed": "物体已经放置到位",
            "Base pose reached": "底盘已到达目标位置", "Wait limit reached": "等待步数已用完，条件仍未满足",
            "Condition reached": "等待条件已满足", "Appliance state checked": "已检查设备状态",
            "Appliance state did not change": "设备状态未改变，本次按压未通过验收",
            "Arm withdrawal failed after pressing": "按压后的撤离未通过检查",
            "Lost held object during Cartesian motion": "移动中检测到物体脱离夹爪",
            "Cartesian target not reached": "机械臂尚未到达目标位置"}
SKILLS = {"grasp": "抓取", "place": "放置", "move": "移动", "press": "按下", "wait_until": "等待",
          "recover": "恢复姿态", "release": "松开夹爪", "observe": "观察场景"}


def target(value, task):
    if isinstance(value, dict):
        fixture = NAMES.get(value.get("fixture"), value.get("fixture", ""))
        position = value.get("position", value.get("base_position", []))
        if position:
            coords = ", ".join(f"{v:.2f}" for v in position)
            return f"{fixture}目标点 ({coords})"
        return fixture or "指定位置"
    if value == "obj":
        return {"PrepareCoffee": "杯子", "GetToastedBread": "吐司"}.get(task, value)
    return NAMES.get(value, str(value))


def bottle_group(value, objects):
    if not isinstance(value, dict) or value.get("fixture") != "dining_counter" or "position" not in value:
        return None
    xy = np.asarray(value["position"][:2])
    groups = {"塑料瓶组": ("bottle_plastic1", "bottle_plastic2"), "玻璃瓶组": ("bottle_glass1", "bottle_glass2")}
    distances = [(np.linalg.norm(xy - objects[key]["position"][:2]), group)
                 for group, keys in groups.items() for key in keys if key in objects]
    if distances and min(distances)[0] < 0.3:
        return min(distances)[1]
    return None


def predicate_label(value, task):
    parts = value.split(':')
    if value == 'task_success':
        return '完成当前任务'
    if len(parts) == 2:
        name = target(parts[1], task)
        return {'grasped': f'抓住{name}', 'near': f'接近{name}',
                'on': f'启动{name}', 'started': f'启动{name}',
                'finished': f'等待{name}完成', 'open': f'打开{name}',
                'closed': f'关闭{name}'}.get(parts[0], value)
    if len(parts) == 3:
        obj, destination = target(parts[1], task), target(parts[2], task)
        if parts[0] == 'inside' and parts[2] == 'coffee_machine':
            return f'将{obj}放到出水口下'
        return {'in': f'将{obj}放入{destination}', 'inside': f'将{obj}放入{destination}',
                'on': f'将{obj}放到{destination}', 'beside': f'将{obj}移到{destination}旁'}.get(parts[0], value)
    return value


def describe(event, task, objects):
    name, kwargs = event["skill"], event.get("kwargs", {})
    data = event['result'].get('data', {})
    if name == 'call_vla':
        return '调用 SmolVLA · ' + predicate_label(data.get('predicate', 'task_success'), task)
    args = [target(v, task) for v in event["args"] if not isinstance(v, (float, int))]
    if not args:
        args = [target(kwargs[k], task) for k in ("object_name", "target", "fixture", "predicate") if k in kwargs]
    if name == "place" and len(args) >= 2:
        group = bottle_group(event["args"][1], objects) if task == "RecycleBottlesByType" and len(event["args"]) >= 2 else None
        if group:
            return f"将{args[0]}放到{group}旁"
        return f"将{args[0]}放到{args[1]}"
    if name == "press" and len(args) >= 2:
        return f"按下{args[0]}的{args[1]}"
    if name == 'grasp' and data.get('backend') == 'smolvla':
        return '调用 SmolVLA 抓取' + ' '.join(args)
    if name == 'move' and event.get('args') and isinstance(event['args'][0], dict):
        return '调整底盘站位与朝向' if 'base_position' in event['args'][0] else '调整机械臂接近位置'
    verb = {"move": "移至", "wait_until": "等待", "grasp": "抓取"}.get(name, SKILLS.get(name, name))
    return verb + " ".join(args)


def feedback(event):
    result = event["result"]
    message = result.get("message") or ("技能执行成功" if result["ok"] else "技能执行失败")
    text = MESSAGES.get(message, message)
    data = result.get("data") or {}
    if data.get('reason') == 'regrasp_needed':
        text = '当前抓法无法完成放置，需要暂放并重新抓取'
    elif data.get('reason') == 'base_adjustment_needed':
        text = '当前站位不满足操作，需要调整底盘位置'
    if message == "Stable lift verified" and "lift_height" in data:
        text += f"，抬升 {data['lift_height'] * 100:.1f} 厘米"
    elif message == "Appliance state checked" and data.get("predicate_satisfied"):
        text += "，启动条件已满足"
    return text


def check_description(event, task, internal, already_grasped=False):
    """Describe the implemented checks, without inventing intermediate measurements."""
    name, data = event['skill'], event['result'].get('data', {})
    if data.get('backend') == 'smolvla':
        if name == 'grasp':
            return 'VLA 输出动作；Harness 检查双指接触、抬升高度与抓持稳定性'
        goal = predicate_label(data.get('predicate', 'task_success'), task)
        return f'逐步检查停止条件：{goal}；达到条件或用完动作预算后返回结果'
    if name == 'grasp':
        approach = ('已有双指接触；继续抬升并验证稳定性' if already_grasped else
                    ('可达性与碰撞筛选；双指接触验证' if any(e['kind']=='grasp_plan' for e in internal)
                     else '按物体几何接近、闭合与抬升；双指接触验证'))
        return approach + '\n抬升 > 6 cm；相对漂移 < 3 mm；滑移速度 < 0.5 mm/s'
    if name == 'place':
        return '根据目标支撑面规划放置；释放后检查落点、放置条件与夹爪撤离'
    if name == 'press':
        return '按设备接触位置执行按压；检查开关状态变化与机械臂撤离结果'
    if name == 'move':
        routes = [e for e in internal if e['kind'] == 'navigation_plan']
        if routes:
            return f'底盘路径规划含 {len(routes[-1]["waypoints"])} 个航点；移动时检查抓持状态，到位后检查位置误差'
        return '检查目标可达性；闭环跟踪位置，检测到抓持丢失或预算耗尽时返回失败'
    if name == 'wait_until':
        value = data.get('predicate') or event['args'][0]
        return '持续推进仿真并检查停止条件：' + predicate_label(value, task)
    return '执行注册技能，限制动作预算，并将实际结果返回给上层策略'


def measured_evidence(event, task):
    data, result = event['result'].get('data', {}), event['result']
    details = []
    if data.get('hold_samples'):
        details = [f"抬升 {data['lift_height']*100:.1f} cm", f"稳定性采样 {data['hold_samples']} 次"]
        if data.get('relative_drift') is not None:
            details.append(f"相对漂移 {data['relative_drift']*1000:.2f} mm")
        if data.get('drift_speed') is not None:
            details.append(f"滑移速度 {data['drift_speed']*1000:.2f} mm/s")
    elif 'predicate_before' in data:
        state = lambda value: '满足' if value else '未满足'
        details = [f"停止条件：{state(data['predicate_before'])} → {state(data['predicate_after'])}",
                   f"实际执行 {data['vla_actions']} 个模型动作"]
    elif event['skill'] == 'place' and 'predicate_satisfied' in data:
        details = ['放置条件' + ('满足' if data['predicate_satisfied'] else '未满足'),
                   '落点检查' + ('通过' if data.get('target_position_satisfied') else '未通过')]
        withdrawal = data.get('withdrawal', {})
        if withdrawal.get('message') == 'Arm cleared the supported object':
            details.append('撤爪虽未到预设点，物体受支撑且夹爪已远离，撤离验收通过')
        elif withdrawal:
            details.append('撤爪检查' + ('通过' if withdrawal.get('ok') else '未通过'))
        if data.get('position_error') is not None:
            details.append(f"落点误差 {data['position_error']*1000:.1f} mm")
    elif event['skill'] == 'press' and 'predicate_satisfied' in data:
        details = ['设备启动条件' + ('满足' if data['predicate_satisfied'] else '未满足')]
        if data.get('withdrawal'):
            details.append('撤离检查' + ('通过' if data['withdrawal']['ok'] else '未通过'))
    elif data.get('error') is not None:
        details = [f"位置误差 {data['error']*1000:.1f} mm"]
    elif data.get('requested_error') is not None:
        details = [f"底盘目标误差 {data['requested_error']*1000:.1f} mm"]
    elif data.get('backend') == 'smolvla' and 'lift_height' in data:
        details = [f"抬升 {data['lift_height']*100:.2f} cm", f"实际执行 {data['vla_actions']} 个模型动作"]
    if not details:
        return feedback(event)
    return ('验收通过：' if result['ok'] else '验收未通过：') + '；'.join(details)


def timeline(events, row):
    intervals = []
    prior = "已读取初始场景和机器人状态"
    offset = 0
    round_number = 0
    objects = {}
    predicates = {}
    internal, rejected = [], {}
    prior_evidence = prior
    prior_ok = True
    for event in events:
        if event["kind"] == "planner":
            if event.get("model") != "gpt-6.2-astra":
                raise ValueError("Expected a logged Astra decision")
            round_number += 1
        if event['kind'] in ('grasp_plan', 'grasp_contact', 'placement_plan', 'navigation_plan',
                              'button_plan', 'rejected_grasp'):
            internal.append(event)
        if event["kind"] == "skill" and event["skill"] == "observe":
            objects = event["result"].get("data", {}).get("objects", objects)
            predicates = event['result'].get('data', {}).get('predicates', predicates)
            continue
        if event["kind"] != "skill":
            continue
        steps = event["result"]["steps"]
        if not round_number:
            raise ValueError("Skill without a planner event")
        decision = describe(event, row["task"], objects)
        result = feedback(event)
        object_name = event['result'].get('data', {}).get('object') or event.get('kwargs', {}).get('object_name')
        if object_name is None and event.get('args') and isinstance(event['args'][0], str):
            object_name = event['args'][0]
        if steps:
            intervals.append(dict(start=offset + 1, end=offset + steps, decision=decision,
                                  skill=event["skill"], prior=prior, result=result,
                                  ok=event["result"]["ok"], round=round_number,
                                  budget=event.get('kwargs', {}).get('max_steps'),
                                  check=check_description(event, row['task'], internal,
                                                          predicates.get('grasped:'+str(object_name), False)),
                                  already_grasped=predicates.get('grasped:'+str(object_name), False),
                                  grasp_search_logged=any(e['kind']=='grasp_plan' for e in internal),
                                  evidence=measured_evidence(event, row['task']),
                                  prior_evidence=prior_evidence, prior_ok=prior_ok,
                                  contacts=[e for e in internal if e['kind'] == 'grasp_contact'],
                                  rejected_before=rejected.get(object_name, 0),
                                  rejected_now=sum(e['kind'] == 'rejected_grasp' for e in internal),
                                  vla_actions=event['result'].get('data', {}).get('vla_actions',
                                      steps if event['result'].get('data', {}).get('backend') == 'smolvla' else 0),
                                  model_task_label=event['result'].get('data', {}).get('model_task_label')))
        for entry in internal:
            if entry['kind'] == 'rejected_grasp':
                rejected[entry['object']] = rejected.get(entry['object'], 0) + 1
        internal = []
        offset += steps
        # Zero-step successful checks must not hide a preceding VLA / motion failure.
        if steps or not event['result']['ok']:
            prior, prior_evidence, prior_ok = result, measured_evidence(event, row['task']), event['result']['ok']
    if not intervals or offset != row["environment_steps"]:
        raise ValueError("Logged skill durations do not cover all recorded actions")
    return intervals


def loop_description(intervals, index, ended, final):
    item = intervals[index]
    if final:
        return '汇总各阶段结果 → RoboCasa 官方任务判定通过 → 结束执行'
    if ended and index + 1 < len(intervals):
        following = intervals[index + 1]
        prefix = '保存失败抓姿；' if item['rejected_now'] else ''
        if following['round'] > item['round']:
            return prefix + f"汇总技能结果与新观测 → 高层 VLM 第 {following['round']} 轮重新规划"
        return prefix + ('验收通过 → ' if item['ok'] else '返回失败 → 同轮策略接续：') + following['decision']
    if item['rejected_before'] and item['skill'] == 'grasp' and not item['vla_actions']:
        if item['already_grasped']:
            return f"已保存 {item['rejected_before']} 个失败抓姿；本次先验证现有抓持，稳定性通过后再搬运"
        if item['grasp_search_logged']:
            return f"已保存 {item['rejected_before']} 个失败抓姿；当前几何搜索排除这些物体相对抓姿"
        return f"已保存 {item['rejected_before']} 个失败抓姿，供后续几何搜索排除"
    if index and item['round'] > intervals[index-1]['round']:
        return f"上一轮结果与新观测已反馈给高层 VLM；Harness 执行第 {item['round']} 轮计划"
    if index and not intervals[index-1]['ok']:
        return '上一技能未通过验收；当前高层策略接续执行，并继续检查真实状态'
    return '当前技能返回状态、测量值与失败原因，供策略接续或下一轮规划使用'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path, help="Verified replay in a folder containing replay.json")
    parser.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    parser.add_argument('--preview-steps', type=int, nargs='+', default=[])
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    row = json.loads((args.episode / "episode.json").read_text())
    if row["method"] not in ("harness", "harness_subagent") or row["success"] is not True or row["status"] != "completed":
        raise ValueError("Expected a completed successful Harness episode")
    events = [json.loads(line) for line in (args.episode / "events.jsonl").read_text().splitlines()]
    final = [e["observation"] for e in events if e["kind"] == "feedback"][-1]
    if not final["success"] or final["steps"] != row["environment_steps"]:
        raise ValueError("Final feedback contradicts episode outcome")
    intervals = timeline(events, row)
    video = args.video or args.episode / "execution.mp4"
    if args.video:
        verification = json.loads((video.parent / "replay.json").read_text())
        if not (verification["official_final_success"] and verification["predicates_match"] and
                verification["initial_hash"] == row["initial_hash"] and
                Path(verification["source_episode"]).resolve() == args.episode.resolve()):
            raise ValueError("Replay verification does not match episode")
    reader = imageio.get_reader(str(video))
    total = row["environment_steps"]
    if reader.count_frames() != total + 1 or abs(reader.get_meta_data()["fps"] - 20) > 0.01:
        raise ValueError("Expected initial frame followed by one frame per control step at 20 fps")
    width, height = 1152, 384
    fonts = {s: ImageFont.truetype(args.font, s) for s in (18, 21, 22, 24, 25, 27, 30)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.mp4")
    bg, fg, muted, accent = "#12212b", "#eff6f7", "#adc1c8", "#75dad4"

    def line(draw, pos, value, size, color):
        font = fonts[size]
        limit = width - pos[0] - 30
        if draw.textlength(value, font=font) > limit:
            while value and draw.textlength(value + "…", font=font) > limit:
                value = value[:-1]
            value += "…"
        draw.text(pos, value, font=font, fill=color, anchor="lt")

    def block(draw, pos, value, size, color, max_lines=2):
        font, limit = fonts[size], width-pos[0]-26
        lines, part = [], ''
        tokens = re.findall(r'\d+(?:\.\d+)?\s*(?:mm/s|mm|cm)|[A-Za-z0-9_./<>=+\-]+|.', value, re.S)
        for char in tokens:
            if char == '\n':
                lines.append(part)
                part = ''
                continue
            if part and draw.textlength(part+char, font=font) > limit:
                lines.append(part)
                part = ''
            part += char
        if part:
            lines.append(part)
        if len(lines) > max_lines:
            raise ValueError(f'Caption does not fit {max_lines} lines: {value}')
        for n, part in enumerate(lines):
            draw.text((pos[0], pos[1]+n*(size+5)), part, font=font, fill=color, anchor='lt')

    previews = set(args.preview_steps or ([0, total//2, total] if args.preview_only else []))
    if not previews.issubset(range(total+1)):
        raise ValueError('Preview step outside the saved trajectory')
    try:
        video_writer = (nullcontext(None) if args.preview_only else
                        imageio.get_writer(str(temporary), fps=20, codec='libx264', quality=8,
                                           macro_block_size=1, output_params=['-movflags', '+faststart']))
        with video_writer as writer:
            index = 0
            for step, frame in enumerate(reader):
                if frame.shape[:2] != (256, 768):
                    raise ValueError(f"Unexpected camera layout {frame.shape}")
                while step > intervals[index]["end"]:
                    index += 1
                item = intervals[index]
                ended = step == item["end"]
                if args.preview_only and step not in previews:
                    continue
                image = Image.new("RGB", (width, 744), bg)
                image.paste(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))
                d = ImageDraw.Draw(image)
                for i, label in enumerate(("左侧相机", "右侧相机", "腕部相机")):
                    x = i * 384 + 10
                    d.rectangle((x, 10, x + 91, 39), fill=bg)
                    line(d, (x + 9, 15), label, 18, fg)
                line(d, (26, 401), TASK[row["task"]], 30, fg)
                status = "RoboCasa 判定成功" if step == total else f"第 {step} / {total} 步"
                line(d, (875, 404), status, 21, accent)
                d.line((26, 447, width - 26, 447), fill="#40525c", width=1)
                line(d, (26, 466), "高层 VLM 决策", 22, accent)
                block(d, (235, 466), f"第 {item['round']} 轮规划 · {item['decision']}", 25, fg, 1)
                line(d, (26, 510), "Harness 调度", 22, accent)
                skill_step = max(0, step-item['start']+1)
                vla_active = 0 < skill_step <= item['vla_actions']
                if item['vla_actions'] and not skill_step:
                    detail = f"准备调用 SmolVLA · {item['skill']}"
                elif vla_active:
                    detail = f"SmolVLA · {item['skill']} · 已执行 {skill_step} 个模型动作"
                elif item['vla_actions']:
                    detail = "SmolVLA 动作已结束 · Harness 检查夹持稳定性"
                else:
                    executor = {'wait_until': '条件等待', 'press': '接触控制'}.get(item['skill'], '几何技能')
                    detail = f"{executor} {item['skill']} · 已执行 {skill_step} 步"
                if item['budget']:
                    detail += f" · 调用上限 {item['budget']} 步"
                block(d, (235, 510), detail, 24, fg, 1)
                line(d, (26, 554), 'Harness 检查', 22, accent)
                block(d, (235, 554), item['check'], 22, fg)
                line(d, (26, 618), 'Harness 反馈', 22, accent)
                recent_contact = [e for e in item['contacts'] if e['step'] <= step]
                color = muted
                if ended:
                    message = item['evidence']
                    color = accent if item['ok'] else '#ffc38d'
                elif recent_contact:
                    contact = recent_contact[-1]
                    message = f"第 {contact['step']} 步：记录 {len(contact['contacts'])} 处夹指接触；当前抬升稳定性尚待验收"
                else:
                    message = '上次结果：' + item['prior_evidence']
                    if not item['prior_ok']:
                        color = '#ffc38d'
                block(d, (235, 618), message, 22, color)
                line(d, (26, 682), 'Harness 闭环', 22, accent)
                block(d, (235, 682), loop_description(intervals, index, ended, step == total), 22, fg)
                if step in previews:
                    image.save(args.output.with_suffix(f'.step{step:04d}.png'))
                pixels = np.asarray(image)
                if writer is not None:
                    writer.append_data(pixels)
                if writer is not None and ended:
                    for _ in range(70 if step == total else (50 if not item['ok'] else 15)):
                        writer.append_data(pixels)
        if not args.preview_only:
            temporary.replace(args.output)
            args.output.with_suffix('.captions.json').write_text(json.dumps(dict(
                style='harness_detail_v3', decision_label='高层 VLM 决策',
                source_episode=str(args.episode.resolve()), source_video=str(video.resolve()),
                planner_model='gpt-6.2-astra', steps=total, segments=intervals,
                timing='Measurements appear only at their logged step or after skill completion; feedback pauses are added.'
            ), ensure_ascii=False, indent=2)+'\n')
    finally:
        reader.close()
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
