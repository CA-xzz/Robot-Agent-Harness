# Codex semantic rehearsal; excluded from paid-planner comparison.
obs = observe()
if not obs["data"]["predicates"]["finished:toaster"]:
    if not obs["data"]["predicates"]["on:toaster"]:
        call_vla(obs["data"]["instruction"], max_steps=1100, until="on:toaster")
    obs = observe()
    if obs["data"]["predicates"]["on:toaster"]:
        wait_until("finished:toaster", max_steps=550)
obs = observe()
if obs["data"]["predicates"]["finished:toaster"]:
    r = grasp("obj")
    if not r["ok"]:
        r = call_vla("Take the bread out of the toaster.", max_steps=350, until="grasped:obj")
    if r["ok"]:
        move("plate", max_steps=600)
        place("obj", "plate", max_steps=300)
observe()
