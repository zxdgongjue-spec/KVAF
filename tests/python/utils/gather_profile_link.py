"""Select exactly identified Gather windows from measured graph replays."""

PROFILE_EDGE_FRACTION = .1


def profile_watermark(snapshot):
    linked = [worker for worker in snapshot if "gather_link" in worker]
    if not linked or any("gather_link" not in worker and worker.get("active_requests", 0)
                         for worker in snapshot):
        raise RuntimeError("Gather correlation is unavailable; rebuild NPU Host/Python and the AICPU package")
    if any(not worker["gather_link"].get("epoch") or not worker["gather_link"].get("region") for worker in linked):
        raise RuntimeError("Gather profiling requires the unified CPU region identity; rebuild both sides")
    launches = {int(worker["gather_link"]["launch_sequence"]) for worker in linked}
    if len(launches) != 1:
        raise RuntimeError("Gather workers do not describe the same completed launch")
    stride = int(linked[0]["gather_trace_stride"])
    capacity = int(linked[0]["gather_trace_capacity"])
    if stride <= 0 or capacity <= 0:
        raise RuntimeError("invalid Gather correlation sampling policy")
    if any(int(worker["gather_trace_stride"]) != stride or int(worker["gather_trace_capacity"]) != capacity
           for worker in linked):
        raise RuntimeError("Gather workers use different trace sampling policies")
    return dict(launch_sequence=launches.pop(), stride=stride, capacity=capacity,
                lanes={int(worker["gather_link"]["lane"]): dict(worker["gather_link"]) for worker in linked})


def select_linked_samples(snapshot, measurement, graph_calls):
    start = measurement["profile_start"]
    window = measurement["window"]
    margin = (window["stop"] - window["start"]) * PROFILE_EDGE_FRACTION
    lower, upper = window["start"] + margin, window["stop"] - margin
    stable = measurement["stable_replays"]
    selected = []
    overwritten = 0
    for worker in snapshot:
        link = worker.get("gather_link")
        if not link and not worker.get("active_requests", 0):
            continue
        if not link or int(link["lane"]) not in start["lanes"]:
            raise RuntimeError("Gather correlation metadata changed during measurement")
        before = start["lanes"][int(link["lane"])]
        if any(link[key] != before[key] for key in ("epoch", "region", "session", "control_address", "lane")):
            raise RuntimeError("Gather CPU session or lane changed during measurement")
        if int(link["launch_sequence"]) != int(start["launch_sequence"]) + measurement["batches"] * graph_calls:
            raise RuntimeError("Gather launch counter does not match the measured replay count")
        timed = 0
        for sample in worker.get("gather_trace", []):
            launch = int(sample["launch_sequence"])
            ordinal = launch - int(start["launch_sequence"]) - 1
            if not 0 <= ordinal < measurement["batches"] * graph_calls:
                continue
            timed += 1
            replay, node = divmod(ordinal, graph_calls)
            if not stable["first"] or not stable["first"] <= replay + 1 <= stable["last"]:
                continue
            identity = sample["gather_link"]
            if any(identity[key] != link[key] for key in ("epoch", "region", "session", "control_address", "lane")):
                raise RuntimeError("Gather trace has an unrelated CPU identity")
            if (identity["first_sequence"] != sample["sequence"] or identity["last_sequence"] != sample["sequence"] or
                    identity["windows"] != 1 or int(identity["launch_sequence"]) != launch):
                raise RuntimeError("Gather trace does not identify one wire window")
            selected.append(dict(sample, replay=replay + 1, graph_node=node,
                                 stable_host_start=lower, stable_host_stop=upper))
        expected = int(link["last_sequence"]) // start["stride"] - int(before["last_sequence"]) // start["stride"]
        overwritten += max(0, expected - timed)
    if not selected:
        raise RuntimeError("no linked Gather samples in the stable measurement interval; "
                           "increase --seconds or reduce --graph-calls")
    return selected, dict(scope="linked_stable_window_samples", samples=len(selected),
                          stride=start["stride"], capacity_per_lane=start["capacity"],
                          stable_host_start=lower, stable_host_stop=upper,
                          first_stable_replay=stable["first"], last_stable_replay=stable["last"],
                          sampling_policy="deterministic_reservoir", unretained_timed_samples=overwritten,
                          host_readback_in_measurement=False)
