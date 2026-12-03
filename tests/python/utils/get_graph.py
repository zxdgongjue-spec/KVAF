"""Captured Get resources and input validation shared by graph benchmarks."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace


class GraphInputs:
    def __init__(self, make_plan, miss_count, output, stream):
        self.make_plan = make_plan
        self.fixed = make_plan()
        self.miss_count = miss_count
        self.output = output
        self.stream = stream

    def prepare(self, count):
        for target, source in zip(self.fixed, self.make_plan()):
            target.copy_(source)
        self.miss_count.fill_(count)
        self.output.zero_()
        self.stream.synchronize()


class GetGraph:
    def __init__(self, graph, api, stream):
        self.graph, self.api, self.stream = graph, api, stream
        self.validated = False

    def replay(self):
        if self.api == "acl":
            self.graph.replay(self.stream)
        else:
            self.graph.replay()

    def replay_timed(self):
        # GraphInputs.prepare has already fenced the input producers.
        return self.graph.replay_timed()

    def synchronize(self):
        self.stream.synchronize()


@contextmanager
def captured_get(args, runtime, torch, kvaf, execution, output, stream, submit):
    """Use a real warmup forward to prepare the single-node benchmark graph."""
    execution.drain_get(runtime)
    execution.release_output(runtime)
    with captured_get_resources(args, runtime, torch, kvaf, execution, stream,
                                [submit]) as (graph, _):
        yield graph


@contextmanager
def captured_get_resources(args, runtime, torch, kvaf, execution, stream, submits):
    """Exercise automatic node collection without changing replay timing."""
    options = dict(execution.get_kwargs)
    options.pop("output_lease", None)
    options.pop("graph_lease", None)
    resources = runtime.graph_resources()
    graph = None
    capturing = False
    replay = None
    try:
        with torch.npu.stream(stream):
            with resources.prepare(stream):
                for submit in submits:
                    submit(options)
        graph = kvaf.AclGraph() if args.graph_api == "acl" else torch.npu.NPUGraph()
        replay = GetGraph(graph, args.graph_api, stream)
        replay.leases = resources.leases
        with resources.capture(stream):
            if args.graph_api == "acl":
                graph.capture_begin(stream)
                capturing = True
                for submit in submits:
                    submit(options)
                capturing = False
                graph.capture_end()
            else:
                with torch.npu.graph(graph, stream=stream):
                    for submit in submits:
                        submit(options)
        yield replay, resources
    finally:
        try:
            if capturing:
                graph.capture_end()
        finally:
            # Direct replay is intentionally owned by the caller. Never release
            # captured addresses before the stream and native graph are retired.
            stream.synchronize()
            if graph is not None:
                graph.reset()
            resources.close(discard_result=not (replay and replay.validated))


@contextmanager
def captured_get_nodes(args, runtime, torch, kvaf, execution, stream, nodes, *, deferred_discard=None):
    """Keep explicit leases available for the per-node report regression."""
    options = dict(execution.get_kwargs)
    options.pop("output_lease", None)
    leases = []
    graph = None
    capturing = False
    replay = None

    def submit_nodes():
        for lease, (_, submit) in zip(leases, nodes):
            submit(dict(options, graph_lease=lease))

    try:
        for output, _ in nodes:
            leases.append(runtime.begin_get_graph(execution.get_config, output, args.request_length, stream))
        graph = kvaf.AclGraph() if args.graph_api == "acl" else torch.npu.NPUGraph()
        replay = GetGraph(graph, args.graph_api, stream)
        if args.graph_api == "acl":
            graph.capture_begin(stream)
            capturing = True
            submit_nodes()
            capturing = False  # AclGraph closes capture even when capture_end raises.
            graph.capture_end()
        else:
            with torch.npu.graph(graph, stream=stream):
                submit_nodes()
        yield replay, leases
    finally:
        try:
            if capturing:
                graph.capture_end()
        finally:
            stream.synchronize()
            if graph is not None:
                graph.reset()
            discard = sys.exc_info()[0] is not None or not (replay and replay.validated)
            if discard and deferred_discard is not None:
                # A failed shared transport can only close after every graph
                # referencing it has been destroyed and handed to discard.
                deferred_discard.extend(leases)
            else:
                end_get_graph_leases(runtime, stream, leases, discard=discard)


def end_get_graph_leases(runtime, stream, leases, *, discard):
    """End all leases after graph destruction, retrying shared-domain discard."""
    remaining = list(leases)
    for _ in range(2 if discard else 1):
        failed = []
        for lease in remaining:
            try:
                runtime.end_get_graph(lease, stream, discard_result=discard)
            except Exception as error:
                failed.append((lease, error))
        if not failed:
            return
        remaining = [lease for lease, _ in failed]
    raise failed[0][1]


def validate_aiv_gather_scatter_graphs(runtime, torch, kvaf, config, stream, table,
                                   inputs, output, full, verify, *, guard, scatter_window_rows=None):
    """Run the same multi-graph lifecycle for AIV Gather and Scatter outside timing."""
    indices, offsets, rows = inputs
    args = SimpleNamespace(graph_api="acl", request_length=indices.numel())
    execution = SimpleNamespace(get_config=config, get_kwargs={"execution": config})
    counts = [torch.full((1,), full, dtype=torch.int32, device=output.device) for _ in range(4)]
    outputs = [torch.empty_like(output) for _ in range(3)] + [output]

    def submit(index, options):
        runtime.batch_get(table, indices, offsets, counts[index], rows, outputs[index],
                          stream=stream, **options)

    def node(index):
        return outputs[index], lambda options: submit(index, options)

    def prepare(active):
        for index, count in active.items():
            counts[index].fill_(count)
            outputs[index].fill_(guard)
        torch.npu.synchronize()

    def check(index, lease, active, replays):
        runtime.check_batch_get_status(stream, graph_lease=lease)
        verify(outputs[index], active)
        if scatter_window_rows is not None:
            snapshot = runtime.scatter_profile(graph_lease=lease)
            final_rows = (active - 1) % scatter_window_rows + 1 if active else 0
            if (any(p["sequence"] != replays for p in snapshot)
                    or sum(p["requests"] for p in snapshot) != final_rows):
                raise AssertionError("Scatter graph profile does not match this node's replay and final window")

    deferred = []
    prepare(dict.fromkeys(range(4), full))
    try:
        with captured_get_nodes(args, runtime, torch, kvaf, execution, stream, [node(0), node(1)],
                                deferred_discard=deferred) as (a, al):
            with captured_get_nodes(args, runtime, torch, kvaf, execution, stream, [node(2)],
                                    deferred_discard=deferred) as (b, bl):
                b.replay()
                check(2, bl[0], full, 1)
                for lease in al:
                    try:
                        runtime.check_batch_get_status(stream, graph_lease=lease)
                    except ValueError as error:
                        if "has not been replayed" not in str(error):
                            raise
                    else:
                        raise AssertionError("graph A accepted graph B's completion")
                prepare({0: full, 1: 0})
                a.replay()
                check(0, al[0], full, 1)
                check(1, al[1], 0, 1)
                partial = full // 2
                prepare({3: partial})
                submit(3, execution.get_kwargs)
                runtime.drain_get()
                verify(outputs[3], partial)
                prepare({0: partial, 1: full})
                a.replay()
                a.replay()
                check(0, al[0], partial, 3)
                check(1, al[1], full, 3)
                check(2, bl[0], full, 1)
                b.validated = True
            check(1, al[1], full, 3)
            prepare({0: full, 1: partial})
            a.replay()
            check(0, al[0], full, 4)
            check(1, al[1], partial, 4)
            a.validated = True
    finally:
        if deferred:
            original = sys.exc_info()[1]
            try:
                end_get_graph_leases(runtime, stream, deferred, discard=True)
            except Exception as error:
                if original is None:
                    raise
                print(f"AIV multi-graph discard also failed: {error}", file=sys.stderr, flush=True)
    print("AIV_GET_MULTI_GRAPH_CORRECTNESS_PASS", flush=True)


def validate_graph_inputs(graph, inputs, check, count, replays, *, fixed_count=False):
    """Exercise full, partial and zero prefixes before either timing mode."""
    counts = (count,) if fixed_count else (count, count // 2, 0, min(1, count), count)
    for iteration in range(max(5, replays)):
        active = counts[iteration % len(counts)]
        inputs.prepare(active)
        graph.replay()
        graph.synchronize()
        check(inputs.fixed, active)
