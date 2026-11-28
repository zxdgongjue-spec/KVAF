#!/usr/bin/env python3
"""Post-build import and ABI check for the in-tree KVAF Python package."""

from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-npu", "--require-aiv", dest="require_npu", action="store_true")
    options = parser.parse_args()

    import kvaf

    if options.require_npu:
        missing = [name for name in ("DeviceAccessTable", "AclGraph")
                   if not hasattr(kvaf, name)]
        runtime = getattr(kvaf, "NpuRuntime", None)
        if runtime is None:
            missing.append("NpuRuntime")
        else:
            required = (
                "batch_free", "batch_get", "check_batch_get_status",
                "start_batch_get_kernel_profile", "batch_get_kernel_profile",
                "stop_batch_get_kernel_profile", "supports_async_batch_put",
                "prepare_put", "submit_put", "finish_put", "abort_put",
            )
            missing.extend(f"NpuRuntime.{name}" for name in required
                           if not hasattr(runtime, name))
        if missing:
            binding = getattr(getattr(kvaf, "_native", kvaf), "__file__", "unknown")
            raise RuntimeError(f"KVAF NPU binding at {binding} is missing: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
