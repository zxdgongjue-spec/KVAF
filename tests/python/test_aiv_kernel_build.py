#!/usr/bin/env python3
"""Exercise the real kernel CMake graph with a CANN SDK-symbol tool double.

Each compiled module defines g_tilingKey; the linker rejects duplicate globals.
This verifies packaging/dependencies only, not CANN code generation.
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

TOOL = r'''
import json
from pathlib import Path
import sys

args = sys.argv[1:]
if args == ['--version']:
    print('CANN tool double, not real hardware')
    sys.exit(0)
output_index = args.index('-o') + 1
output = Path(args[output_index])
if Path(sys.argv[0]).name == 'ccec':
    source = next(Path(a) for a in args if a.endswith('.asc'))
    symbols = ['g_tilingKey', source.stem]
else:
    symbols = []
    for i, arg in enumerate(args):
        if i != output_index and arg.endswith('.o'):
            for symbol in json.loads(Path(arg).read_text()):
                if symbol in symbols:
                    sys.exit('duplicate symbol: ' + symbol)
                symbols.append(symbol)
output.write_text(json.dumps(symbols))
'''


def run(args):
    result = subprocess.run([str(a) for a in args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)


def main():
    cmake = sys.argv[1]
    repo = Path(__file__).resolve().parents[2]
    operator = repo / 'access_operator'
    with tempfile.TemporaryDirectory(prefix='kvaf kernel build-') as directory:
        root = Path(directory)
        for path in ('direct', 'gather/urma_aiv', 'scatter/urma_aiv', 'common/aiv'):
            relative = Path('algorithms/get') / path
            shutil.copytree(operator / relative, root / 'access_operator' / relative)
        shutil.copytree(repo / 'access_operator/cmake', root / 'access_operator/cmake')
        shutil.copytree(repo / 'access_operator/include/ubmem', root / 'access_operator/include/ubmem')
        shutil.copytree(repo / 'common/include', root / 'common/include')
        sdk = root / 'sdk'
        (sdk / 'include/simt_api').mkdir(parents=True)
        (sdk / 'include/kernel_operator.h').touch()
        (sdk / 'include/simt_api/device_atomic_functions.h').touch()
        (sdk / 'include/simt_api/device_functions.h').touch()
        for name in ('ccec', 'ld.lld'):
            tool = root / name
            tool.write_text(f'#!{sys.executable}\n' + TOOL)
            tool.chmod(0o755)
        (root / 'CMakeLists.txt').write_text(f'''
cmake_minimum_required(VERSION 3.18)
project(kernel_build_check NONE)
set(KVAF_ENABLE_AIV_BATCH_GET ON)
set(ASCEND_CANN_PACKAGE_PATH "{sdk.as_posix()}")
set(KVAF_KERNEL_OPERATOR_DIR "{sdk.as_posix()}/include")
set(KVAF_SIMT_API_DIR "{sdk.as_posix()}/include")
set(KVAF_ACCESS_OPERATOR_SOURCE_DIR "{(root / 'access_operator').as_posix()}")
set(KVAF_AIV_ALGORITHM_INCLUDE_DIR "${{KVAF_ACCESS_OPERATOR_SOURCE_DIR}}/algorithms/get/direct/urma_aiv/include")
set(KVAF_AIV_ALGORITHM_BIN_DIR "${{CMAKE_BINARY_DIR}}/bin")
set(KVAF_CCEC "{root.as_posix()}/ccec")
set(KVAF_LLD "{root.as_posix()}/ld.lld")
add_subdirectory(access_operator/algorithms/get/direct/common/kernel kernel)
add_subdirectory(access_operator/algorithms/get/common/aiv aiv)
''')
        build = root / 'build'
        run([cmake, '-S', root, '-B', build])
        run([cmake, '--build', build, '--target', 'kvaf_gather_batch_get_kernel', '-j4'])
        assert (build / 'bin/kvaf_gather_batch_get_kernels.o').is_file()
        assert not (build / 'bin/kvaf_scatter_batch_get_kernels.o').exists()
        assert not (build / 'bin/kvaf_execute_batch_get_kernels.o').exists()
        command = [cmake, '--build', build, '--target', 'kvaf_batch_get_kernels', '-j4']
        run(command)
        for directory, stem, symbol in (
                ('kernel', 'kvaf_execute_batch_get', 'execute_batch_get_kernels'),
                ('aiv/scatter', 'kvaf_scatter_batch_get', 'execute_scatter_batch_get_aiv'),
                ('aiv/gather', 'kvaf_gather_batch_get', 'execute_gather_batch_get_aiv')):
            product = build / directory / f'{stem}_kernels.o'
            installed = build / 'bin' / product.name
            assert product.read_bytes() == installed.read_bytes()
            assert json.loads(product.read_text()) == ['g_tilingKey', symbol]
        direct = build / 'kernel/kvaf_execute_batch_get_kernels.o'
        old_mtime = direct.stat().st_mtime_ns
        # A missing deployed companion must be restored by an incremental build.
        companion = build / 'bin/kvaf_scatter_batch_get_kernels.o'
        companion.unlink()
        run(command)
        assert companion.is_file()
        assert direct.stat().st_mtime_ns == old_mtime
        gather = build / 'aiv/gather/kvaf_gather_batch_get_kernels.o'
        gather_before = (gather.read_bytes(), gather.stat().st_mtime_ns)
        scatter_source = root / 'access_operator/algorithms/get/scatter/urma_aiv/kernel/execute_scatter_batch_get_aiv.asc'
        scatter_source.write_text(scatter_source.read_text() + '\n// isolation rebuild\n')
        run([cmake, '--build', build, '--target', 'kvaf_scatter_batch_get_kernel', '-j4'])
        assert (gather.read_bytes(), gather.stat().st_mtime_ns) == gather_before
        assert direct.stat().st_mtime_ns == old_mtime
    print('AIV kernel build packaging: PASS')


if __name__ == '__main__':
    main()
