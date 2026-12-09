"""Isolated exact-source CPU/build/format checks; never packages or admits a capsule."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess as S

PLAN = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('fold', PLAN / 'check-fold.py')
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)
REF = 'refs/heads/ci/pr-preparation-20261209-r2'


def table():
    value = f.load(PLAN / 'independent-commits.json')
    f.require(value['base'] == 'eb89ae3b23b2abaf8480e496fdd5d51f0651d330', 'Unexpected base')
    rows = value['commits']
    initial = value['initial']
    f.require(initial['label'] == 'image' and initial['parent'] == value['base'],
              'Image must be a standalone first candidate')
    f.require([r['label'] for r in rows] == ['legacy'] * 6 + ['reachability'],
              'Expected six legacy commits and one reachability commit')
    f.require(len({r['commit'] for r in [initial, *rows]}) == 8, 'Duplicate source')
    parent = value['base']
    for row in rows:
        f.require(row['parent'] == parent, 'Invalid combined parent chain')
        parent = row['commit']
    for row in [initial, *rows]:
        f.require(all(len(row[k]) == 40 for k in ('commit', 'tree', 'parent')), 'Invalid source identity')
    f.require(f.digest(PLAN / 'pins.json') == value['original_pins_sha256'], 'Unexpected pins')
    pins = f.load(PLAN / 'pins.json')['jc2']
    f.require(pins['commit'] == initial['commit'] and pins['tree'] == initial['tree'], 'Wrong initial pin')
    return value


def preflight_history(source, value):
    """Resolve all exact parents before provisioning or compiling the first source."""
    initial = value['initial']
    f.require(f.git(source, 'rev-parse', 'HEAD') == initial['commit'], 'Wrong initial HEAD')
    rows = [initial, *value['commits']]
    S.run(['git', '-C', str(source), 'fetch', '--no-tags', '--depth=2', 'origin',
           *[r['commit'] for r in rows]], check=True)
    for row in rows:
        commit = row['commit']
        f.require(f.git(source, 'rev-parse', commit + '^{tree}') == row['tree'],
                  'Preflight tree mismatch: ' + commit)
        f.require(f.git(source, 'rev-parse', commit + '^') == row['parent'],
                  'Preflight parent mismatch: ' + commit)
    f.require(f.git(source, 'rev-parse', 'HEAD') == initial['commit'], 'Preflight changed HEAD')
    return {'head': initial['commit'], 'parents': rows,
            'initial_parent': f.git(source, 'rev-parse', 'HEAD^')}

f.table = table
f.REF = REF


def executable(metadata, target):
    found = []
    for line in Path(metadata).read_text().splitlines():
        row = json.loads(line)
        if row.get('reason') == 'compiler-artifact' and row['target']['name'] == target and row.get('executable'):
            found.append(row['executable'])
    f.require(len(found) == 1, 'Expected exactly one test binary for ' + target)
    return found[0]


def selected_names(listing, suffixes):
    available = [l.removesuffix(': test') for l in listing.splitlines() if l.endswith(': test')]
    names = []
    for suffix in suffixes:
        matches = [n for n in available if n == suffix or n.endswith('::' + suffix)]
        f.require(len(matches) == 1, 'Missing/ambiguous test: ' + suffix)
        names.extend(matches)
    f.require(len(set(names)) == len(suffixes), 'Duplicate selected tests')
    return names


def focused(binary, suffixes, out):
    out.mkdir(exist_ok=False)
    listing = S.check_output([binary, '--list'], text=True, timeout=60)
    (out / 'TESTS.txt').write_text(listing)
    names = selected_names(listing, suffixes)
    results = []
    for i, name in enumerate(names):
        row = f.command([binary, name, '--exact', '--nocapture', '--test-threads=1'], out, str(i), cwd=Path('/src'))
        text = (out / (str(i) + '.stdout')).read_text()
        row.update(name=name, executed_one='1 passed; 0 failed;' in text)
        results.append(row)
    receipt = {'tests': results, 'passed': all(r['returncode'] == 0 and r['executed_one'] for r in results)}
    f.write(out / 'RESULT.json', receipt)
    return receipt


IMAGE_TESTS = [
    'image_wrapper_preserves_fp_modes_and_descriptor_operands',
    'image_wrapper_rejects_arithmetic_control_flow_and_non_image_calls',
]
PARSER_TESTS = [
    'target_keeps_double_instructions_and_eight_byte_storage',
    'cvt_keeps_double_precision_rounding_modes',
    'legacy_texture_declaration_and_signed_selection',
    'legacy_typed_globals32', 'legacy_sreg16_reads',
    'legacy_tex2d_coordinates_ignore_padding',
    'legacy_tex2d_coordinates_reject_other_pack_widths',
    'legacy_tex1d_coordinates_ignore_padding',
    'legacy_tex1d_coordinates_reject_other_pack_widths',
]
PTX_TESTS = [
    'windows_only_golden_lines',
    'legacy_f64_cvt_llvm', 'legacy_slct_llvm', 'legacy_slct_scalar_types',
    'legacy_typed_globals_llvm', 'legacy_typed_globals32_metadata',
    'legacy_global_size_overflow32', 'legacy_global_initializers32', 'legacy_sreg16_llvm',
    'legacy_sreg16_32_truncates_helpers', 'ordinary_mov_u16_rejects_u32_register',
    'legacy_tex2d_coords_v4_llvm', 'legacy_tex2d_coords_v4_32_llvm',
    'legacy_tex1d_coords_v4_llvm', 'legacy_tex1d_coords_v4_32_llvm',
    'kernel_rooted_calls', 'unreachable_call_does_not_keep_callee',
    'reachable_declarations_keep_source_order',
    'test::_Z9vectorAddPKfS0_Pfi_ptx',
    'test::vectorAdd_kernel64_ptx', 'test::vectorAdd_11_ptx',
]


def build_and_focus(row, packages, suites, out, *, format_image=False):
    source = Path('/src')
    value = table()
    proof = f.source_proof(source, row, value)
    out.mkdir(exist_ok=False)
    result = {'source': proof, 'tests': {}, 'format': [], 'passed': False,
              'no_gpu_tests_run': True, 'not_capsule_qualification': True}
    try:
        argv = ['cargo', '+1.99.0', 'test', '--locked', '--offline', '--lib',
                '--no-run', '--message-format=json', '-j', '3', *packages]
        result['build'] = f.command(argv, out, 'build', cwd=source)
        f.require(result['build']['returncode'] == 0, 'Test build failed')
        for target, names in suites.items():
            try:
                result['tests'][target] = focused(executable(out / 'build.stdout', target),
                                                   names, out / target)
            except Exception as error:
                result['tests'][target] = {'passed': False, 'error': str(error)}
        if format_image:
            version = f.command(['rustfmt', '+1.99.0', '--version'], out, 'rustfmt-version', cwd=source)
            f.require(version['returncode'] == 0 and
                      (out / 'rustfmt-version.stdout').read_text().startswith('rustfmt 1.10.0-stable'),
                      'Unexpected pinned formatter')
            f.check_format(source, row, out, result['format'])
        result['passed'] = all(r['passed'] for r in result['tests'].values())
    except Exception as error:
        result['error'] = str(error)
    finally:
        f.require(proof == f.source_proof(source, row, value), 'Source changed')
        f.write(out / 'RESULT.json', result)
    return result


def initial():
    value = table()
    # A compiler/test failure is evidence, not a reason to skip independent JC2.
    # A source identity error still fails closed.
    build_and_focus(value['initial'], ['-p', 'llvm_zluda'],
                    {'llvm_zluda': IMAGE_TESTS}, Path('/out/diagnostics/image'), format_image=True)


def combined():
    value = table()
    build_and_focus(value['commits'][-1],
                    ['-p', 'ptx_parser', '-p', 'ptx', '-p', 'zluda', '--features', 'ptx/ci_build'],
                    {'ptx_parser': PARSER_TESTS, 'ptx': PTX_TESTS}, Path('/out/diagnostics/jc2-combined'))


def compare_cpu(directory, value):
    arms = {}
    outputs = {}
    for arm, commit in [('baseline', value['base']), ('candidate', value['commits'][-1]['commit'])]:
        path = directory / arm
        receipt = f.load(path / 'RESULT.json')
        f.require(receipt['source'] == commit, 'Wrong full CPU source: ' + arm)
        arms[arm] = receipt['tests']
        f.require(set(arms[arm]) == {'ptx_parser', 'ptx'}, 'Incomplete CPU targets')
        outputs[arm] = {file.name: f.digest(file) for file in (path / 'actual-llvm').glob('*.ll')}
    regressions = {}
    for target, baseline in arms['baseline'].items():
        candidate = arms['candidate'][target]
        regressions[target] = sorted(
            {name for name, status in candidate.items() if status != 'ok' and baseline.get(name) != status}
            | (baseline.keys() - candidate.keys())
        )
    f.require(all(outputs['baseline'].get(name) == digest for name, digest in outputs['candidate'].items()),
              'Candidate emitted a different failure IR dump')
    return regressions


def run():
    f.require(os.environ['GITHUB_REF'] == REF, 'Wrong ref')
    value = table()
    workspace = Path(os.environ['GITHUB_WORKSPACE'])
    source = workspace / 'source'
    work = Path(os.environ['RUNNER_TEMP']) / 'p400-jc2'
    dist = workspace / 'dist/jc2'
    output = dist / 'diagnostics/fold-check'
    output.mkdir(exist_ok=False)
    first = f.load(dist / 'diagnostics/image/RESULT.json')
    preflight = f.load(dist / 'diagnostics/HISTORY-PREFLIGHT.json')
    f.require(preflight == {'head': value['initial']['commit'],
                            'parents': [value['initial'], *value['commits']],
                            'initial_parent': value['base']}, 'Missing or different history preflight')
    f.require(first['source']['commit'] == value['initial']['commit'] and
              first['source']['tree'] == value['initial']['tree'], 'Wrong initial test source')
    f.require(not (dist / 'compiler-cache/IDENTITY.json').exists(), 'Foreign-ref cache must remain disabled')
    image = 'p400-jc2:' + os.environ['GITHUB_RUN_ID'] + '-' + os.environ['GITHUB_RUN_ATTEMPT']
    args = ['docker', 'run', '--rm', '--platform', 'linux/amd64', '--cpus=3', '--memory=10g', '--memory-swap=10g',
            '-v', str(source) + ':/src:ro', '-v', str(PLAN) + ':/plan:ro',
            '-v', str(work / 'tools') + ':/tools', '-v', str(work / 'target') + ':/target', '-v', str(dist) + ':/out', '-w', '/src']
    env = {'PATH': '/tools/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'RUSTUP_HOME': '/tools/rustup', 'CARGO_HOME': '/tools/cargo', 'CARGO_TARGET_DIR': '/target',
           'CARGO_INCREMENTAL': '0', 'CARGO_BUILD_JOBS': '3', 'CMAKE_BUILD_PARALLEL_LEVEL': '3', 'LD_LIBRARY_PATH': '/opt/rocm/lib'}
    for i, path in enumerate(('/src', '/src/ext/llvm-project', '/src/ext/HiGHS')):
        env['GIT_CONFIG_KEY_' + str(i)] = 'safe.directory'; env['GIT_CONFIG_VALUE_' + str(i)] = path
    env['GIT_CONFIG_COUNT'] = '3'
    for key, val in env.items(): args.extend(['-e', key + '=' + val])
    # All history was fetched and verified before the image build. No late fetch.
    f.source_proof(source, value['initial'], value)
    results = []
    final = {'passed': False, 'status': 'NOT_RUN'}
    try:
        for i, row in enumerate(value['commits']):
            S.run(['git', '-C', str(source), '-c', 'core.hooksPath=/dev/null', 'checkout', '--detach', row['commit']], check=True)
            f.source_proof(source, row, value)
            rc = S.run(args + ['--network', 'none', image, 'python3', '/plan/check-independent.py', 'inside', '--index', str(i)]).returncode
            receipt = output / str(i) / 'RESULT.json'
            result = f.load(receipt) if receipt.exists() else {'status': 'MISSING_RECEIPT'}
            results.append({'commit': row['commit'], 'label': row['label'], 'returncode': rc,
                            'status': result['status'], 'passed': rc == 0 and result['status'] == 'PASS_COMPILE_AND_NO_NEW_FORMATTING'})
        rc = S.run(args + ['--network', 'none', image, 'python3', '/plan/check-independent.py', 'combined']).returncode
        receipt = dist / 'diagnostics/jc2-combined/RESULT.json'
        final = f.load(receipt) if receipt.exists() else {'passed': False, 'status': 'MISSING_RECEIPT'}
        final['passed'] = rc == 0 and final['passed']
        final['full_cpu_completed'] = False
        for arm, commit in [('candidate', value['commits'][-1]['commit']), ('baseline', value['base'])]:
            S.run(['git', '-C', str(source), '-c', 'core.hooksPath=/dev/null', 'checkout', '--detach', commit], check=True)
            S.run(args + ['--network', 'none', image, 'python3', '/plan/full-cpu.py', arm], check=True)
        regressions = compare_cpu(dist / 'diagnostics/full-cpu', value)
        f.write(output / 'COMPARISON.json', regressions)
        final['full_cpu_completed'] = True
        final['full_cpu_regressions'] = regressions
        final['passed'] = final['passed'] and not any(regressions.values())
    finally:
        S.run(['git', '-C', str(source), '-c', 'core.hooksPath=/dev/null', 'checkout', '--detach', value['initial']['commit']], check=True)
        f.source_proof(source, value['initial'], value)
        passed = len(results) == 7 and all(r['passed'] for r in results) and first['passed'] and final['passed'] and final.get('full_cpu_completed', False)
        f.write(output / 'RESULT.json', {'passed': passed, 'commits': results, 'image': first, 'combined': final,
                                        'no_capsule_built_or_admitted': True, 'no_gpu_tests_run': True})
    f.require(passed, 'Independent validation failed; inspect individual receipts')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['preflight', 'initial', 'run', 'inside', 'combined', 'compare']); p.add_argument('--index', type=int)
    p.add_argument('--source', type=Path); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.mode == 'preflight':
        f.require(a.source is not None and a.output is not None, 'Preflight paths required')
        f.write(a.output, preflight_history(a.source, table()))
    elif a.mode == 'compare':
        f.require(a.source is not None and a.output is not None, 'Comparison paths required')
        regressions = compare_cpu(a.source, table())
        f.write(a.output, regressions)
        f.require(not any(regressions.values()), 'Full CPU regressions')
    elif a.mode == 'initial': initial()
    elif a.mode == 'combined': combined()
    elif a.mode == 'run': run()
    else:
        f.require(a.index is not None and 0 <= a.index < len(table()['commits']), 'Bad index')
        f.inside(a.index)
