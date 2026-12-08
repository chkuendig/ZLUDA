import importlib.util
import subprocess
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('independent', Path(__file__).with_name('check-independent.py'))
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class FailClosedSelection(unittest.TestCase):
    def test_only_exact_suffixes_are_selected(self):
        self.assertEqual(m.selected_names('a::foo: test\na::foo_cuda: test\n1 test\n', ['foo']), ['a::foo'])

    def test_missing_case_is_not_a_successful_zero_test_run(self):
        with self.assertRaises(RuntimeError):
            m.selected_names('a::other: test\n', ['foo'])

    def test_ambiguous_case_refuses(self):
        with self.assertRaises(RuntimeError):
            m.selected_names('a::foo: test\nb::foo: test\n', ['foo'])

    def test_missing_or_duplicate_build_artifacts_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'build.json'
            p.write_text('{"reason":"compiler-artifact","target":{"name":"other"},"executable":"/tmp/a"}\n')
            with self.assertRaises(RuntimeError): m.executable(p, 'ptx')
            line = '{"reason":"compiler-artifact","target":{"name":"ptx"},"executable":"/tmp/a"}\n'
            p.write_text(line + line)
            with self.assertRaises(RuntimeError): m.executable(p, 'ptx')



class ShallowPreflight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        remote = root / 'remote'
        subprocess.run(['git', 'init', '-q', '-b', 'master', str(remote)], check=True)
        self.git(remote, 'config', 'user.name', 'Fixture')
        self.git(remote, 'config', 'user.email', 'fixture@example.test')
        self.git(remote, 'commit', '-q', '--allow-empty', '-m', 'base')
        base = self.git(remote, 'rev-parse', 'HEAD')
        self.git(remote, 'switch', '-q', '-c', 'image')
        self.git(remote, 'commit', '-q', '--allow-empty', '-m', 'image')
        def row():
            return dict(commit=self.git(remote, 'rev-parse', 'HEAD'),
                        tree=self.git(remote, 'rev-parse', 'HEAD^{tree}'),
                        parent=self.git(remote, 'rev-parse', 'HEAD^'))
        initial = row()
        self.git(remote, 'switch', '-q', '-c', 'combined', base)
        commits = []
        for i in range(7):
            self.git(remote, 'commit', '-q', '--allow-empty', '-m', str(i))
            commits.append(row())
        self.source = root / 'source'
        subprocess.run(['git', 'clone', '-q', '--depth=1', '--branch=image',
                        remote.as_uri(), str(self.source)], check=True)
        self.value = {'initial': initial, 'commits': commits, 'base': base}

    @staticmethod
    def git(root, *args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()

    def test_depth_one_checkout_resolves_all_parents_before_build(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.git(self.source, 'rev-parse', 'HEAD^')
        result = m.preflight_history(self.source, self.value)
        self.assertEqual(result['initial_parent'], self.value['base'])
        self.assertEqual(self.git(self.source, 'rev-parse', 'HEAD'), self.value['initial']['commit'])
        self.assertEqual(len(result['parents']), 8)
        for expected in result['parents']:
            self.assertEqual(self.git(self.source, 'rev-parse', expected['commit']+'^'), expected['parent'])

    def test_wrong_parent_fails_before_build(self):
        self.value['commits'][2]['parent'] = self.value['base']
        with self.assertRaisesRegex(RuntimeError, 'Preflight parent mismatch'):
            m.preflight_history(self.source, self.value)

    def test_wrong_tree_fails_before_build(self):
        self.value['initial']['tree'] = self.value['base']
        with self.assertRaisesRegex(RuntimeError, 'Preflight tree mismatch'):
            m.preflight_history(self.source, self.value)

    def test_wrong_head_fails_before_fetch(self):
        self.value['initial']['commit'] = self.value['base']
        with self.assertRaisesRegex(RuntimeError, 'Wrong initial HEAD'):
            m.preflight_history(self.source, self.value)

    def test_plan_binds_two_independent_candidates(self):
        value = m.table()
        self.assertEqual(value['initial']['parent'], value['base'])
        self.assertEqual(value['commits'][0]['parent'], value['base'])
        self.assertEqual(len(value['commits']), 7)
        self.assertEqual(len(m.IMAGE_TESTS), 2)
        self.assertEqual(len(m.PARSER_TESTS), 9)
        self.assertEqual(len(m.PTX_TESTS), 20)
        self.assertTrue(all(not x.endswith(('_cuda','_amdgpu','_amdgpu32'))
                            for x in m.IMAGE_TESTS + m.PARSER_TESTS + m.PTX_TESTS))

if __name__ == '__main__': unittest.main()
