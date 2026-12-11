import unittest,tempfile,hashlib
from pathlib import Path
from common import *
from compare import compare,elf_sections

PLAN=Path(__file__).resolve().parent
class Plan(unittest.TestCase):
    def test_exact_inputs_and_pin_groups(self):
        p=verify_plan(PLAN);r=p['rows']
        self.assertEqual(list(r), ['710'])
        row = r['710']
        self.assertEqual(row['commit'], 'efcbf322c43e1b00a8b4ddebfc33408cae49001a')
        self.assertEqual(row['source_tree'], '1821eefacb86270dd72c29196a1aac43a8eb38f9')
        self.assertEqual(row['source_tree'], row['test_tree'])
        self.assertEqual(row['overlay'], 'none')
        self.assertEqual(row['objects']['ext/llvm-project'], 'ca1f2d04a41ceab20cc9e0bb8214b3e6be873a0b')
        self.assertEqual(len(p['selected_710']['ptx']),4)
        self.assertEqual(len(p['selected_710']['nvcuda']),6)
        self.assertEqual(len({x['path'] for x in p['fixtures']}),len(p['fixtures']))
        self.assertTrue(all(x['path'].startswith(('ptx/src/test/spirv_run/','zluda/src/impl/test_ptx/')) for x in p['fixtures']))

class RawComparison(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.a,self.b=self.root/'a',self.root/'b'
        self.out=self.root/'RESULT.json'
    def arm(self,folder,data,passed=True):
        out=folder/'zoc-outputs/00';out.mkdir(parents=True)
        path=out/'sample.opt.ll';path.write_text(data)
        row=dict(input={'path':'public.ptx'},case='00',passed=passed,files={path.name:{'sha256':sha(path)}})
        write(out.parent/'RESULT.json',dict(cases=[row],arch='gfx1030',binary_sha256='f'*64))
    def test_exact(self):
        self.arm(self.a,'same\n');self.arm(self.b,'same\n')
        self.assertTrue(compare(self.a,self.b,self.out)['passed'])
    def test_difference_retained(self):
        self.arm(self.a,'old\n');self.arm(self.b,'new\n')
        result=compare(self.a,self.b,self.out)
        self.assertFalse(result['passed'])
        self.assertTrue((self.root/'00-sample.opt.ll.diff').exists())
    def test_equal_failure_not_pass(self):
        self.arm(self.a,'same\n',False);self.arm(self.b,'same\n',False)
        self.assertFalse(compare(self.a,self.b,self.out)['passed'])
    def test_missing_not_pass(self):
        self.arm(self.a,'same\n')
        self.assertFalse(compare(self.a,self.b,self.out)['passed'])
    def test_manifest_changed_bytes_fail_closed(self):
        self.arm(self.a,'same\n');self.arm(self.b,'same\n')
        (self.b/'zoc-outputs/00/sample.opt.ll').write_text('changed')
        with self.assertRaises(AssertionError):compare(self.a,self.b,self.out)
    def test_elf_sections(self):
        rows=elf_sections('/bin/true')
        self.assertTrue(any(v['name']=='.text' and v['sha256'] for v in rows.values()))

if __name__=='__main__':unittest.main()
