import unittest,tempfile,hashlib
from pathlib import Path
from common import *
from compare import compare,elf_sections

PLAN=Path(__file__).resolve().parent
class Plan(unittest.TestCase):
    def test_exact_inputs_and_pin_groups(self):
        p=verify_plan(PLAN);r=p['rows']
        self.assertEqual(r['minimized']['source_tree'],'45c74e222cef5f62106fd9bd97aa0d7fc92fba0b')
        self.assertEqual(r['minimized']['test_tree'],'5233c158271506463130cd9f6c0e5fc8eac105f2')
        self.assertEqual(r['min-probe']['test_tree'],'d977a596deb0348fcf5c075d63400f784fc56c8d')
        self.assertEqual(r['master-probe']['test_tree'],'151c3fec8bc148855e5cb02173964988b04ee88e')
        self.assertEqual(r['control']['objects'],r['minimized']['objects'])
        self.assertNotEqual(r['control']['objects']['ext/llvm-project'],r['master-probe']['objects']['ext/llvm-project'])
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
