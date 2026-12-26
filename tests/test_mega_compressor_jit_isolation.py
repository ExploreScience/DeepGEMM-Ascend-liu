"""Check the recursive JIT inputs without requiring torch or an NPU."""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'include' / 'deep_gemm'
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)


def dependencies(entry):
    pending = [ROOT / entry]
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        for include in INCLUDE.findall(path.read_text(encoding='utf-8')):
            if include.startswith('deep_gemm/'):
                pending.append(ROOT.parent / include)
            elif (path.parent / include).is_file():
                pending.append(path.parent / include)
    return {p.relative_to(ROOT).as_posix() for p in seen}


class CompressorJitIsolation(unittest.TestCase):
    def test_fixed_index_dependencies(self):
        for name in ("decode_c1", "prefill_c1", "prefill_c2"):
            with self.subTest(name=name):
                deps = dependencies(f"mega_full_index_{name}.hpp")
                self.assertIn("mega_full_index_paged.hpp", deps)
                self.assertNotIn("mega_full_index_decode_c2.hpp", deps)
                self.assertNotIn("mega_compressor_decode_c2.hpp", deps)
                expected = "mega_compressor_prefill_c2.hpp" if name.endswith("c2") else "mega_compressor.hpp"
                self.assertIn(expected, deps)
                self.assertEqual("mega_compressor_prefill_c2.hpp" in deps, name.endswith("c2"))

    def test_full_index_decode_c2_dependencies(self):
        entry = 'mega_full_index_decode_c2.hpp'
        fused = dependencies(entry)
        self.assertTrue({
            'mega_compressor_project_b16.hpp', 'simd/mega_compressor_decode_b16.hpp',
            'index_prolog_mqa.hpp', 'mqa_logits.hpp',
        } <= fused)
        self.assertNotIn('mega_compressor_prefill.hpp', fused)
        for original in ('mega_compressor_prefill_c2.hpp', 'mega_compressor_decode_c2.hpp',
                         'index_prolog_paged_mqa_logits_topk.hpp'):
            self.assertNotIn(entry, dependencies(original))

    def test_c2_private_headers_are_disjoint(self):
        prefill = dependencies('mega_compressor_prefill_c2.hpp')
        decode = dependencies('mega_compressor_decode_c2.hpp')
        single = dependencies('mega_compressor_decode_b96.hpp')
        self.assertIn('simd/mega_compressor_decode_b16.hpp', decode)
        self.assertIn('simd/mega_compressor_group_decode.hpp', single)
        self.assertIn('mega_compressor_prefill.hpp', prefill)
        # Any new shared compressor dependency must be reviewed as common code.
        shared = {p for p in prefill & (decode | single) if 'mega_compressor' in p}
        self.assertEqual(shared, {
            'layout/mega_compressor.hpp',
            'mega_compressor_common.hpp',
            'simd/mega_compressor.hpp',
        })
        for path in prefill:
            self.assertNotIn('decode', path)
        for path in decode | single:
            self.assertNotIn('prefill', path)


if __name__ == '__main__':
    unittest.main()
