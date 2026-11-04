"""Manual task priorities apply identically to both generated pages and languages."""
import json
from pathlib import Path
import re
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import support_matrix as matrix


def pages(en):
    results=json.loads((ROOT/'support/results.json').read_text())
    return matrix.render(matrix.verify_sources(),results,en)


@pytest.mark.parametrize('en',[False,True])
def test_manual_priority_order_on_both_pages(en,monkeypatch):
    names=json.loads((ROOT/'support/tasks.json').read_text())
    def check(expected):
        support,validation=pages(en)
        titles=['Unit tests' if en else '单测']+[v['en' if en else 'zh'] for v in expected.values()]
        rows=re.findall(r'^\| \[([^]]+)\]\(',support,re.M)
        assert rows==titles
        positions=[validation.index('## '+title+'\n') for title in titles]
        assert positions==sorted(positions)
        assert 'recommended implementation priority' in support if en else '按建议实施优先级排序' in support
        assert 'recommended implementation priority' in validation if en else '按建议实施优先级排序' in validation
        return support,validation
    original_pages=check(names)
    reversed_names=dict(reversed(list(names.items())))
    original=Path.read_text
    def reordered(path,*args,**kwargs):
        if path==ROOT/'support/tasks.json':
            return json.dumps(reversed_names,ensure_ascii=False)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',reordered)
    changed_pages=check(reversed_names)
    # Order can change without changing any support cell or validation anchor.
    assert sorted(line for line in original_pages[0].splitlines() if line.startswith('|'))==sorted(line for line in changed_pages[0].splitlines() if line.startswith('|'))
    assert sorted(re.findall(r'<a id="([^"]+)"',original_pages[1]))==sorted(re.findall(r'<a id="([^"]+)"',changed_pages[1]))


@pytest.mark.parametrize('en',[False,True])
def test_support_cpu_column_preserves_cpu_validation_records(en):
    support,validation=pages(en)
    assert '| CPU |' in support
    assert '| CPU |' in validation
    rows=[line for line in support.splitlines() if line.startswith('| [')]
    assert all(len(re.findall(r'validation(?:\.en)?\.md#',row))==4 for row in rows)
    assert all(len(set(re.findall(r'validation(?:\.en)?\.md#([^)]*)',row)))==1 for row in rows)
    assert '| CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |' in support


def test_common_workflows_precede_specialized_features():
    names=list(json.loads((ROOT/'support/tasks.json').read_text()))
    assert names[:2]==['examples/nlp_example.py','examples/cv_example.py']
    assert names.index('examples/by_feature/gradient_accumulation.py') < names.index('examples/fsdp2/fsdp2_fp8.py')
    assert names[-1]=='examples/by_feature/profiler.py'
