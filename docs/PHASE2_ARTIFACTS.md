# Phase 2 artifact register (Sessions 7–12)

Each session artifact follows the course requirement: input fixture, code or guided trace, expected versus observed result, and individual explanation.

| Session | Artifact | Main evidence |
|---|---|---|
| L7/T7 | `L07_T07.md` | Randomized Fenwick/lazy-tree oracle tests; timing comparison |
| L8/T8 | `L08_T08.md` | V0/V1/V2 consistency; full-copy/path-copy/fat-node comparison |
| L9/T9 | `L09_T09.md` | Suffix array, LCP, DC3 guided trace, document-boundary tests |
| L10/T10 | `L10_T10.md` | Suffix automaton transitions, suffix links, clone trace |
| L11/T11 | `L11_T11.md` | HLD path sums; link/cut; cycle rejection |
| L12/T12 | `L12_T12.md` | Mo query answers and pointer movements; sorted-block trace |

## Reproducibility commands

```powershell
python -m unittest discover -s tests -v
python -m py_compile app.py phase2_algorithms.py phase2_storage.py
streamlit run app.py
```

Benchmark timings are local measurements. Record machine, Python version, data size, query count, seed and correctness result before making performance claims.
