# Tests (synthetic, code paths only)

```bash
python tests/run_tests.py
```

`make_synthetic.py` draws test inputs whose correct answer is known by construction: pages photographed at an angle,
coins of known value on A4, a 70 mm "fruit", filled bubble sheets, a basketball court, an exposure bracket, and an ArUco
marker video. `run_tests.py` runs each project's main script on them and checks the answer.

Last run: **8/8 passed** (projects 1, 4, 5, 6, 8, 10, 11, 12). Projects 2, 14 and 18 use public datasets and a GPU and are
tested by running their Colab notebooks.

These synthetic images are **never** used for any reported result: every number in the project READMEs comes from my own
photos and videos or from the public datasets named there.
