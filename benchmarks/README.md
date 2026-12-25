# Benchmarks

These run with [asv](https://asv.readthedocs.io), which `pip install asv` installs. CI does
not run them. From the root of the repository:

```bash
asv machine --yes                       # Once, to record what machine this is
asv continuous main HEAD                # Compare a branch with main
asv run --bench scalar_access           # Run the benchmarks that match a regex
asv publish && asv preview              # Show the results as a web page
asv run --quick --python=same           # Run each one once in this environment, as a check
```

- `asv.conf.json` pins the version of `python-suitesparse-graphblas`, so that two commits
  are compared with the same C library. To compare versions of the library, list both there.
  Its name there includes the channel, because asv 0.6.5 takes any package whose name starts
  with `python-` to be Python itself.
- GraphBLAS uses one thread (`OMP_NUM_THREADS`), because times vary less.
- Data is made in `setup`, which is not timed, from a fixed seed.
