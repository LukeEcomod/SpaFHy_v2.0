# SpaFHy v2

*SpaFHy version for gridded simulation of forests and peatlands*

 - Canopy and bucket mostly as in SpaFHy v1
 - Option for 2D lateral groundwater flow and groundwater storage
 - Option for TOPMODEL as in SpaFHy v1

### Local setup and examples

From the repository root, create the Conda environment and make the checkout
importable:

```bash
conda env create -f environment.yml
conda activate spafhy
python -m pip install --no-deps --no-build-isolation -e .
```

If you already have a compatible environment, activate it and run only the
editable install command. Conda supplies the runtime and build dependencies;
pip registers the local checkout.

Use the same environment for the notebook kernel. In a root-level `.env`,
set `SPAFHY_FOLDER` to the absolute path of the repository root (not the
`spafhy/` package) so the example can find `testcase/`. For the Krycklan
example, also set `PROJECT_FOLDER` to the directory containing `krycklan/`.

- Import the model driver with `from spafhy.model_driver import driver`.
- See [the example notebook](examples/run_example.ipynb) and
  [the parallel Krycklan example](examples/run_example_parallel.ipynb).
- See [the Roihu guide](README_ROIHU.md) for batch workflows.

