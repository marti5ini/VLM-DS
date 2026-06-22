# V-Linear Models

This repository packages the code needed to reproduce the quantitative experiments from the paper *When Nothing Matters: Extending Linear Models to Improve Interpretability and Faithfulness*.

## Repository layout

```text
.
├── Makefile
├── Readme.md
├── requirements.txt
├── utils.py
├── vlinear_models.py
├── datasets/
│   ├── openml/
│   │   ├── build_openml_manifests.py
│   │   └── manifests/
│   └── synthetic/
│       ├── generate_synthetic_datasets.py
│       ├── benchmark/
│       └── absence_ratio_sweep/
├── experiments/
│   ├── exp_utils.py
│   ├── predictive_performance.py
│   ├── run_openml_predictive_benchmarks.py
│   ├── run_synthetic_predictive_benchmarks.py
│   ├── openml_attribution_alignment.py
│   ├── openml_faithfulness.py
│   └── synthetic_attribution_alignment.py
├── create_tables/
│   ├── latex_utils.py
│   ├── openml_dataset_summary.py
│   ├── table_performance.py
│   ├── performance_equivalence_tests.py
│   ├── performance_equivalence_table.py
│   ├── runtime_equivalence_tests.py
│   ├── faithfulness_auc_significance.py
│   └── table_faithfulness.py
├── create_figures/
│   ├── openml_runtime_boxplots.py
│   ├── openml_attribution_alignment_boxplots.py
│   ├── faithfulness_curves.py
│   ├── synthetic_explanation_boxplots.py
│   ├── synthetic_explanation_sweep.py
│   ├── synthetic_pi_sweep.py
│   ├── synthetic_absence_sweep.py
│   ├── synthetic_absratio_regime_sweep.py
│   └── synthetic_absratio_delta_regime.py
└── results/
    ├── openml/
    │   ├── manifests/
    │   ├── performance/
    │   ├── runtime/
    │   ├── attribution_alignment/
    │   └── faithfulness/
    ├── synthetic/
    │   ├── performance/
    │   ├── attribution_alignment/
    │   └── absence_ratio_sweep/
    ├── tables/
    └── figures/
```

## Content

The packaged workflow covers the experimental blocks explicitly discussed in the paper:

- OpenML benchmark selection and dataset summaries
- predictive performance on real datasets
- runtime comparison and runtime equivalence analysis
- attribution agreement on real datasets
- faithfulness curves for classification
- synthetic dataset generation
- synthetic predictive performance benchmarks
- synthetic attribution-alignment sweeps

## Setup

```bash
make setup
```

## Main experiment workflow

### OpenML

Build the manifests:

```bash
make openml-manifests
```

Run predictive benchmarks:

```bash
make openml-performance
```

Run runtime equivalence analysis:

```bash
make openml-runtime-equivalence
```

Run attribution alignment:

```bash
make openml-attribution-alignment
```

Run faithfulness on classification datasets:

```bash
make openml-faithfulness
make openml-faithfulness-significance
```

### Synthetic benchmarks

Generate the benchmark datasets:

```bash
make synthetic-generate-benchmark-datasets
```

Run predictive performance on the generated synthetic datasets:

```bash
make synthetic-performance
```

Generate absence-ratio sweep datasets and run attribution alignment:

```bash
make synthetic-generate-absence-sweep-datasets
make synthetic-attribution-alignment-sweep
```

## Tables

```bash
make tables-openml-summary
make tables-performance
make tables-performance-equivalence
make tables-runtime-equivalence
```

## Figures

```bash
make figures-openml-runtime
make figures-openml-attribution-alignment
make figures-openml-faithfulness
```

The synthetic figure scripts are packaged in `create_figures/` and are ready to be used on the sweep outputs stored under `results/synthetic/absence_ratio_sweep/`.

## Sanity check

```bash
make check
```
