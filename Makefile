PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

RESULTS_DIR := results

OPENML_RESULTS := $(RESULTS_DIR)/openml
OPENML_MANIFESTS := $(OPENML_RESULTS)/manifests
OPENML_PERFORMANCE := $(OPENML_RESULTS)/performance
OPENML_RUNTIME := $(OPENML_RESULTS)/runtime
OPENML_ATTR := $(OPENML_RESULTS)/attribution_alignment
OPENML_FAITH := $(OPENML_RESULTS)/faithfulness

SYNTH_DATA_DIR := datasets/synthetic
SYNTH_BENCHMARK_DATA := $(SYNTH_DATA_DIR)/benchmark
SYNTH_SWEEP_DATA := $(SYNTH_DATA_DIR)/absence_ratio_sweep
SYNTH_THRESHOLD_DATA := $(SYNTH_DATA_DIR)/threshold_rule

SYNTH_RESULTS := $(RESULTS_DIR)/synthetic
SYNTH_PERFORMANCE := $(SYNTH_RESULTS)/performance
SYNTH_ATTR := $(SYNTH_RESULTS)/attribution_alignment
SYNTH_SWEEP_RESULTS := $(SYNTH_RESULTS)/absence_ratio_sweep
SYNTH_THRESHOLD_RESULTS := $(SYNTH_RESULTS)/threshold_rule

TABLES_DIR := $(RESULTS_DIR)/tables
FIGURES_DIR := $(RESULTS_DIR)/figures
OPENML_FIGURES := $(FIGURES_DIR)/openml
SYNTH_FIGURES := $(FIGURES_DIR)/synthetic
SYNTH_THRESHOLD_FIGURES := $(SYNTH_FIGURES)/threshold_rule

P_LIST_SYNTH := 50,100,150
ABSENCE_RATIOS := 0.0 0.2 0.4 0.6 0.8 1.0
N_SYNTH_THRESHOLD := 50

.PHONY: \
	setup \
	check \
	clean \
	dirs \
	openml-manifests \
	openml-performance \
	openml-runtime-equivalence \
	openml-attribution-alignment \
	openml-faithfulness \
	openml-faithfulness-significance \
	synthetic-generate-benchmark-datasets \
	synthetic-performance \
	synthetic-generate-threshold-datasets \
	synthetic-threshold-performance \
	synthetic-generate-absence-sweep-datasets \
	synthetic-attribution-alignment-sweep \
	tables-openml-summary \
	tables-performance \
	tables-performance-equivalence \
	tables-runtime-equivalence \
	figures-openml-runtime \
	figures-openml-attribution-alignment \
	figures-openml-faithfulness \
	figures-synthetic-alignment \
	figures-synthetic-cd \
	figures-synthetic-threshold-cd \
	all

dirs:
	mkdir -p \
		$(OPENML_MANIFESTS) \
		$(OPENML_PERFORMANCE) \
		$(OPENML_RUNTIME) \
		$(OPENML_ATTR) \
		$(OPENML_FAITH)
	mkdir -p \
		$(SYNTH_BENCHMARK_DATA) \
		$(SYNTH_SWEEP_DATA) \
		$(SYNTH_THRESHOLD_DATA) \
		$(SYNTH_PERFORMANCE) \
		$(SYNTH_ATTR) \
		$(SYNTH_SWEEP_RESULTS) \
		$(SYNTH_THRESHOLD_RESULTS)
	mkdir -p \
		$(TABLES_DIR) \
		$(OPENML_FIGURES) \
		$(SYNTH_FIGURES) \
		$(SYNTH_THRESHOLD_FIGURES)

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

check:
	$(PY) -m py_compile $$(find . -name '*.py' -print)

clean:
	rm -rf $(RESULTS_DIR)

# ---------------------- OPENML ----------------------

openml-manifests: dirs
	$(PY) -m datasets.openml.build_openml_manifests \
		--suite 99 \
		--task-kind classification \
		--target-tasks 25 \
		--max-tasks-scan 2000 \
		--use-full-filters \
		--out-manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--exclude-dataset-ids 554,4134 \
		--balance-categories
	$(PY) -m datasets.openml.build_openml_manifests \
		--suite 353 \
		--task-kind regression \
		--target-tasks 25 \
		--max-tasks-scan 4000 \
		--use-full-filters \
		--out-manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--balance-categories \
		--missing-frac-max 0.50 \
		--p-max 5000 \
		--n-min 100

openml-performance: dirs
	$(PY) -m experiments.run_openml_predictive_benchmarks \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--out-folds-csv $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--out-runtime-csv $(OPENML_RUNTIME)/openml_runtime_clf.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--resume \
		--verbose 1
	$(PY) -m experiments.run_openml_predictive_benchmarks \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--out-folds-csv $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--out-runtime-csv $(OPENML_RUNTIME)/openml_runtime_reg.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--resume \
		--verbose 1

openml-runtime-equivalence: dirs
	$(PY) -m create_tables.runtime_equivalence_tests \
		--clf-csv $(OPENML_RUNTIME)/openml_runtime_clf.csv \
		--reg-csv $(OPENML_RUNTIME)/openml_runtime_reg.csv \
		--out-csv $(TABLES_DIR)/openml_runtime_equivalence.csv

openml-attribution-alignment: dirs
	$(PY) -m experiments.openml_attribution_alignment \
		--task classification \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_clf.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_clf.csv \
		--eps-mode centrality_exp \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8
	$(PY) -m experiments.openml_attribution_alignment \
		--task regression \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_reg.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_reg.csv \
		--eps-mode centrality_exp \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8

openml-faithfulness: dirs
	$(PY) -m experiments.openml_faithfulness \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--out-curves-csv $(OPENML_FAITH)/faithfulness_curves_classification.csv \
		--out-auc-csv $(OPENML_FAITH)/faithfulness_auc_classification.csv \
		--seed 42 \
		--test-size 0.30 \
		--rf-n-estimators 200 \
		--shap-mode tree \
		--lime-num-samples 1000 \
		--local-vlm-num-samples 1000 \
		--local-ridge-alpha 1e-3 \
		--surrogate-num-queries 5000 \
		--surrogate-real-multiplier 1 \
		--rank-mode abs_desc

openml-faithfulness-significance: dirs
	$(PY) -m create_tables.faithfulness_auc_significance \
		--auc-csv $(OPENML_FAITH)/faithfulness_auc_classification.csv \
		--out-dir $(OPENML_FAITH)/significance \
		--delta 0.02

# ---------------------- OPENML ATTRIBUTION ALIGNMENT: ORACLE ROBUSTNESS ----------------------

openml-attribution-alignment-rf: dirs
	$(PY) -m experiments.openml_attribution_alignment \
		--task classification \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_clf_rf.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_clf_rf.csv \
		--oracle-model rf \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8
	$(PY) -m experiments.openml_attribution_alignment \
		--task regression \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_reg_rf.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_reg_rf.csv \
		--oracle-model rf \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8

openml-attribution-alignment-svm: dirs
	$(PY) -m experiments.openml_attribution_alignment \
		--task classification \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_clf_svm.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_clf_svm.csv \
		--oracle-model svm \
		--kernel-background-size 50 \
		--kernel-shap-nsamples 300 \
		--kernel-batch-size 10 \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8
	$(PY) -m experiments.openml_attribution_alignment \
		--task regression \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_reg_svm.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_reg_svm.csv \
		--oracle-model svm \
		--kernel-background-size 50 \
		--kernel-shap-nsamples 300 \
		--kernel-batch-size 10 \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8

openml-attribution-alignment-mlp: dirs
	$(PY) -m experiments.openml_attribution_alignment \
		--task classification \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_clf_mlp.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_clf_mlp.csv \
		--oracle-model mlp \
		--kernel-background-size 50 \
		--kernel-shap-nsamples 300 \
		--kernel-batch-size 10 \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8
	$(PY) -m experiments.openml_attribution_alignment \
		--task regression \
		--manifest $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--folds-csv $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--out-csv $(OPENML_ATTR)/openml_attribution_alignment_reg_mlp.csv \
		--out-runtime-csv $(OPENML_ATTR)/openml_attribution_alignment_runtime_reg_mlp.csv \
		--oracle-model mlp \
		--kernel-background-size 50 \
		--kernel-shap-nsamples 300 \
		--kernel-batch-size 10 \
		--eps-mode centrality_exp \
		--eps-list 1.0 \
		--tau 1.0 \
		--outer-folds 5 \
		--seed 0 \
		--rf-n-estimators 300 \
		--rf-max-depth 8

openml-attribution-alignment-oracles: \
	openml-attribution-alignment-rf \
	openml-attribution-alignment-svm \
	openml-attribution-alignment-mlp

figures-openml-attribution-alignment-rf: dirs
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_rf.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_rf.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_rf_spearman.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr spearman \
		--y-col pooled_corr \
		--oracle-model rf
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_rf.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_rf.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_rf_kendall.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr kendall \
		--y-col pooled_corr \
		--oracle-model rf

figures-openml-attribution-alignment-svm: dirs
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_svm.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_svm.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_svm_spearman.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr spearman \
		--y-col pooled_corr \
		--oracle-model svm
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_svm.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_svm.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_svm_kendall.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr kendall \
		--y-col pooled_corr \
		--oracle-model svm

figures-openml-attribution-alignment-mlp: dirs
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_mlp.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_mlp.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_mlp_spearman.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr spearman \
		--y-col pooled_corr \
		--oracle-model mlp
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf_mlp.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg_mlp.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_mlp_kendall.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr kendall \
		--y-col pooled_corr \
		--oracle-model mlp

figures-openml-attribution-alignment-oracles: \
	figures-openml-attribution-alignment-rf \
	figures-openml-attribution-alignment-svm \
	figures-openml-attribution-alignment-mlp

# ---------------------- SYNTHETIC ----------------------

synthetic-generate-benchmark-datasets: dirs
	$(PY) -m datasets.synthetic.generate_synthetic_datasets \
		--n_datasets 50 \
		--task regression \
		--samples 2500 \
		--p_list $(P_LIST_SYNTH) \
		--informative-frac 0.3 \
		--abs-ratio 0.03 \
		--both-ratio 0.06 \
		--pi0-A 0.08 \
		--pi0-B 0.08 \
		--pi0-C 0.08 \
		--pi0-dummy 0.08 \
		--absence-fn gaussian \
		--absence-width 2.2 \
		--absence-power 2.0 \
		--coef-scale 1.0 \
		--noise 0.55 \
		--test-size 0.3 \
		--seed 42 \
		--outdir $(SYNTH_BENCHMARK_DATA)/regression
	$(PY) -m datasets.synthetic.generate_synthetic_datasets \
		--n_datasets 50 \
		--task classification \
		--samples 2500 \
		--p_list $(P_LIST_SYNTH) \
		--informative-frac 0.3 \
		--abs-ratio 0.03 \
		--both-ratio 0.14 \
		--pi0-A 0.10 \
		--pi0-B 0.13 \
		--pi0-C 0.08 \
		--pi0-dummy 0.08 \
		--absence-fn gaussian \
		--absence-width 1.45 \
		--absence-power 2.0 \
		--coef-scale 1.0 \
		--temperature 1.25 \
		--flip-y 0.02 \
		--test-size 0.3 \
		--seed 42 \
		--outdir $(SYNTH_BENCHMARK_DATA)/classification

synthetic-performance: dirs
	$(PY) -m experiments.run_synthetic_predictive_benchmarks \
		--synthetic-dir $(SYNTH_BENCHMARK_DATA)/regression \
		--out-folds-csv $(SYNTH_PERFORMANCE)/synthetic_folds_regression.csv \
		--out-runtime-csv $(SYNTH_PERFORMANCE)/synthetic_runtime_regression.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--resume \
		--verbose 1
	$(PY) -m experiments.run_synthetic_predictive_benchmarks \
		--synthetic-dir $(SYNTH_BENCHMARK_DATA)/classification \
		--out-folds-csv $(SYNTH_PERFORMANCE)/synthetic_folds_classification.csv \
		--out-runtime-csv $(SYNTH_PERFORMANCE)/synthetic_runtime_classification.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--resume \
		--verbose 1

synthetic-generate-threshold-datasets: dirs
	$(PY) -m datasets.synthetic.generate_synthetic_datasets \
		--n_datasets $(N_SYNTH_THRESHOLD) \
		--task regression \
		--samples 2500 \
		--p_list $(P_LIST_SYNTH) \
		--informative-frac 0.3 \
		--abs-ratio 0.03 \
		--both-ratio 0.06 \
		--pi0-A 0.08 \
		--pi0-B 0.08 \
		--pi0-C 0.08 \
		--pi0-dummy 0.08 \
		--absence-fn indicator \
		--absence-width 0.25 \
		--absence-power 2.0 \
		--coef-scale 1.0 \
		--noise 0.55 \
		--test-size 0.3 \
		--seed 142 \
		--outdir $(SYNTH_THRESHOLD_DATA)/regression
	$(PY) -m datasets.synthetic.generate_synthetic_datasets \
		--n_datasets $(N_SYNTH_THRESHOLD) \
		--task classification \
		--samples 2500 \
		--p_list $(P_LIST_SYNTH) \
		--informative-frac 0.3 \
		--abs-ratio 0.03 \
		--both-ratio 0.14 \
		--pi0-A 0.10 \
		--pi0-B 0.13 \
		--pi0-C 0.08 \
		--pi0-dummy 0.08 \
		--absence-fn indicator \
		--absence-width 0.25 \
		--absence-power 2.0 \
		--coef-scale 1.0 \
		--temperature 1.25 \
		--flip-y 0.02 \
		--test-size 0.3 \
		--seed 142 \
		--outdir $(SYNTH_THRESHOLD_DATA)/classification

synthetic-threshold-performance: dirs
	$(PY) -m experiments.run_synthetic_predictive_benchmarks \
		--synthetic-dir $(SYNTH_THRESHOLD_DATA)/regression \
		--out-folds-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_folds_regression.csv \
		--out-runtime-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_runtime_regression.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--verbose 1
	$(PY) -m experiments.run_synthetic_predictive_benchmarks \
		--synthetic-dir $(SYNTH_THRESHOLD_DATA)/classification \
		--out-folds-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_folds_classification.csv \
		--out-runtime-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_runtime_classification.csv \
		--outer-folds 5 \
		--inner-folds 3 \
		--n-jobs 6 \
		--seed 0 \
		--verbose 1

synthetic-generate-absence-sweep-datasets: dirs
	for ratio in $(ABSENCE_RATIOS); do \
		outdir=$(SYNTH_SWEEP_DATA)/absence_$$ratio; \
		mkdir -p $$outdir; \
		$(PY) -m datasets.synthetic.generate_synthetic_datasets \
			--n_datasets 50 \
			--task regression \
			--samples 2500 \
			--p_list $(P_LIST_SYNTH) \
			--informative-frac 0.60 \
			--abs-ratio $$ratio \
			--both-ratio 0.00 \
			--pi0-A 0.40 \
			--pi0-B 0.28 \
			--pi0-C 0.05 \
			--pi0-dummy 0.05 \
			--absence-fn gaussian \
			--absence-width 1.60 \
			--absence-power 2.0 \
			--coef-scale 1.0 \
			--noise 0.30 \
			--test-size 0.3 \
			--seed 42 \
			--outdir $$outdir/regression; \
		$(PY) -m datasets.synthetic.generate_synthetic_datasets \
			--n_datasets 50 \
			--task classification \
			--samples 2500 \
			--p_list $(P_LIST_SYNTH) \
			--informative-frac 0.60 \
			--abs-ratio $$ratio \
			--both-ratio 0.00 \
			--pi0-A 0.35 \
			--pi0-B 0.25 \
			--pi0-C 0.05 \
			--pi0-dummy 0.05 \
			--absence-fn gaussian \
			--absence-width 1.25 \
			--absence-power 2.0 \
			--coef-scale 1.0 \
			--temperature 1.05 \
			--flip-y 0.01 \
			--test-size 0.3 \
			--seed 42 \
			--outdir $$outdir/classification; \
	done

synthetic-attribution-alignment-sweep: dirs
	for ratio in $(ABSENCE_RATIOS); do \
		data_root=$(SYNTH_SWEEP_DATA)/absence_$$ratio; \
		out_root=$(SYNTH_SWEEP_RESULTS)/absence_$$ratio; \
		mkdir -p $$out_root; \
		$(PY) -m experiments.run_synthetic_predictive_benchmarks \
			--synthetic-dir $$data_root/regression \
			--out-folds-csv $$out_root/synthetic_folds_regression.csv \
			--out-runtime-csv $$out_root/synthetic_runtime_regression.csv \
			--outer-folds 5 \
			--inner-folds 3 \
			--n-jobs 6 \
			--seed 0 \
			--resume \
			--verbose 1; \
		$(PY) -m experiments.run_synthetic_predictive_benchmarks \
			--synthetic-dir $$data_root/classification \
			--out-folds-csv $$out_root/synthetic_folds_classification.csv \
			--out-runtime-csv $$out_root/synthetic_runtime_classification.csv \
			--outer-folds 5 \
			--inner-folds 3 \
			--n-jobs 6 \
			--seed 0 \
			--resume \
			--verbose 1; \
		$(PY) -m experiments.synthetic_attribution_alignment \
			--synthetic-dir $$data_root/regression \
			--params-csv $$out_root/synthetic_folds_regression.csv \
			--out-summary-csv $$out_root/synthetic_explanation_alignment_regression.csv \
			--out-per-feature-csv $$out_root/synthetic_explanation_alignment_regression_per_feature.csv \
			--out-runtime-csv $$out_root/synthetic_explanation_alignment_regression_runtime.csv \
			--role-subset all \
			--alpha-list 0.10; \
		$(PY) -m experiments.synthetic_attribution_alignment \
			--synthetic-dir $$data_root/classification \
			--params-csv $$out_root/synthetic_folds_classification.csv \
			--out-summary-csv $$out_root/synthetic_explanation_alignment_classification.csv \
			--out-per-feature-csv $$out_root/synthetic_explanation_alignment_classification_per_feature.csv \
			--out-runtime-csv $$out_root/synthetic_explanation_alignment_classification_runtime.csv \
			--role-subset all \
			--alpha-list 0.10; \
	done

# ---------------------- TABLES ----------------------

tables-openml-summary: dirs
	$(PY) -m create_tables.openml_dataset_summary \
		--manifest-clf $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--manifest-reg $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--out-tex-clf $(TABLES_DIR)/openml_dataset_summary_clf.tex \
		--out-tex-reg $(TABLES_DIR)/openml_dataset_summary_reg.tex

tables-performance: dirs
	$(PY) -m create_tables.table_performance \
		--folds-clf $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--folds-reg $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--manifest-clf $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--manifest-reg $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--out-clf-tex $(TABLES_DIR)/openml_performance_delta_clf.tex \
		--out-reg-tex $(TABLES_DIR)/openml_performance_delta_reg.tex

tables-performance-all: dirs
	$(PY) -m create_tables.table_performance_all \
		--folds-clf $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--folds-reg $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--manifest-clf $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--manifest-reg $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--out-tex $(TABLES_DIR)/openml_performance_delta_all.tex \
		--digits 3 \
		--wtl-mode dash

tables-performance-equivalence: dirs
	$(PY) -m create_tables.performance_equivalence_tests \
		--folds-clf $(OPENML_PERFORMANCE)/openml_folds_clf.csv \
		--folds-reg $(OPENML_PERFORMANCE)/openml_folds_reg.csv \
		--manifest-clf $(OPENML_MANIFESTS)/openml_manifest_clf.csv \
		--manifest-reg $(OPENML_MANIFESTS)/openml_manifest_reg.csv \
		--out-csv $(TABLES_DIR)/openml_performance_equivalence_all.csv \
		--aggregation both --delta-accuracy 0.05 \
		--delta-f1 0.05 \
		--delta-r2 0.05 \
		--delta-nrmse 0.05
	$(PY) -m create_tables.performance_equivalence_table \
		--in-csv $(TABLES_DIR)/openml_performance_equivalence_all.csv \
		--out-clf-tex $(TABLES_DIR)/openml_performance_equivalence_clf_all.tex \
		--out-reg-tex $(TABLES_DIR)/openml_performance_equivalence_reg_all.tex

tables-runtime-equivalence: openml-runtime-equivalence

# ---------------------- FIGURES ----------------------

figures-openml-runtime: dirs
	$(PY) -m create_figures.openml_runtime_boxplots \
		--clf-csv $(OPENML_RUNTIME)/openml_runtime_clf.csv \
		--reg-csv $(OPENML_RUNTIME)/openml_runtime_reg.csv \
		--outdir $(OPENML_FIGURES)

figures-openml-attribution-alignment: dirs
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_spearman.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr spearman \
		--y-col pooled_corr
	$(PY) -m create_figures.openml_attribution_alignment_boxplots \
		--csv $(OPENML_ATTR)/openml_attribution_alignment_clf.csv \
		--csv2 $(OPENML_ATTR)/openml_attribution_alignment_reg.csv \
		--out $(OPENML_FIGURES)/openml_attribution_alignment_kendall.pdf \
		--eps 1.0 \
		--eps-mode centrality_exp \
		--corr kendall \
		--y-col pooled_corr

figures-openml-faithfulness: dirs
	$(PY) -m create_figures.faithfulness_curves \
		--curves-csv $(OPENML_FAITH)/faithfulness_curves_classification.csv \
		--out-dir $(OPENML_FIGURES) \
		--out-prefix faithfulness_classification \
		--task classification \
		--curve-scale raw \
		--auc-mode normalized

figures-synthetic-alignment: dirs
	$(PY) -m create_figures.synthetic_explanation_sweep \
		--in-csv $(SYNTH_SWEEP_RESULTS)/absence_0.0/synthetic_explanation_alignment_classification.csv \
		--out $(SYNTH_FIGURES)/synthetic_alignment_example_classification.pdf \
		--method spearman

figures-synthetic-cd: dirs
	$(PY) -m create_figures.synthetic_cdplots \
		--clf-folds-csv $(SYNTH_PERFORMANCE)/synthetic_folds_classification.csv \
		--reg-folds-csv $(SYNTH_PERFORMANCE)/synthetic_folds_regression.csv \
		--out-dir $(SYNTH_FIGURES)/cd

figures-synthetic-threshold-cd: dirs
	$(PY) -m create_figures.synthetic_cdplots \
		--clf-folds-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_folds_classification.csv \
		--reg-folds-csv $(SYNTH_THRESHOLD_RESULTS)/synthetic_threshold_folds_regression.csv \
		--out-dir $(SYNTH_THRESHOLD_FIGURES)/cd

all: \
	openml-manifests \
	openml-performance \
	openml-runtime-equivalence \
	openml-attribution-alignment \
	openml-faithfulness \
	openml-faithfulness-significance \
	synthetic-generate-benchmark-datasets \
	synthetic-performance

# ---------------------- SYNTHETIC BASIS VARIANTS ----------------------

SYNTH_BASIS_FNS := gaussian laplace rational indicator cosine

SYNTH_BASIS_DATA := $(SYNTH_DATA_DIR)/basis_variants_1
SYNTH_BASIS_RESULTS := $(SYNTH_RESULTS)/basis_variants_1
SYNTH_BASIS_FIGURES := $(SYNTH_FIGURES)/basis_variants_cd_1

SYNTH_BASIS_CLF_CSV := $(foreach fn,$(SYNTH_BASIS_FNS),$(fn)=$(SYNTH_BASIS_RESULTS)/$(fn)/synthetic_folds_classification.csv)
SYNTH_BASIS_REG_CSV := $(foreach fn,$(SYNTH_BASIS_FNS),$(fn)=$(SYNTH_BASIS_RESULTS)/$(fn)/synthetic_folds_regression.csv)

clean-synthetic-basis-variants:
	rm -rf $(SYNTH_BASIS_DATA)
	rm -rf $(SYNTH_BASIS_RESULTS)
	rm -rf $(SYNTH_BASIS_FIGURES)

synthetic-generate-basis-variants: dirs
	for fn in $(SYNTH_BASIS_FNS); do \
		if [ "$$fn" = "indicator" ]; then \
			reg_width=0.25; \
			clf_width=0.25; \
		else \
			reg_width=2.2; \
			clf_width=1.45; \
		fi; \
		mkdir -p $(SYNTH_BASIS_DATA)/$$fn/regression; \
		mkdir -p $(SYNTH_BASIS_DATA)/$$fn/classification; \
		$(PY) -m datasets.synthetic.generate_synthetic_datasets \
			--n_datasets 5 \
			--task regression \
			--samples 2500 \
			--p_list $(P_LIST_SYNTH) \
			--informative-frac 0.3 \
			--abs-ratio 0.03 \
			--both-ratio 0.06 \
			--pi0-A 0.08 \
			--pi0-B 0.08 \
			--pi0-C 0.08 \
			--pi0-dummy 0.08 \
			--absence-fn $$fn \
			--absence-power 2.0 \
			--coef-scale 1.0 \
			$$strength \
			--noise 0.55 \
			--test-size 0.3 \
			--seed 42 \
			--outdir $(SYNTH_BASIS_DATA)/$$fn/regression; \
		$(PY) -m datasets.synthetic.generate_synthetic_datasets \
			--n_datasets 50 \
			--task classification \
			--samples 2500 \
			--p_list $(P_LIST_SYNTH) \
			--informative-frac 0.3 \
			--abs-ratio 0.03 \
			--both-ratio 0.14 \
			--pi0-A 0.10 \
			--pi0-B 0.13 \
			--pi0-C 0.08 \
			--pi0-dummy 0.08 \
			--absence-fn $$fn \
			--absence-width $$clf_width \
			--absence-power 2.0 \
			--coef-scale 1.0 \
			$$strength \
			--temperature 1.25 \
			--flip-y 0.02 \
			--test-size 0.3 \
			--seed 42 \
			--outdir $(SYNTH_BASIS_DATA)/$$fn/classification; \
	done

synthetic-performance-basis-variants: dirs
	for fn in $(SYNTH_BASIS_FNS); do \
		mkdir -p $(SYNTH_BASIS_RESULTS)/$$fn; \
		rm -f $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_folds_regression.csv; \
		rm -f $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_folds_classification.csv; \
		$(PY) -m experiments.run_synthetic_predictive_benchmarks \
			--synthetic-dir $(SYNTH_BASIS_DATA)/$$fn/regression \
			--out-folds-csv $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_folds_regression.csv \
			--out-runtime-csv $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_runtime_regression.csv \
			--outer-folds 5 \
			--inner-folds 3 \
			--n-jobs 6 \
			--seed 0 \
			--verbose 1; \
		$(PY) -m experiments.run_synthetic_predictive_benchmarks \
			--synthetic-dir $(SYNTH_BASIS_DATA)/$$fn/classification \
			--out-folds-csv $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_folds_classification.csv \
			--out-runtime-csv $(SYNTH_BASIS_RESULTS)/$$fn/synthetic_runtime_classification.csv \
			--outer-folds 5 \
			--inner-folds 3 \
			--n-jobs 6 \
			--seed 0 \
			--verbose 1; \
	done

figures-synthetic-basis-variants-cd: dirs
	mkdir -p $(SYNTH_BASIS_FIGURES)
	$(PY) -m create_figures.synthetic_cdplots_aggregate \
		--clf-folds-csv $(SYNTH_BASIS_CLF_CSV) \
		--reg-folds-csv $(SYNTH_BASIS_REG_CSV) \
		--out-dir $(SYNTH_BASIS_FIGURES) \
		--out-mean-csv $(SYNTH_BASIS_RESULTS)/aggregated_mean_scores.csv

synthetic-basis-variants-all: \
	clean-synthetic-basis-variants \
	synthetic-generate-basis-variants \
	synthetic-performance-basis-variants \
	figures-synthetic-basis-variants-cd

# ---------------------- SYNTHETIC BASIS VARIANTS: REGRESSION ONLY TEST ----------------------

SYNTH_BASIS_REGTEST_FNS := gaussian laplace rational indicator cosine
SYNTH_BASIS_REGTEST_P_LIST := 25,50,75
SYNTH_BASIS_REGTEST_DATA := $(SYNTH_DATA_DIR)/basis_variants_regtest_1
SYNTH_BASIS_REGTEST_RESULTS := $(SYNTH_RESULTS)/basis_variants_regtest_1
SYNTH_BASIS_REGTEST_FIGURES := $(SYNTH_FIGURES)/basis_variants_cd_regtest_1

SYNTH_BASIS_REGTEST_REG_CSV := $(foreach fn,$(SYNTH_BASIS_REGTEST_FNS),$(fn)=$(SYNTH_BASIS_REGTEST_RESULTS)/$(fn)/synthetic_folds_regression.csv)

SYNTH_BASIS_REGTEST_CLF_SOURCE_RESULTS := $(SYNTH_RESULTS)/basis_variants_1
SYNTH_BASIS_REGTEST_CLF_CSV := $(foreach fn,$(SYNTH_BASIS_REGTEST_FNS),$(fn)=$(SYNTH_BASIS_REGTEST_CLF_SOURCE_RESULTS)/$(fn)/synthetic_folds_classification.csv)

clean-synthetic-basis-regtest:
	rm -rf $(SYNTH_BASIS_REGTEST_DATA)
	rm -rf $(SYNTH_BASIS_REGTEST_RESULTS)
	rm -rf $(SYNTH_BASIS_REGTEST_FIGURES)

synthetic-generate-basis-regtest: dirs
	for fn in $(SYNTH_BASIS_REGTEST_FNS); do \
		if [ "$$fn" = "indicator" ]; then \
			reg_width=0.50; \
		elif [ "$$fn" = "laplace" ]; then \
			reg_width=1.60; \
		elif [ "$$fn" = "rational" ]; then \
			reg_width=1.80; \
		elif [ "$$fn" = "cosine" ]; then \
			reg_width=1.00; \
		else \
			reg_width=2.20; \
		fi; \
		mkdir -p $(SYNTH_BASIS_REGTEST_DATA)/$$fn/regression; \
		$(PY) -m datasets.synthetic.generate_synthetic_datasets \
			--n_datasets 50 \
			--task regression \
			--samples 2500 \
			--p_list $(SYNTH_BASIS_REGTEST_P_LIST) \
			--informative-frac 0.30 \
			--abs-ratio 0.00 \
			--both-ratio 0.05 \
			--pi0-A 0.08 \
			--pi0-B 0.08 \
			--pi0-C 0.08 \
			--pi0-dummy 0.08 \
			--absence-fn $$fn \
			--absence-width $$reg_width \
			--absence-power 2.0 \
			--absence-strength 2.00 \
			--coef-scale 1.00 \
			--coef-dist normal \
			--noise 0.55 \
			--test-size 0.3 \
			--seed 42 \
			--outdir $(SYNTH_BASIS_REGTEST_DATA)/$$fn/regression; \
	done

synthetic-performance-basis-regtest: dirs
	for fn in $(SYNTH_BASIS_REGTEST_FNS); do \
		mkdir -p $(SYNTH_BASIS_REGTEST_RESULTS)/$$fn; \
		rm -f $(SYNTH_BASIS_REGTEST_RESULTS)/$$fn/synthetic_folds_regression.csv; \
		rm -f $(SYNTH_BASIS_REGTEST_RESULTS)/$$fn/synthetic_runtime_regression.csv; \
		$(PY) -m experiments.run_synthetic_predictive_benchmarks \
			--synthetic-dir $(SYNTH_BASIS_REGTEST_DATA)/$$fn/regression \
			--out-folds-csv $(SYNTH_BASIS_REGTEST_RESULTS)/$$fn/synthetic_folds_regression.csv \
			--out-runtime-csv $(SYNTH_BASIS_REGTEST_RESULTS)/$$fn/synthetic_runtime_regression.csv \
			--outer-folds 2 \
			--inner-folds 2 \
			--n-jobs -1; \
	done

synthetic-basis-regtest-all: \
	clean-synthetic-basis-regtest \
	synthetic-generate-basis-regtest \
	synthetic-performance-basis-regtest