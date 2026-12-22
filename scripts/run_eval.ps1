uv run src/predict.py data.input_dir=data/kpn/node_features data.antimicrobial=ciprofloxacin data.labels=data/kpn/ast_labels.csv data.whole_ids=data/kpn/ciprofloxacin/whole.ids data.predict_ids=data/kpn/ciprofloxacin/predict.ids adj_matrix.file_path_1=data/kpn/dummy_adj_1.csv adj_matrix.file_path_2=data/kpn/dummy_adj_2.csv data.no_edge=True trainer.model_checkpoint.dirpath=experiments/kpn_cipro prediction.outdir=experiments/kpn_cipro
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run src/evaluate.py --results_csv experiments/kpn_cipro/prediction_results.csv
