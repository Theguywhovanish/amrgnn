$antibiotics = @('ceftriaxone', 'meropenem', 'gentamicin')
$epochs = 30

foreach ($abx in $antibiotics) {
    Write-Host "`n================================================="
    Write-Host "Running pipeline for $abx..."
    Write-Host "================================================="
    
    uv run src/train.py data.input_dir=data/kpn/node_features data.antimicrobial=$abx data.labels=data/kpn/ast_labels_${abx}.csv data.whole_ids=data/kpn/${abx}/whole.ids data.train_ids=data/kpn/${abx}/train.ids data.val_ids=data/kpn/${abx}/val.ids adj_matrix.file_path_1=data/kpn/dummy_adj_1.csv adj_matrix.file_path_2=data/kpn/dummy_adj_2.csv data.no_edge=True trainer.model_checkpoint.dirpath=experiments/kpn_${abx} trainer.max_epochs=$epochs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    
    uv run src/predict.py data.input_dir=data/kpn/node_features data.antimicrobial=$abx data.labels=data/kpn/ast_labels_${abx}.csv data.whole_ids=data/kpn/${abx}/whole.ids data.predict_ids=data/kpn/${abx}/predict.ids adj_matrix.file_path_1=data/kpn/dummy_adj_1.csv adj_matrix.file_path_2=data/kpn/dummy_adj_2.csv data.no_edge=True trainer.model_checkpoint.dirpath=experiments/kpn_${abx} prediction.outdir=experiments/kpn_${abx}
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    
    uv run src/evaluate.py --results_csv experiments/kpn_${abx}/prediction_results.csv | Tee-Object -FilePath experiments/kpn_${abx}/eval.txt
}
