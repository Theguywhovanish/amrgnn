$antibiotics = @('ciprofloxacin', 'ceftriaxone', 'meropenem', 'gentamicin')
$label_map = @{
    'ciprofloxacin' = 'data/kpn/ast_labels.csv'
    'ceftriaxone'   = 'data/kpn/ast_labels_ceftriaxone.csv'
    'meropenem'     = 'data/kpn/ast_labels_meropenem.csv'
    'gentamicin'    = 'data/kpn/ast_labels_gentamicin.csv'
}

foreach ($abx in $antibiotics) {
    Write-Host "`n================================================="
    Write-Host "Training $abx (200 epochs)..."
    Write-Host "================================================="

    $labels = $label_map[$abx]
    $ckpt_dir = "experiments/kpn_${abx}_200"
    Remove-Item -Recurse -Force $ckpt_dir -ErrorAction SilentlyContinue

    uv run src/train.py `
        data.input_dir=data/kpn/node_features `
        data.antimicrobial=$abx `
        data.labels=$labels `
        data.whole_ids=data/kpn/${abx}/whole.ids `
        data.train_ids=data/kpn/${abx}/train.ids `
        data.val_ids=data/kpn/${abx}/val.ids `
        adj_matrix.file_path_1=data/kpn/dummy_adj_1.csv `
        adj_matrix.file_path_2=data/kpn/dummy_adj_2.csv `
        data.no_edge=True `
        trainer.model_checkpoint.dirpath=$ckpt_dir `
        trainer.max_epochs=200
    if ($LASTEXITCODE -ne 0) { Write-Host "Training failed for $abx"; exit $LASTEXITCODE }

    uv run src/predict.py `
        data.input_dir=data/kpn/node_features `
        data.antimicrobial=$abx `
        data.labels=$labels `
        data.whole_ids=data/kpn/${abx}/whole.ids `
        data.predict_ids=data/kpn/${abx}/predict.ids `
        adj_matrix.file_path_1=data/kpn/dummy_adj_1.csv `
        adj_matrix.file_path_2=data/kpn/dummy_adj_2.csv `
        data.no_edge=True `
        trainer.model_checkpoint.dirpath=$ckpt_dir `
        prediction.outdir=$ckpt_dir
    if ($LASTEXITCODE -ne 0) { Write-Host "Prediction failed for $abx"; exit $LASTEXITCODE }

    Write-Host "`n--- Evaluation: $abx ---"
    uv run src/evaluate.py --results_csv ${ckpt_dir}/prediction_results.csv | Tee-Object -FilePath ${ckpt_dir}/eval.txt
}

Write-Host "`n=== ALL DONE ==="
