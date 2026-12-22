$abx = 'gentamicin'
$labels = "data/kpn/ast_labels_${abx}.csv"
$ckpt_dir = "experiments/kpn_${abx}_weighted_graph"

Remove-Item -Recurse -Force $ckpt_dir -ErrorAction SilentlyContinue

uv run src/train.py `
    data.input_dir=data/kpn/node_features `
    data.antimicrobial=$abx `
    data.labels=$labels `
    data.whole_ids=data/kpn/${abx}/whole.ids `
    data.train_ids=data/kpn/${abx}/train.ids `
    data.val_ids=data/kpn/${abx}/val.ids `
    adj_matrix.file_path_1=data/kpn/stringdb_dist.csv `
    adj_matrix.file_path_2=data/kpn/stringdb_dist.csv `
    data.no_edge=False `
    trainer.model_checkpoint.dirpath=$ckpt_dir `
    trainer.max_epochs=100
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run src/predict.py `
    data.input_dir=data/kpn/node_features `
    data.antimicrobial=$abx `
    data.labels=$labels `
    data.whole_ids=data/kpn/${abx}/whole.ids `
    data.predict_ids=data/kpn/${abx}/predict.ids `
    adj_matrix.file_path_1=data/kpn/stringdb_dist.csv `
    adj_matrix.file_path_2=data/kpn/stringdb_dist.csv `
    data.no_edge=False `
    trainer.model_checkpoint.dirpath=$ckpt_dir `
    prediction.outdir=$ckpt_dir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run src/evaluate.py --results_csv ${ckpt_dir}/prediction_results.csv | Tee-Object -FilePath ${ckpt_dir}/eval.txt
