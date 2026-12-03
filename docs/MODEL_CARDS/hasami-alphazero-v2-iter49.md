# hasami-alphazero-v2-iter49

English summary: Model identity, training record, usage and recorded evaluations.

alphazero の hasami 推論モデル。方策と局面評価を探索に使います。

ライセンス: MIT。学習データ: 自己対戦（候補の申告）。

学習時の search semantics version: 2。

## 取得と利用

[インストール手順](../INSTALL_ja.md#学習済みモデル任意)の仮想環境を使います。Windows では `.venv/bin/python` を `.venv\Scripts\python.exe` に読み替えます。

```sh
.venv/bin/python -m pip install -e ".[ai]"
.venv/bin/python scripts/download_models.py --model hasami-alphazero-v2-iter49
```

`.venv/bin/python launch_hasami.py` で GUI を開き、
「モデル読込」で `models/hasami-alphazero-v2-iter49` を指定します。

## 学習記録

iteration は完了反復数、selected_epoch は配布重みの選択 epoch、completed_epochs は実行 epoch 数です。created_at は checkpoint 作成日時、completed_by は評価時点までに学習を完了した日時の上限です。

```json
{
  "iteration": 49,
  "created_at": "2026-12-03T16:58:11+00:00",
  "train_device": "cuda",
  "algorithm": "alphazero",
  "configured_iterations": 200,
  "source_config_sha256": "0682be002262f0697076468890a7cc0d2a720fc14fbd3bdcd3c6882526cb1539"
}
```

## 学習設定

```json
{
  "algorithm": {
    "name": "alphazero",
    "params": {
      "simulations": 128,
      "batch_games": 256,
      "search_backend": "cpp",
      "fpu_reduction": 0.25,
      "value_target_mix": 0.5,
      "temperature_plies": 20
    }
  },
  "network": {
    "name": "resnet",
    "params": {
      "channels": 64,
      "blocks": 4,
      "policy_channels": 16,
      "value_channels": 8,
      "output_init": "small"
    }
  },
  "encoder": {
    "name": "hasami-enc-v1",
    "params": {}
  },
  "optimizer": {
    "name": "adam",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "momentum": 0.9,
    "grad_clip": 1.0,
    "updates_per_iteration": 400,
    "lr_schedule": "constant"
  },
  "replay": {
    "capacity": 1000000,
    "batch_size": 256,
    "min_size": 256,
    "persist": true,
    "compact": true,
    "holdout_fraction": 0.05
  },
  "selfplay": {
    "games_per_iteration": 256,
    "max_plies": 300,
    "workers": 1,
    "temperature": 1.0,
    "symmetry_augmentation": true,
    "truncation_value": 0.0,
    "truncation_adjudication": "score",
    "truncation_lead_value": 1.0,
    "draw_value_start": -0.2,
    "draw_value_end": -0.1,
    "draw_value_iterations": 100,
    "draw_reasons": [
      "repetition"
    ]
  },
  "device": {
    "device": "cuda",
    "amp": "auto",
    "threads": null,
    "deterministic": false,
    "inference_batch": 256,
    "fixed_batch_shape": true
  },
  "game": {
    "name": "hasami",
    "params": {}
  },
  "run": {
    "iterations": 200,
    "seed": 1,
    "backend": "cpp"
  }
}
```

設定 SHA256: `8e5a19f1643d2adf87d8b01ecd965a96a9b77fc296429eb5bed49d6c1f1c4492`

## 評価

評価 SHA256: `905aaf2554282fcfec86c4dac0865aae2872da7082aa73343b50dc5aad971a84`

| 日付 | 装置 | 対戦相手 | 探索予算 | 対局数 | 勝–敗–分 | 得点率 | 有効標本数 | 有効得点率 | Wilson 95% 区間 | 打切り数 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 2026-12-03T17:08:10+00:00 | cuda:0 | random | 64 simulations, 200 ms | 40 | 23–0–17 | 0.7875 | 40 | 0.7875 | 0.638623–0.885993 | 17 |
| 2026-12-03T17:11:01+00:00 | cuda:0 | greedy | 64 simulations, 200 ms | 40 | 6–3–31 | 0.5375 | 40 | 0.5375 | 0.386587–0.681841 | 4 |
| 2026-12-03T17:13:39+00:00 | cuda:0 | alphabeta:1 | 64 simulations, 200 ms | 40 | 4–26–10 | 0.2250 | 40 | 0.2250 | 0.123160–0.375034 | 2 |
| 2026-12-03T17:16:50+00:00 | cuda:0 | alphabeta:2 | 64 simulations, 200 ms | 40 | 0–35–5 | 0.0625 | 40 | 0.0625 | 0.019571–0.182100 | 4 |

区間は開始局面・席順のグループ平均を等しく重み付けします。旧形式の区間は記録された実対局数を用います。表示は round half up（四捨五入）で統一し、得点率は対局数の正確な比、区間は計算値の十進表記から丸めます。
