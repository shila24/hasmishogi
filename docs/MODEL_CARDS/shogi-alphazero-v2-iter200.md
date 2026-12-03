# shogi-alphazero-v2-iter200

English summary: Model identity, training record, usage and recorded evaluations.

alphazero の shogi 推論モデル。方策と局面評価を探索に使います。

ライセンス: MIT。学習データ: 自己対戦（候補の申告）。

学習時の search semantics version: 2。

## 取得と利用

[インストール手順](../INSTALL_ja.md#学習済みモデル任意)の仮想環境を使います。Windows では `.venv/bin/python` を `.venv\Scripts\python.exe` に読み替えます。

```sh
.venv/bin/python -m pip install -e ".[ai]"
.venv/bin/python scripts/download_models.py --model shogi-alphazero-v2-iter200
```

`.venv/bin/python launch_shogi.py` で GUI を開き、
「モデル読込」で `models/shogi-alphazero-v2-iter200` を指定します。
USI では `Engine=python`、`Mode=strong` を選び、
`setoption name Model value models/shogi-alphazero-v2-iter200` を設定します。

## 学習記録

iteration は完了反復数、selected_epoch は配布重みの選択 epoch、completed_epochs は実行 epoch 数です。created_at は checkpoint 作成日時、completed_by は評価時点までに学習を完了した日時の上限です。

```json
{
  "iteration": 200,
  "created_at": "2026-12-03T03:45:46+00:00",
  "train_device": "cuda",
  "algorithm": "alphazero",
  "configured_iterations": 2000,
  "source_config_sha256": "b0cbc1c50066086ee13d49741f4ae53b9e2c261ce8aa743da9ee274375962491"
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
      "temperature_plies": 30,
      "search_backend": "cpp",
      "fpu_reduction": 0.25,
      "value_target_mix": 0.5
    }
  },
  "network": {
    "name": "resnet",
    "params": {
      "channels": 128,
      "blocks": 10,
      "policy_channels": 16,
      "value_channels": 8,
      "output_init": "small"
    }
  },
  "encoder": {
    "name": "shogi-enc-v1",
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
    "max_plies": 400,
    "workers": 1,
    "temperature": 1.0,
    "symmetry_augmentation": false,
    "truncation_value": 0.0,
    "draw_value_start": -0.2,
    "draw_value_end": -0.1,
    "draw_value_iterations": 100,
    "draw_reasons": [
      "repetition",
      "max_moves"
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
    "name": "shogi",
    "params": {
      "max_moves": 320,
      "declaration": "csa27"
    }
  },
  "run": {
    "iterations": 2000,
    "seed": 1,
    "backend": "cpp"
  }
}
```

設定 SHA256: `62472dbfa751e3608456713830eb81f2f2110acaf68234d8117fb6ef8c50e839`

## 評価

評価 SHA256: `edd7b5ceab5bf8bbd5d884df5e25651ca96f69b092da5ec7eb6cfda82ef1ef34`

| 日付 | 装置 | 対戦相手 | 探索予算 | 対局数 | 勝–敗–分 | 得点率 | 有効標本数 | 有効得点率 | Wilson 95% 区間 | 打切り数 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 2026-12-03T03:55:42+00:00 | cuda:0 | random | 64 simulations, 300 ms | 40 | 39–1–0 | 0.9750 | 40 | 0.9750 | 0.871183–0.995573 | 0 |
| 2026-12-03T04:09:05+00:00 | cuda:0 | greedy | 64 simulations, 300 ms | 40 | 18–0–22 | 0.7250 | 40 | 0.7250 | 0.571647–0.838921 | 0 |
| 2026-12-03T04:20:15+00:00 | cuda:0 | alphabeta:1 | 64 simulations, 300 ms | 40 | 9–20–11 | 0.3625 | 40 | 0.3625 | 0.231739–0.517358 | 0 |
| 2026-12-03T04:26:37+00:00 | cuda:0 | alphabeta:2 | 64 simulations, 300 ms | 40 | 1–38–1 | 0.0375 | 40 | 0.0375 | 0.008708–0.147345 | 0 |

区間は開始局面・席順のグループ平均を等しく重み付けします。旧形式の区間は記録された実対局数を用います。表示は round half up（四捨五入）で統一し、得点率は対局数の正確な比、区間は計算値の十進表記から丸めます。
