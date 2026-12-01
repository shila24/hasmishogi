# shogi-alphazero-iter270

English summary: Model identity, training record, usage and recorded evaluations.

alphazero の shogi 推論モデル。方策と局面評価を探索に使います。

ライセンス: MIT。学習データ: 自己対戦（候補の申告）。

学習時の search semantics version: 2。

## 取得と利用

[インストール手順](../INSTALL_ja.md#学習済みモデル任意)の仮想環境を使います。Windows では `.venv/bin/python` を `.venv\Scripts\python.exe` に読み替えます。

```sh
.venv/bin/python -m pip install -e ".[ai]"
.venv/bin/python scripts/download_models.py --model shogi-alphazero-iter270
```

`.venv/bin/python launch_shogi.py` で GUI を開き、
「モデル読込」で `models/shogi-alphazero-iter270` を指定します。
USI では `Engine=python`、`Mode=strong` を選び、
`setoption name Model value models/shogi-alphazero-iter270` を設定します。

## 学習記録

iteration は完了反復数、selected_epoch は配布重みの選択 epoch、completed_epochs は実行 epoch 数です。created_at は checkpoint 作成日時、completed_by は評価時点までに学習を完了した日時の上限です。

```json
{
  "iteration": 270,
  "created_at": "2026-11-17T10:24:57+00:00",
  "train_device": "cuda",
  "algorithm": "alphazero",
  "configured_iterations": 2000,
  "source_config_sha256": "959f45b896fdcea4cefb6b6b5bfe6040ea6176771559876bd142d0aed20d5689"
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
      "search_backend": "cpp"
    }
  },
  "network": {
    "name": "resnet",
    "params": {
      "channels": 128,
      "blocks": 10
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
    "capacity": 200000,
    "batch_size": 256,
    "min_size": 256,
    "persist": true
  },
  "selfplay": {
    "games_per_iteration": 256,
    "max_plies": 400,
    "workers": 1,
    "temperature": 1.0,
    "temperature_plies": 20,
    "symmetry_augmentation": false,
    "truncation_value": 0.0,
    "draw_value_start": -0.2,
    "draw_value_end": 0.0,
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

設定 SHA256: `7dfc51e68d377dd385ba0328f440b8dda142d9f5f0e584725b41997f41159d9d`

## 評価

評価 SHA256: `a906c006a216772366222e4eee9137b8459da3f80123bcccd4a8a3e46ae3ec22`

| 日付 | 装置 | 対戦相手 | 探索予算 | 対局数 | 勝–敗–分 | 得点率 | 有効標本数 | 有効得点率 | Wilson 95% 区間 | 打切り数 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 2026-12-01T09:31:21+00:00 | cuda:0 | random | 64 simulations, 300 ms | 40 | 37–0–3 | 0.9625 | 40 | 0.9625 | 0.852655–0.991292 | 0 |
| 2026-12-01T09:44:18+00:00 | cuda:0 | greedy | 64 simulations, 300 ms | 40 | 7–0–33 | 0.5875 | 40 | 0.5875 | 0.433908–0.725758 | 0 |
| 2026-12-01T09:57:44+00:00 | cuda:0 | alphabeta:1 | 64 simulations, 300 ms | 40 | 5–21–14 | 0.3000 | 40 | 0.3000 | 0.180747–0.454303 | 0 |
| 2026-12-01T10:04:32.205133+00:00 | cuda:0 | alphabeta:2 | 64 simulations, 300 ms | 40 | 0–40–0 | 0.0000 | 40 | 0.0000 | 0.000000–0.087625 | 0 |

区間は開始局面・席順のグループ平均を等しく重み付けします。旧形式の区間は記録された実対局数を用います。表示は round half up（四捨五入）で統一し、得点率は対局数の正確な比、区間は計算値の十進表記から丸めます。
