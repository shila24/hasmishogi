# nnue-factorised-v2

English summary: Model identity, training record, usage and recorded evaluations.

NNUE: `hlnn-kp-v1:w256:32:32:f32:cp600`、特徴量 `hlnn-kp-v1`。ネイティブ αβ 探索で評価値を計算します。

ライセンス: MIT。学習データ: 自己対戦（候補の申告）。



## 取得と利用

[インストール手順](../INSTALL_ja.md#学習済みモデル任意)の仮想環境を使います。Windows では `.venv/bin/python` を `.venv\Scripts\python.exe` に読み替えます。

```sh
.venv/bin/python -m pip install -e ".[ai]"
.venv/bin/python scripts/download_models.py --model nnue-factorised-v2
```

将棋 GUI の対局者一覧で `nnue-factorised-v2` を選択します。「モデル読込」から `models/nnue-factorised-v2` も指定できます。
ネイティブエンジンを `.venv/bin/python scripts/build_native.py` でビルドし、`.venv/bin/python launch_shogi.py --backend cpp` で GUI を起動します。
将棋所 / ShogiGUI のエンジン設定は `Engine=alphabeta-cpp`、`Mode=strong`、`Model=<empty>` とします。

```text
setoption name Engine value alphabeta-cpp
setoption name Mode value strong
setoption name Model value <empty>
setoption name EvalFile value models/nnue-factorised-v2/weights.hlnnw1
isready
```

## 学習記録

iteration は完了反復数、selected_epoch は配布重みの選択 epoch、completed_epochs は実行 epoch 数です。created_at は checkpoint 作成日時、completed_by は評価時点までに学習を完了した日時の上限です。

```json
{
  "completed_epochs": 3,
  "selected_epoch": 1,
  "device": "cuda",
  "architecture": "hlnn-kp-v1:w256:32:32:f32:cp600",
  "factorised": true,
  "batch_size": 1024,
  "best_validation_loss": 0.5311071905958017,
  "seed": 5151,
  "train_records": 3000452,
  "validation_records": 331774,
  "train_loss": 0.5019140160735306,
  "validation_loss": 0.5311071905958017,
  "teacher_correlation": 0.9324465093398004,
  "completed_by": "2026-12-03T04:40:37.778425+00:00",
  "source_config_sha256": "20bdb0dfc7c330801ae0913df12597224195902735915e1d3fbe80f93eb6dc53",
  "source_metrics_sha256": "0393de263c5218c9b924d61f6367654baf597e629b907cd59f960ade82b575b9"
}
```

## 学習設定

```json
{
  "amp": "off",
  "architecture": "hlnn-kp-v1:w256:32:32:f32:cp600",
  "batch_size": 1024,
  "best_validation_loss": 0.5311071905958017,
  "completed_epochs": 3,
  "correlation_clip": 3000.0,
  "device": "cuda",
  "early_stopped": true,
  "factorised": true,
  "feature_backend": "native",
  "forward": "vectorised-v1",
  "lr": 0.001,
  "lr_schedule": "none",
  "mate_target": "sigmoid saturation, unclipped scores",
  "min_delta": 0.0,
  "mix": 0.8,
  "mu": 0.0,
  "patience": 2,
  "scale": 600.0,
  "schedule_epochs": 10,
  "seed": 5151,
  "selected_epoch": 1,
  "shuffle_buffer": 65536,
  "threads": 1,
  "validation_fraction": 0.1,
  "weight_decay": 0.01,
  "workers": 2
}
```

設定 SHA256: `a46e952fb47ba199da6f997fc4950ee2e1eb13962bb93ab652c6556c46d6d1ec`

## 評価

評価 SHA256: `f29475bc2358b429372ddedfef89e52f9d20aeb527d1d35178312e634c5c1341`

| 日付 | 装置 | 対戦相手 | 探索予算 | 対局数 | 勝–敗–分 | 得点率 | 有効標本数 | 有効得点率 | Wilson 95% 区間 | 打切り数 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 2026-12-03T04:40:37.778425+00:00 | cpu | hand-written evaluator | 1000 nodes | 400 | 156–237–7 | 0.3988 | 400 | 0.3988 | 0.351947–0.447479 | 0 |
| 2026-12-03T04:47:07.125553+00:00 | cpu | hand-written evaluator | 10000 nodes | 400 | 140–259–1 | 0.3513 | 400 | 0.3513 | 0.306085–0.399245 | 0 |
| 2026-12-03T04:48:06.616355+00:00 | cpu | hand-written evaluator | 10 ms | 400 | 139–258–3 | 0.3513 | 400 | 0.3513 | 0.306085–0.399245 | 0 |

区間は開始局面・席順のグループ平均を等しく重み付けします。旧形式の区間は記録された実対局数を用います。表示は round half up（四捨五入）で統一し、得点率は対局数の正確な比、区間は計算値の十進表記から丸めます。
