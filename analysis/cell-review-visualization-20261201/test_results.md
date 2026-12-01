# テスト結果（2026-12-01、HEAD 1f469a8 + 作業ツリーの変更）

## 1. 既存のテストとこの研究のテスト

**Slurm（job 1039455、`sbatch pytest.sbatch all`、GPU ノード、node なし）**

| スイート | 結果 |
|---|---|
| tests/（既存） | 270 passed, 1 skipped |
| graph-matching-adoption-separation-20261014（凍結） | 10 passed |
| contextual-graph-uot-20261008（凍結） | 7 passed |
| region-cell-matching-20261113 tests_rcm | 13 passed |
| cell-review-explorer-20261117 tests_crx | 24 passed, 1 skipped（node なし） |
| cell-review-annotation-20261118 tests_cra | 15 passed, 1 skipped（同上） |
| whole-cell-segmentation-20261118 tests_wcs | 11 passed, 1 skipped（同上） |
| cell-review-ui-operation-20261125 tests_cro | 4 passed, 5 skipped（同上） |
| **この研究 tests_crv** | 5 passed, 5 skipped（同上） |

このジョブの後に、次の 3 つの小さな修正を加えました。いずれも表示の修正です。
- 画像優先レイアウトでの操作説明の開閉
- ビューアの高さ
- パネルの文字選択の無効化

**ログインノード（node v12、最終のコード）**

5 つのスイートを、slow（AppTest）と JS を含めてすべて実行し、**72 passed** でした。
- tests_crv 10
- tests_cro 9
- tests_crx 25
- tests_cra 16
- tests_wcs 12

## 2. 要求された確認項目と、対応するテスト

| 項目 | 実際のブラウザ（e2e_results.csv） | JS 単体（node） / AppTest |
|---|---|---|
| 従来と画像優先を切り替えられる | 「switch to the image-first layout」「switch back to the side layout」「image-first: the canvas is wider」 | `test_layout_memory_and_verdict_bar_actions`、AppTest |
| パネルを閉じると、画像の見える面積が広がる | 「closing the floating panel enlarges the unobstructed image area」 | — |
| パネルの操作で核を誤って選ばない | 「click / drag / wheel on the floating panel do not select, pan or zoom」「toolbar 30 µm zooms … without selecting another」 | — |
| 判定の直後にマーカーが出る | 「key 1 -> ✓ marker …」「verdict bar button records …」 | `test_markers_drawn_from_marks_only_with_lod_and_culling`、AppTest |
| 自動 matched の未レビュー核にチェックが付かない | 「automatic matched nuclei (unreviewed) carry no marker」 | `test_markers_and_progress_follow_verdicts_only`、AppTest |
| 取り消し・やり直し・判定の変更が、マーカーと進捗に反映される | 「changing the verdict changes the marker …」「Ctrl+Z / Ctrl+Y: marker and progress follow」「progress shown …」 | Python のテスト（reset と読み込み後も）、AppTest |
| 核輪郭と細胞輪郭の線幅・不透明度を別々に変えられる | 「nucleus / cell outline width and opacity change independently」（cells の条件では細胞輪郭と縁取りも）、「comparison outline style set independently」 | `test_outline_styles_independent_dpr_and_halo` |
| 表示設定とズームが、再実行後も残る | 「after a reload: layout …, outline style and focus mode restored」「after a reload: zoom and centre restored」「comparison … kept across a rerun」「view kept after a verdict」 | `test_settings_migration_and_clamping` |
| dpr 1・2 で問題がない | full を dpr 1 と 2 で実行（各 25/25）。11-25 の回帰も dpr 2 で 36/36 | 線幅は CSS px × dpr（JS、dpr 1・2） |
| 画像なし・片側の画像なしでも動く | noimg（両方／H&E のみなし／IF のみなし）で各 6/6 | — |
| 既存の操作性の回帰 | 11-25 の e2e：dpr 1・dpr 2・細胞輪郭あり 36/36、タブ 4/4 | tests_cro すべて |
| 数値計算・保存形式の回帰 | — | `test_protected_files_unchanged`（62 ファイル）、既存のスイートすべて、AppTest（schema /2、自動推定の sha） |

## 3. 実際のブラウザでの確認の条件

- **環境**：Slurm の計算ノード mib-dbia-g02 で、Streamlit 1.62、Chromium 140 headless shell（Playwright 1.55、`~/envs/uitest`）を使いました。
- **画面**：ビューポートは 1680×1000 です。
- **データ**：実データ 031-6_2 で、ROI は既定の ROI の中心 ±110 µm（11-25 と同じ）です。自動推定は、変更していないコードで作りました。
- **実行**：条件ごとに、新しいサーバーと新しいレビューの保存先を使いました。

| ジョブ | 内容 |
|---|---|
| 1039464 | 新しい機能（new） |
| 1039467 | 11-25 の回帰（old） |
| 1039465 | 変更前後のスクリーンショット（shots） |

途中で見つかった問題と修正:
1. **レイアウトのウィジェットの書き換え**：ビューアのボタンで切り替えると、作成済みのウィジェットの値を書き換えてしまい、Streamlit の例外が出ていました。ウィジェットのキーと状態のキーを分けて直しました。
2. **パネル上のホイール**：最初の確認では、パネル上のホイールで画像がズームしました。調べると、確認に使った位置がパネルの表示範囲（max-height）の外にあり、実際には画像の上でした。
   - 画像優先レイアウトでは操作説明を折りたたみ、パネルを短くしました。
   - 確認には、必ずパネルの内側になる点を使うようにしました。
3. **画像の下の黒い帯**：画像優先レイアウトで、画像の下に黒い帯が出ていました（index.html に最初の高さが書き込まれるため）。毎回の描画で高さを合わせるようにしました。
4. **確認スクリプト側**：ページ上でキーを押す前に本文をクリックしていましたが、Streamlit のヘッダーに遮られていました。クリックの代わりにフォーカスを移すようにしました。
5. **キャンセルしたジョブ**：取り消したジョブのサーバーが同じポートに残り、別のジョブがそれにつながりました。ポートをジョブごとに変えました。

## 4. 未確認

- 対象外のブラウザと入力機器：Firefox、Safari、Windows/macOS のブラウザ、タッチパッド、タッチ操作。
- Explorer の全体のページ（`page.py`）での、実際のブラウザでの操作。
- 人による見やすさ・操作感の評価。
