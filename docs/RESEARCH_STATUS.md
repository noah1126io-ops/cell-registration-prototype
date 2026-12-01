# 研究の進捗と引き継ぎ（エージェント向け）

- 最終更新：2026-12-01（review-informed-registration-20261201 の解析が終わった時点の状態）
- 対象：このリポジトリで作業を引き継ぐエージェント（Claude Code などの AI エージェント）
- 位置づけ：研究の現状、決まったこと、未解決の問題、作業のルールをまとめた入口です。詳しい内容は、各研究ディレクトリの `REPORT.md` にあります。
- 更新のしかた：研究のタスクが終わるたびに、この文書の §2〜§6 を更新してください。過去の記述は消さずに、§7 の履歴に追記してください。

---

## 0. まず読むもの（この順）

1. この文書
2. `README.md` の「Registration Explorer (Research) と研究Workflow C」
3. 最新の作業：`analysis/cell-review-visualization-20261201/REPORT.md`（Cell Review の表示の改善。次のとおり。
   - 画像優先レイアウト（画像を横幅いっぱいに。表示設定は画像の上の折りたためるパネル、判定は画像の下端のバー）。
   - レビュー済みの核のマーカー（✓ ? − !、`Review.verdicts()` だけで決める）と、レビューの進捗。
   - 核輪郭と細胞輪郭の、別々の不透明度・線幅（CSS px × dpr）・縁取り。

   その前は `analysis/cell-review-ui-operation-20261125/REPORT.md`（Cell Review の操作の改善。次のとおり。
   - モードを切り替えずに、左クリックで核を選ぶと拡大する。ドラッグで移動する。
   - 判定パネルは横の列に置き、スクロールしても表示されたまま。
   - キーボード：1〜4 判定、Enter 次へ、Ctrl+Z／Ctrl+Y、Esc。
   - 実際のブラウザ（ヘッドレス Chromium）で確認した。

   その前は `analysis/whole-cell-segmentation-20261118/REPORT.md`（細胞全体のセグメンテーション：IF は Cellpose-SAM＋膜代用チャンネルで部分的に成功、H&E は失敗、Mesmer は未実行。Cell Review に細胞輪郭を研究表示）。その前は `analysis/cell-review-annotation-20261118/REPORT.md`（核輪郭の表示、H&E と IF の左右比較、人のレビュー状態：対応確認／未特定／非観測／判断不能）。その前は `analysis/cell-review-explorer-20261117/REPORT.md`（Explorer での細胞対応のレビュー → 点群の変形 → H&E 画像の変形）。その前の研究は `analysis/region-cell-matching-20261113/REPORT.md`（核対応による候補の再評価と局所変形。結論は §3）。ロードマップは `analysis/adaptive-registration-validation-20261111/REPORT.md` と `v1_roadmap_recommendations.md`
4. サンプルの来歴：`analysis/e0x-difficulty-and-web-integration-20261020/sample_provenance.md`
5. エンジンの本体：`src/registration_core/workflow.py`（`CORE_VERSION`、`WorkflowConfig`、`infer_section_relation`、C3 の規則）

## 1. 研究の目的

- 異なる切片の HE 画像と蛍光（seqIF）画像について、次の 3 つを行う。
  - 対応する組織領域を自動で探す。
  - 核の位置で位置合わせ（global affine）を精密にする。
  - 事前に決めた規則で、その結果を「採択してよいか」判定する。
- 採択された結果だけを、Production の Workflow C / D（細胞レベルの解析）に渡す。
- 最も大事な要件は、**誤った位置合わせを採択しないこと（誤採択 0）**。見逃し（採択できない）は、手動の補助で補う方針。
- 目標：研究用 v1.0 を 2026-12-31 に完成させる（`v1_roadmap_recommendations.md`）。

## 2. 現在の状態（2026-12-01）

| 項目 | 状態 |
|---|---|
| ブランチ | `feature/gpu-slurm`（worktree `projects/cell-registration-prototype-gpu`）。HEAD は git log で確認する（11-13 の作業はコミット・push 済み） |
| エンジン | `registration_core 1.2 (2026-11-10)` |
| 実行中のジョブ | なし |
| 未完了の作業 | なし。次の作業はユーザーの承認待ち（§5） |
| テスト | `pytest tests`：270 成功、1 スキップ。条件は §6 を参照。研究テスト：`analysis/region-cell-matching-20261113/tests_rcm`（13 件）、`analysis/cell-review-explorer-20261117/tests_crx`（25 件）、`analysis/cell-review-annotation-20261118/tests_cra`（16 件）、`analysis/whole-cell-segmentation-20261118/tests_wcs`（12 件）、`analysis/cell-review-ui-operation-20261125/tests_cro`（9 件）、`analysis/cell-review-visualization-20261201/tests_crv`（10 件。slow を含む。`pytest.sbatch all` で全スイート。GPU の一致テストがあるので `--gres=gpu:1` が必要。JS のテストは node のあるログインノードで実行）。実際のブラウザでの確認は `analysis/cell-review-visualization-20261201/browser/e2e.sbatch`（new / old / shots）と `analysis/cell-review-ui-operation-20261125/browser/e2e.sbatch`（Slurm。Playwright は `~/envs/uitest`。ログインノードでは Chromium が遅く使えない） |
| 研究用コード | `src/registration_research/`（C1 の候補アダプタ、凍結済み Graph/UOT/B2 の呼び出し、再順位付け、局所変形の比較、`cell_review.py`＝レビュー・人のレビュー状態・評価用の表・変形・画像の逆写像、`nuclear_contours.py`＝既存のGeoJSONの核輪郭をIDで中心点に結ぶ、`cell_segmentation.py`＝細胞全体の輪郭の結果を読むだけ（核とは別データ、核IDで結ぶ）。結果の置き場は `CELLREG_CELLSEG_ROOT`、既定は `analysis/whole-cell-segmentation-20261118/results`）。本番からは使われない |
| Explorer の研究タブ | 「核対応（研究）」：既定で無効（`CELLREG_REGION_CELL_MATCHING=1` で有効）。保存済みの結果を表示するだけ。「細胞対応レビュー（研究）」：既定で無効（`CELLREG_CELL_REVIEW=1` で有効）。計算し、`runs/cell_review/` にファイルとして保存する（研究ストアには書き込まない）。開発サーバー 8511 は 11-17 からこのフラグ付きで動かしている。細胞全体の輪郭は、このタブの中でさらに既定オフ（方式の選択が「表示しない」）。11-25 以降の操作：左クリックで選択して拡大、ドラッグで移動、右の判定パネル（固定表示）、キー 1〜4／Enter／Ctrl+Z／Ctrl+Y／Esc。12-01 以降：「レイアウト」で従来／画像優先を切り替え（ブラウザに保存）、レビュー済みマーカーと進捗、核・細胞の輪郭の別々の設定（ブラウザの localStorage に保存） |

### エンジン（`src/registration_core`）の処理の流れ
1. **C1 対応領域の探索**：画像の探索と、核点群の探索の両方を行う。
   - 画像の特徴は `occ+cleft`（1.1 から既定）。IF の非核チャンネル max(G,R) から作った占有率と、組織の隙間（cleft）の帯域通過。
2. **C2 精密化**：重なり領域の核だけで ICP を行う。
3. **C3 検証**：切片の関係によって、使う規則が変わる。
   - 同一切片（same）：UNIQUE、かつ ≤3 µm ≥ 0.25、かつ偶然一致の 3 倍以上 → `ACCEPTED`
   - 隣接切片（adjacent）：核のチェックは記録だけ。IF を 2×2 の象限に分けて別々に探し直し、3/4 以上が 30 µm・2° 以内なら → `TISSUE_LEVEL`（`accepted=False`、Workflow D には渡さない）
   - 切片の関係は、現在は**ファイル名から推測している**（`infer_section_relation`）。これが §4 の問題の原因。
4. **C4 記録**：`artifact.json`（`cellreg-registration-artifact/1`）に保存する。

### サンプル（画像のある HE+IF の組は、この 2 組だけ）

| サンプル | 切片の関係 | 現在の判定 | 備考 |
|---|---|---|---|
| 031-6_2 | manifest では**別切片**（10-20 のユーザー訂正）。エンジンはファイル名から**同一切片**と推測している → **CONFLICT** | ACCEPTED（1.9078 µm） | 判定がファイル名に左右されている（§4） |
| 031-8_6 | 隣接切片（HE は 031-7、IF は 031-8。切片間の距離は不明） | TISSUE_LEVEL（4/4 象限が ≤10 µm） | ユーザーのランドマーク 8 点の fit と、自動結果のずれは約 24 µm。ランドマーク自体の精度（LOO の中央値 23.7 µm）と同程度 |

## 3. これまでにわかったこと（要点）

- **8_6 が以前失敗していた原因**は、IF の組織 map が核（Hoechst）に支配されていたこと。HE と IF は隣接切片なので、核の位置は対応しない。→ `occ+cleft` で解決（10-27）。
- **核の ≤3 µm 規則は、隣接切片には使えない**。8_6 では、正しい姿勢での値（0.074）と、誤った姿勢での上限（0.076）が区別できない。→ 隣接切片用の象限チェック（TISSUE_LEVEL）を追加（11-10）。
- **未使用の実データは 0 件**（11-11 に調査）。独立した外部検証はまだできていない。2 組から作った派生ケース 16 件の結果は次のとおり。これは独立した検証ではない。
  - occ+cleft は、正例 8 件すべてで正しい領域を 1 位に選んだ。核探索（A）と旧特徴（B）は、8_6 系では約 870〜1250 µm ずれた。
  - 本番の判定（D）：誤採択 0 件、見逃し 2 件。
    - IF500：候補を 1 つに絞れなかった（AMBIGUOUS）。
    - HEpartial60：象限チェックが 2/4（HE の外にはみ出した象限が失敗と数えられる）。
- **過学習の注意**：occ/cleft は 8_6 を見ながら設計し、正規化は 6_2 を見た後に決めた。独立と言えるのは合成データのテストだけ。
- 合成データでの難易度の掃引（10-20、132 ケース）：誤採択 0 / 177 実行。反復構造の割合が 0.5 以上、重なり 0.3、共有されない構造 0.85、変形 10 µm では失敗する。
- **核対応（Graph/UOT/B2）で C1 の候補を並べ替えても、救済はほぼできない**（11-13）。
  - 合成 39 件で救済 0 件。実データ由来では、points の候補だけの場合に 1 件で、それは既存の C3 でも救えた。
  - 主な原因は、正しい領域が上位 6 件に入っていないこと（候補生成の再現率）。
  - 候補の識別力は既存の C3 と同程度（AUC 0.972 と 0.977）。周期的な組織では、誤った領域でも B2 が 6 割を matched にする。
- **Explorer の細胞対応レビュー**（11-17）：推定 → 手動レビュー → 変位場の再計算 → H&E 画像の逆写像（残差を確認）までを実装し、実データ（6_2 / 8_6）で通しで動かした。
  - 画像と、同じ変換をかけた核の位置は一致した（合成データで中央値 < 0.25 px）。
  - 8_6（隣接切片）は B2 の matched が 8 件しかなく、RBF はアンカーが足りないので Affine に戻る。
  - 人による実際のレビューは、まだしていない。
- **局所変形**（11-13）：Global が正しい合成データでは、B2 の対応をアンカーにした linear RBF（C）が最良（EPE 2.92→0.89 µm）。
  - ただし、変形が小さいときは Affine を悪化させる。
  - 8_6 のランドマークの残差は改善しない。
  - 既存の監査は領域の正しさを見ないので、誤った領域でも B′ / D の局所変形が適用される。

## 4. 未解決のリスクと問題

1. **6_2 の切片関係の CONFLICT**：manifest の `provenance.same_section` は `false`。一方、エンジンはファイル名（`031-6_2_HE_031-6_XY02`）から same と推測している。
   - 別切片が正しいなら、6_2 の正しい判定は TISSUE_LEVEL で、細胞レベルの採択はしてはいけない。
   - 11-10 の `REPORT.md` で 6_2 を「同一切片」と書いたのは誤り。過去の analysis は上書きしないルールなので、訂正は 11-11 の `REPORT.md` と `sample_provenance.md` にある。
2. **鏡像の誤採択の危険**：6_2 の IF を鏡像にした負例が、隣接切片の規則では画像 UNIQUE ＋ 象限 3/4 → TISSUE_LEVEL まで通ってしまう。本番は 6_2 に同一切片の規則を使うので、今は止まっている。切片の関係を直すと、この問題が表に出る。
3. **Explorer のストア**に残っている 8_6 の結果は、10-27 の古い実行のまま。UI からの再実行はユーザーに任せている（ストアへの書き込みになるため）。
4. **artifact が `git_dirty=True` で記録されている過去の実行**がある。11-11 にすべてコミットしたので、今後の実行は clean な状態で行える。
5. **局所変形を本番に入れる場合**は、領域の検証を前提条件にする必要がある。誤った領域でも、既存の `common_audit` は B′ / D の変形を通す（11-13、failure_analysis.md §3.1）。
6. **UOT conservative が 6_2 で数値的に失敗する**（translation-invariant な Sinkhorn がほぼ 0 の輸送量を返す）。研究ラッパーは Affine に戻している。既存の `run_uot` は直していない。
   - 11-17 の ROI 全体（HE 827 / IF 1091）では適用された。失敗するかどうかは、入力する核の集合に依存する。
7. **本番の H&E の非剛体の逆写像には、収束のチェックがない**（`pointset_registration._inverse_fine_warp`、固定点 8 回で打ち切る）。11-17 の研究用の側では、残差を確認している。本番は直していない。
8. **手動の対応と `common_audit` の点の改善ゲート**：人が正しく修正しても、最近傍の距離が改善しなければ棄却されうる（ゲートは緩めていない）。

## 5. 次の作業（ユーザーの判断待ち）

最優先は **A1 と A8**（`v1_roadmap_recommendations.md`）。どちらも**着手前にユーザーの承認が必要**。本番の既定動作が変わり、6_2 が ACCEPTED から保留になるため。

- **A2（人の作業、A1 の前提）**：031-6 XY02 の HE と seqIF 031-6_2 が同一切片かどうかを、ユーザーまたはデータ提供者に確認する。
- **A1**：`WorkflowConfig.section_relation` を manifest の `provenance.same_section` から設定する。
  - ファイル名からの推測は「ヒント」として記録するだけにする。
  - 来歴と食い違ったら `CONFLICT` とする。
  - `UNKNOWN` と `CONFLICT` のときは、細胞レベルの自動採択を保留する。
- **A8**：回帰テストを追加する。
  - 6_2 / 8_6 の変換が 11-10 と同一であること。
  - 鏡像の負例が本番の規則で NOT_ACCEPTED になること。
- その後の作業：A3（Data Profiler を artifact に入れる）→ A4（戦略の提案）、A5（判定理由の表示）→ A6（失敗時の手動補助）、A7（再現できる実行履歴）、A9（IF チャンネルの設定化）。
- 12-01 のレビューの所感からの検討（review-informed-registration-20261201 の REPORT）。結論：8_6 では、σ≈8 µm より細かい尺度で H&E と IF は一致せず、核の対応（自動・手動）は偶然の水準。手法ではなく切片の関係が限界。候補（どれもユーザーの判断待ち、未実装）：
  - P1 一致尺度の診断：尺度ごとの NCC を、わざとずらした変換と比べ、サンプルの組ごとに核の単位のレビューに意味があるかを示す。
  - P2 構造（隙間・血管腔）に基づく、σ≥8 µm のなめらかな局所補正。評価は、構造のランドマークを使わずに残して行う。
  - P3 隣接切片では、核の 1 対 1 の対応ではなく、構造のランドマークと領域の対応でレビューする。
  - 切片の厚み・間隔のデータ（ユーザーの手元。現在は保留）で、核が共有される割合の予測と照らし合わせる。
- 12-01 の作業からの候補（cell-review-visualization-20261201 の REPORT §7）：
  - ユーザーが開発サーバー 8511 で見やすさを確認する。
    - マーカーの大きさ・位置・色
    - 輪郭の初期値（核 0.85 / 2.0 px、細胞 0.90 / 2.5 px）
    - 画像優先レイアウトの判定バーが細胞を隠しすぎないか
  - Enter（次の未レビュー核）が、対応を解除しただけの核を飛ばす点（進捗では未レビューに数える）。必要なら、ナビゲーションの規則を変えるかをユーザーが判断する。
- 11-25 の作業からの候補（cell-review-ui-operation-20261125 の REPORT §5）：
  - ユーザーが開発サーバー 8511 で操作感を確認する。
    - 連続レビューの速さ
    - 60 µm への拡大が適切か
    - 固定表示の判定パネルの見え方
  - 実際のブラウザでの未確認の項目：Firefox・Safari・Windows のブラウザ、Explorer の全体のページ、左右比較の中で押したキーの転送。
- 11-18 細胞全体のセグメンテーションからの候補（whole-cell-segmentation-20261118 の REPORT §6〜7）：
  - Mesmer：`DEEPCELL_ACCESS_TOKEN` の取得（利用規約への同意が必要なのでユーザーの判断）。取得後は `run_mesmer.py all` → `evaluate.py` で比較に加わる。
  - `manual_eval/template.csv`（380 細胞）に人が記入し、`score.py` で方式ごとの正否を求める（現在、精度の数値はない）。
  - H&E の細胞輪郭（汎用モデルでは失敗）。案：IF の輪郭を変形して教師にし、H&E 用に微調整（別切片なので教師の質に限界）。
  - 細胞の特徴（面積・核/細胞比・接触）は、H&E 側の輪郭と人のレビューが揃うまで Graph/UOT に入れない。
- 11-18 の作業からの候補（REPORT §7〜8）：
  - 実データで人のレビューを行い（2 人で一致を見る）、`review_metrics` で B2 の matched の精度と未対応の率を求める → UOT のコスト・採否の判定の見直し。
  - IF 核を起点とした判定（H&E に核がない）。大きな ROI での輪郭のタイルごとの読み込み。
  - 6_2 の H&E の StarDist の検出漏れ・淡い領域の誤検出（図で確認）。
- 11-17 の作業からの候補（REPORT §8）：
  - 実際のブラウザでのクリック操作の確認：11-25 に、ヘッドレス Chromium で自動確認した（cell-review-ui-operation-20261125）。
  - 人による実データのレビューと、独立のランドマークでの評価。
  - 隣接切片で使える、核以外のアンカー。
  - 自動推定を Slurm で非同期に実行する。
- 11-13 の研究からの候補（どれも承認待ち、優先度は低い）：
  - C1 の候補生成の再現率を上げる（K30 の結果は 11-13 の REPORT §4）。
  - B2 アンカーの局所変形を、領域の検証後、同一切片に限って条件付きで使う研究。
- 外部検証には新しいデータが必要（仕様は `v1_roadmap_recommendations.md` の「必要なデータ」）。データが届いたら、`data_profiler_spec.md` の §5 の手順と、`benchmark_runner.py` / `collect.py` で再実行できる。

## 6. 作業のルール（必ず守る）

### ユーザーとのやりとり
- 進捗報告やユーザーへの返信は**日本語**で書く。ファイル名、コマンド、指標名は英語のままでよい。
- 本番の既定動作を変える変更、ストア（`research.sqlite`）への書き込み、データの削除は、事前にユーザーの承認を得る。

### Git
- **タスクが終わるたびに commit と push** を行う（`origin feature/gpu-slurm`）。作業の途中では push しない。`main` には、ユーザーに確認せずに push しない。
- 含めるもの：コード、テスト、レポート、5 MB 未満の小さな成果物（.py/.md/.csv/.json/.png/.svg/.sbatch）。
- 除外するもの（`.gitignore` に設定済み）：`analysis/**/cache/`、`*.npz`、`*.npy`、`*.tif*`、`*.sqlite`、5 MB 以上のファイル、`runs/`。
- `gh` はインストールされていない。ssh での push はできる。
- git の stash はほかの worktree と共有されている。`git stash` / `git stash pop` をそのまま使わない。

### 研究の進め方
- 新しい研究は `analysis/<テーマ>-YYYYMMDD/` に作る。`REPORT.md` を書き、判定の規則は**実行前に固定する**（例：`PRESPECIFIED_RULE.md`、`protocol.md`、`baseline_manifest.json`）。
- **過去の analysis ディレクトリは上書きしない**。訂正は新しいレポートか `sample_provenance.md` に書く。
- 結果を「正しい」と判定する基準（例：probe 距離 ≤100 µm）は、実行前に決めてコードに書く。

### 計算環境
- 重い計算は Slurm で実行する（パーティション `mib-dbia`）。ゲートウェイで動かすのは軽い確認だけ。
- 計算ノードからは `/tmp` が見えない。結果は srun の標準出力か、共有ディスク上に保存する。
- Python：`/mnt/mib-dbia08_1/users/noa.ganeko/miniconda3/envs/cell-rg/bin/python`
- エンジンの実行は遅い：1 ジョブあたり 25〜54 分（4 CPU）。Slurm の配列ジョブは `%8` で同時実行数を制限する。
- テスト：`pytest tests` で実行する。リポジトリのルートでは実行しない（`analysis/` にテストのような名前のスクリプトがある）。
  - GPU parity テスト 2 件は、`--gres=gpu:1` がないと失敗する（`CUDA_VISIBLE_DEVICES` が未設定になるため。コードの問題ではない）。
  - 例：`analysis/adaptive-registration-validation-20261111/pytest.sbatch`

### Explorer（開発サーバー）
- `analysis/e0x-difficulty-and-web-integration-20261020/dev_server.sh start|stop|status 8511`
- コードを変えたら `stop` → `start` で反映する（file watcher は無効）。
- ユーザーの PC からは、ゲートウェイのホスト名を解決できない。IP を指定して SSH でポート転送している（`ssh -N -L 8511:127.0.0.1:8511 <user>@<gateway の IP>`。IP はユーザーに確認する）。「サーバーが止まった」と言われたら、まず `status` を確認する。多くの場合、原因はポート転送が切れたこと。
- E2E テスト用の Playwright 環境は、古いセッションの scratchpad にあった。消えている可能性がある。

## 7. 研究の履歴

| 日付 | ディレクトリ（`analysis/`） | 要点 |
|---|---|---|
| 09-08 | （`docs/WORKFLOW_C_SWEEP*.md`） | Workflow C の GPU パラメータ掃引、Slurm worker |
| 09-11〜10-15 | `uot-adoption-validation-20260911`、`contextual-*-20261008`、`affine-*-2026101x`、`graph-matching-*`、`real-*-2026101x` | 点群による位置合わせ（UOT、グラフマッチング、A2 affine）の検証 |
| 10-19 | `optional-image-assisted-registration-20261019`、`he-stardist-seqif-registration-20261019` | 点群のみ（E0x、サイズを考慮した探索）が優先。8_6 は未解決（HE が 031-7） |
| 10-20〜22 | `e0x-difficulty-and-web-integration-20261020` | 合成データの難易度掃引（132 ケース、誤採択 0）。Registration Explorer の UI と手動調整。**6_2 は別切片（ユーザー訂正）** |
| 10-22 | `workflow-c-unification-and-registration-review-20261022` | 共通エンジン `src/registration_core`、SQLite の研究ストア、Explorer の研究環境。6_2 ACCEPTED、8_6 は C1 で NOT_ACCEPTED |
| 10-27 | `real-image-localization-failure-audit-20261027` | 8_6 の失敗原因は、核に支配された IF の特徴。`occ+cleft` を既定にした（core 1.1）。参照変換の UI。ユーザーがランドマークを 8 点登録 |
| 11-10 | `landmark-reference-failure-analysis-20261110` | 核の C3 規則は隣接切片に使えない。象限チェックで 8_6 → TISSUE_LEVEL（core 1.2） |
| 11-11 | `adaptive-registration-validation-20261111` | 未使用データ 0 件。派生ケース 16 件でのストレステスト。鏡像のリスクと、6_2 の CONFLICT を発見。適応型レジストレーションの設計と v1.0 のロードマップ。初めて GitHub に push（`e79a8ac`..`82f1376`） |
| 11-13 | — | この引き継ぎ文書を作成 |
| 11-13 | `region-cell-matching-20261113` | C1 の上位 k 候補を Graph/UOT/B2 で再評価：救済はほぼない（候補生成がボトルネック）。B2 アンカーの局所変形は、合成データでは最良だが、変形が小さいときや誤った領域では危険。研究用コードは `src/registration_research/`、Explorer の研究タブは既定で無効 |
| 11-17 | `cell-review-explorer-20261117` | Explorer の研究タブ「細胞対応レビュー（研究）」（既定で無効）：核対応の上位 5 候補、手動レビュー（支持・除外・変更・追加・未確定・取り消し・やり直し、版ごとの保存）、Affine／自動推定＋RBF／手動修正後＋RBF／UOT の変位場、H&E 画像の逆写像（収束を確認）、出力。既存のテストはすべて同じ結果、新しいテストは 24 件。11-18：レビューの画像表示モード（RGB／核強調）を Viewer の `regx-hem`/`regx-ifm` と共有し、既定を RGB にした（テストは 25 件） |
| 11-18 | `cell-review-annotation-20261118` | Cell Review：既存のGeoJSONの核輪郭（IDで結合・整合性を検査）、H&E と IF の左右比較（未変形）、人のレビュー状態（対応確認／未特定／非観測／判断不能を、アルゴリズムの状態とは別に保存）、補助タグ、評価用の表と集計。推定・変形・Workflow C/D は変更なし。tests_cra 15+1 |
| 11-18 | `whole-cell-segmentation-20261118` | 細胞全体のセグメンテーション（ROI 比較：S0 既存の核／S1 Cellpose-SAM／S2 Mesmer（重みのトークンがなく未実行）／S3 核シードの Watershed と Voronoi（基準線））。IF は cpsam＋G+R の膜代用で心筋細胞の外形を取れた（8_6 概ね妥当、6_2 部分的、間質の細胞は取れない）。H&E は全方式失敗（核しか取れない）。IF 切片全体の結果を Cell Review に研究表示（既定オフ、破線、独立の切替、方式の選択と使えない理由、判定に `cell` 記録＝schema /3）。核輪郭・推定・変形・Workflow C/D は変更なし。tests_wcs 11+1 |
| 11-25 | `cell-review-ui-operation-20261125` | Cell Review の操作の改善（UI のみ）。次のとおり。<br>- モードを切り替えずに、左クリックで H&E 核を選択して拡大（初回は 60 µm、その後はユーザーの倍率を保つ）、ドラッグで移動。<br>- 候補の輪のクリックで比較する候補を変更、Shift+クリックで任意の IF 核。<br>- 判定パネルは横の列に固定表示。キー 1〜4／Enter／Ctrl+Z／Ctrl+Y／Esc。テキスト入力中と別のタブでは無効。表示中の核にだけ記録し、`Review.apply` を通す。<br>- 選択だけが変わったときは、ビューアを再起動せずに描き直す（`view_key` を追加）。左右比較はズームとパンを保持し、右の枠は比較中の候補を中心にする。<br>- 確認：変更してはいけない 65 ファイルは HEAD と同一、既存のテストはすべて同じ結果。実際のブラウザ（Chromium、dpr 1・2）で 36/36、tests_cro は 9 件 |
| 12-01 | `cell-review-visualization-20261201` | Cell Review の表示の改善（UI のみ）。次のとおり。<br>- 画像優先レイアウト：ビューアを横幅いっぱい（幅 778→1488 px、高さ 700 px）。表示設定は半透明で折りたためるパネル、画像の上にツールバー、画像の下端に判定バー（キーと同じイベント）。左右比較は枠の高さ 540 px。レイアウトは localStorage に保存し、切り替えても選択・倍率・中心・比較中の候補を保つ。<br>- レビュー済みマーカー：✓ ? − ! を `Review.verdicts()` の 4 判定だけから付ける（自動 matched、解除のみ、選択だけでは付けない）。IF 側には対応先を示す □✓。表示設定は、表示／非表示、レビュー済みを薄く、未レビューを強調、未レビューのみ。LOD とカリングあり。<br>- 進捗：現在有効な判定のある核の数（同じ核は 1 回）と、4 種類の件数。<br>- 輪郭：核（0.85 / 2.0 px）と細胞（0.90 / 2.5 px）を別々に設定、縁取りの切り替え、CSS px × dpr。古い 1 つの濃さの設定から移行。<br>- 確認：変えてはいけない 62 ファイルは HEAD と同一、既存のテストはすべて同じ結果。実際のブラウザで新機能 25/25（dpr 1・2）、26/26（細胞）、画像なし 6/6×3、11-25 の回帰 36/36×3＋4/4。tests_crv は 10 件 |
| 12-01 | `review-informed-registration-20261201` | ユーザーのレビュー（8_6、41 核：対応確認 23、判断不能 16、非観測 2）の所感を検証した（読み取りのみの解析）。<br>- 対応確認の組のずれ（中央値 11.6 µm）は、ROI 内のすべての核について、一番近い IF 核までの距離（11.6 µm）と同じ。23 組のうち 17 組は一番近い核を選んでいた。ずれに空間的なまとまりはない。<br>- 血管・大きな空間までの距離は、判定の種類とも、自動推定の指標とも関係がなかった。<br>- 尺度ごとの NCC：6_2（対照、同じ染色）は 1 µm でも、わざとずらした変換の 3 倍以上。8_6 は σ≥8 µm でだけ、わざとずらした変換を上回る。核が 3 µm 以内にある割合は 0.04 で、偶然（0.04）と同じ。<br>- 隙間の地図で求めた筋束の大きさのずれ（約 13 µm）には、まとまりがある。ただし、情報のある窓は 15/64 だけ<br>→ 改善案 P1〜P3（§5） |
