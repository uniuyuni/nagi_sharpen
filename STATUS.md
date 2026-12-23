# STATUS — nagi_sharpen

開発は停止中。リポジトリ: https://github.com/uniuyuni/nagi_sharpen (`main` = `fa08572`、origin と一致、未 push・stash なし)。

## 2026-12-23 ディスク整理

リポジトリにないもの(すべて `.gitignore` 対象)を区分し、ユーザー承認のうえ
`~/.Trash/nagi_sharpen_cleanup_20261223/` へ移した(約 941 MB、ゴミ箱を空にすると約 0.87 GB 空く。`.pixi` は一部クローンを含むため下限)。

移したもの:
- `.pixi/`(842 MB)— 作り直せる
- `__pycache__/` ×4、`.pytest_cache/` — キャッシュ
- `data/`、`outputs/` — 空フォルダ(DPDD は整理前にすでに消えていた)
- `nagi_sharpen/checkpoints/*.pt` 9 件(約 99 MB)— Hugging Face `uniuyuni/nagi_sharpen` と sha256 が全件一致することを確認してから移した。`MANIFEST.json`(git 管理)は残した

残したもの(取り直せないため、合計約 40 MB):
- `samples/DSCF1731.JPG`、`DSCF3093.JPG` — 自作写真。`~/Pictures/500px/portraits/DSCF3093.jpg` は中身が別物で、原本がほかにあるかは未確認
- `reports/final/`、`reports/eval/`、`reports/inspect/` — 比較画像・評価結果

## 再開するときの手順

```bash
pixi install
pixi run hf download uniuyuni/nagi_sharpen --include "*.pt" --local-dir nagi_sharpen/checkpoints
```
期待する sha256 は Hugging Face の LFS 情報(=`MANIFEST.json`)のとおり。
DPDD(学習用、全量 約 16 GB)が要るなら `docs/DATASETS.md` の手順で取得する(取得元 `JacobLinCool/DPDD`、2026-12-23 に応答を確認)。
