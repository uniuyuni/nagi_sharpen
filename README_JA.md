# nagi_sharpen

`nagi_sharpen` は、PyTorchベースのメモリ使用量に上限を設けたタイル分割方式のデフォーカス(ソフトフォーカス)復元ツールです。小さな復元モデルを画像をタイルに分割して1枚ずつ処理し、重なり部分をブレンド、さらに画像全体を使ったリファレンスガイドを併用することで、任意の解像度のピンボケ写真を、GPU/アクセラレータのメモリに画像全体を載せることなく復元できます。

主な構成要素:

- コンパクトなCNN復元モデル(`nagi_sharpen.models`)。厳選されたチェックポイントは [Hugging Face](https://huggingface.co/uniuyuni/nagi_sharpen) で配布しています([モデルのチェックポイント](#モデルのチェックポイント)を参照)。
- タイル分割推論パイプライン(`nagi_sharpen.tile_inference.DeblurPipeline`)。タイル分割、ブレンド、カラートランスファーに加え、ディテールブースト・ローカルコントラスト・デフォーカスマップによるゲーティング・花びら/エッジ向けプリセットなど、任意の推論時リファインメントを扱います。
- チェックポイントとチューニング済みの `DeblurConfig` をひとまとめにした名前付きプリセット(`nagi_sharpen.presets`)。
- 写真が復元を必要とするかを素早く判定するためのブラー検出ヒューリスティック(`nagi_sharpen.blur_detection`)。

現在推奨されているプリセットは[docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md)を、それらの背景にある学習の経緯は[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)を参照してください。

## セットアップ

要件: Python 3.10以上、PyTorch 2.0以上。

[pixi](https://pixi.sh) を使う場合(推奨 — Python環境とタスクをまとめて管理できます):

```bash
pixi install
pixi run test
```

通常のpipを使う場合:

```bash
pip install -e .
```

オプションの追加パッケージ:

```bash
pip install -e ".[fastio]"  # 大きな画像の高速I/O用のpyvips
pip install -e ".[vision]"  # ブラー指標の追加バックエンド用のopencv-python
pip install -e ".[data]"    # データセットダウンロードツール用のdatasets/huggingface-hub/tqdm
pip install -e ".[test]"    # pytest
```

## モデルのチェックポイント

学習済みの重みはこのリポジトリには**含まれていません**。Hugging Face Hub の
[uniuyuni/nagi_sharpen](https://huggingface.co/uniuyuni/nagi_sharpen) に置いてあります。
モデルを使うコマンドを実行する前に、`nagi_sharpen/checkpoints/` へダウンロードしてください:

```bash
pip install huggingface-hub  # または: pip install -e ".[data]"
hf download uniuyuni/nagi_sharpen --include "*.pt" --local-dir nagi_sharpen/checkpoints
```

Pythonから取得する場合:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "uniuyuni/nagi_sharpen",
    allow_patterns=["*.pt", "MANIFEST.json"],
    local_dir="nagi_sharpen/checkpoints",
)
```

全部(合計約103MB)ではなく推奨チェックポイントだけを取得する場合:

```bash
hf download uniuyuni/nagi_sharpen nagi_sharpen_stage15_guarded_refine.pt \
    --local-dir nagi_sharpen/checkpoints
```

各チェックポイントの用途は同リポジトリの `MANIFEST.json` に記載しています。
プリセットとの対応は [docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) を参照してください。

## コマンドラインからの使い方

本パッケージは `nagi-sharpen` コンソールスクリプトをインストールします。`python -m nagi_sharpen` としてモジュール実行することもできます:

```bash
nagi-sharpen <command> ...
# 上記は以下と同等:
pixi run python -m nagi_sharpen <command> ...
```

サブコマンド一覧:

| コマンド | 用途 |
| --- | --- |
| `detect` | 写真のブラーを検出し、JSON形式のブラーレポートを出力する。 |
| `deblur` | タイル分割PyTorch推論でソフトフォーカス/デフォーカスのブラーを復元する。 |
| `train` | 合成データまたはペアデータからデフォーカス復元モデルを学習する。 |
| `evaluate` | RealBlurまたは任意のペアデータでPSNRを評価する。 |
| `inspect` | Ground truthなしで大きな画像を診断する。 |

各サブコマンドの全オプション一覧は `nagi-sharpen <command> --help` で確認できます。

ブラー検出:

```bash
pixi run python -m nagi_sharpen detect samples/DSCF3093.JPG --sample-max-size 512
```

名前付きプリセットで写真を復元:

```bash
pixi run python -m nagi_sharpen deblur samples/DSCF3093.JPG outputs/preview.jpg \
  --preset stage15 \
  --output-transfer srgb
```

`stage15` は一般的な写真向けの現在のデフォルト推奨プリセットです。`stage15-petal-natural` は花や柔らかい花びらのエッジ向けにチューニングされたオプトインのバリエーションです。より強い目視レビュー専用プリセットや実験的プリセットを含む全プリセット一覧は[docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md)を参照してください。

その他のツールもコンソールスクリプトまたは `python -m` から利用できます:

```bash
nagi-sharpen-download dpdd data/DPDD --splits train val test        # データセットのエクスポート。docs/DATASETS.md参照
nagi-sharpen-evaluate data/DPDD --dataset dpdd --split validation    # ペアデータによるPSNR評価
nagi-sharpen-inspect photo.jpg --output-dir reports/inspect          # Ground truthなしの診断
nagi-sharpen-select-checkpoints data/DPDD --weights ckpt1.pt ckpt2.pt  # パイプライン検証によるチェックポイントのランク付け
nagi-sharpen-contact-sheet input.jpg output.jpg                     # 通常/強めの比較シート
pixi run python -m nagi_sharpen.tools.preset_compare input.jpg output.jpg --preset stage15 --preset stage15-petal-natural
pixi run python -m nagi_sharpen.tools.evaluate_synthetic_defocus --help
```

## APIからの使い方

簡単なブラーチェック:

```python
from nagi_sharpen import detect_blur

report = detect_blur("photo.jpg", sample_max_size=2048)
print(report.blur_score, report.is_blurry)
```

名前付きプリセットでファイルを復元:

```python
from nagi_sharpen.presets import load_preset
from nagi_sharpen.tile_inference import DeblurPipeline

config, weights = load_preset("stage15")
pipeline = DeblurPipeline(config)
report = pipeline.run("photo.jpg", "restored.jpg", weights=weights)
```

プリセットを使わず、手動で構築したconfigでファイルを復元:

```python
from nagi_sharpen import DeblurConfig, DeblurPipeline

config = DeblurConfig(device="auto", input_transfer="srgb", output_transfer="srgb")
pipeline = DeblurPipeline(config)
pipeline.run(
    "photo.jpg",
    "restored.jpg",
    weights="nagi_sharpen/checkpoints/nagi_sharpen_stage15_guarded_refine.pt",
)
```

ファイルではなく、メモリ上の `float32` 配列を `run_array()` で復元(Linear/HDRパイプライン向けなど):

```python
import numpy as np
from nagi_sharpen import DeblurConfig, DeblurPipeline

config = DeblurConfig(input_transfer="linear", output_transfer="linear")
pipeline = DeblurPipeline(config)
restored: np.ndarray = pipeline.run_array(linear_rgb_float32, weights="path/to/checkpoint.pt")
```

`input_transfer` / `output_transfer` は `"srgb"` または `"linear"` を受け付け、モデルの前後でのガンマのデコード/エンコードを制御します。float32のLinear/HDRデータを扱う場合は両方を `"linear"` に、通常の8bit sRGB画像ファイルを読み書きする場合は `"srgb"` にしてください。

`DeblurConfig` はタイル分割の制御(`tile_size`、`overlap`、`context`、`device`、`gpu_memory_mb`)に加え、多数のオプションの推論時リファインメント(`detail_boost_*`、`local_contrast_*`、`defocus_map_*`、`petal_*`、`expression_detail_*` など)も公開しています。全フィールドの一覧は `nagi_sharpen/tile_inference.py` を参照するか、`load_preset()` でプリセットから始めて `dataclasses.replace()` で個別のフィールドを上書きしてください。

## 開発用コマンド

```bash
pixi install
pixi run compile
pixi run test
pixi run check-mps
```

## 関連ドキュメント

- [docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) — 現在推奨されているプリセット。
- [docs/DATASETS.md](docs/DATASETS.md) — DPDDデータセットのエクスポートと学習のエントリポイント。
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — 各ステージの背景にある学習・実験の履歴。
- [docs/ARTIFACTS.md](docs/ARTIFACTS.md) / [docs/CLEANUP_CANDIDATES.md](docs/CLEANUP_CANDIDATES.md) — 生成物のレイアウトと保持方針。
- [README.md](README.md) — 本ドキュメントの英語版。

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。ソースコード・配布チェックポイントとも
商用利用が可能です。

### 謝辞

チェックポイントは **DPDD** データセット(Abuolaim & Brown, *Defocus Deblurring Using
Dual-Pixel Data*, ECCV 2020 / MITライセンス)と、その sharp target から生成した合成ボケを
用いて学習しています。研究で本プロジェクトを利用する場合は、DPDD論文もあわせて引用して
ください:

```bibtex
@inproceedings{abuolaim2020defocus,
  title     = {Defocus Deblurring Using Dual-Pixel Data},
  author    = {Abuolaim, Abdullah and Brown, Michael S.},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2020}
}
```
