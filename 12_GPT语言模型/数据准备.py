"""构建预训练 / 微调语料与字符级词表。

产出（默认写到本目录的 data/ 下）：
    pretrain.txt       预训练语料：深度学习讲义（中文教材正文）+ 周杰伦歌词
    finetune_code.txt  微调语料：本仓库 01~10 章的 Python 源码（代码补全任务）
    tokenizer.json     字符级词表（在两者并集上构建，保证代码字符也在词表内）
    meta.json          语料统计信息

用法：python 数据准备.py            （默认使用内置的本地语料路径）
      python 数据准备.py --root <目录>  （把产物写到别处，便于先做冒烟测试）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data import clean_markdown, corpus_stats, normalize_text, read_corpus  # noqa: E402
from src.tokenizer import CharTokenizer  # noqa: E402
from src.trainer import Paths  # noqa: E402
from src.utils import save_json  # noqa: E402

# 本机已有的本地语料（找不到时脚本会跳过并给出提示）
DEFAULT_NOTE_DIRS = [
    Path(r"D:\01_作业资料\03_演示文稿\深度学习课件\md"),          # 5 篇章节讲义
    Path(r"D:\01_作业资料\03_演示文稿\深度学习课件\课堂笔记"),      # day01~day06 课堂笔记
]
DEFAULT_LYRICS = Path(r"D:\03_Dev\02_Python\深度学习\09_RNN\案例_生成杰伦歌词\data\jaychou_lyrics.txt")
SKIP_DIRS = {".venv", "__pycache__", ".git", ".idea", "node_modules", "model", "data", "logs", "images"}


def collect_notes(note_dir: Path) -> list[Path]:
    """收集讲义 Markdown（按文件名排序，保证可复现）。"""
    if not note_dir.exists():
        return []
    return sorted(note_dir.rglob("*.md"))


def collect_code(repo_root: Path) -> list[Path]:
    """收集仓库里 01~10 章的 Python 源码（排除本章和各类缓存目录）。"""
    files: list[Path] = []
    for p in sorted(repo_root.rglob("*.py")):
        parts = p.relative_to(repo_root).parts
        if any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        if parts[0].startswith("11_"):        # 不把本章代码喂给模型，保持“下游新代码”的语义
            continue
        files.append(p)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 GPT 项目所需的语料与词表")
    parser.add_argument("--root", default=None, help="输出根目录（默认本章目录）")
    parser.add_argument("--note-dir", nargs="+", default=[str(p) for p in DEFAULT_NOTE_DIRS],
                        help="深度学习讲义目录（可给多个）")
    parser.add_argument("--lyrics", default=str(DEFAULT_LYRICS), help="歌词语料文件")
    parser.add_argument("--min-freq", type=int, default=1, help="字符最小出现次数（低于则归入 <unk>）")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例（仅记录到 meta）")
    args = parser.parse_args()

    paths = Paths(args.root).ensure()
    repo_root = Paths().root.parent          # 例：D:\03_Dev\02_Python\深度学习

    # ------------------------------------------------------------ 1) 预训练语料
    note_files = sorted({p for d in args.note_dir for p in collect_notes(Path(d))})
    lyrics_file = Path(args.lyrics)
    parts = []
    if note_files:
        note_text = read_corpus(note_files, cleaner=clean_markdown)
        parts.append(note_text)
        print(f"[预训练] 讲义 {len(note_files)} 个文件，{len(note_text):,} 字符")
    else:
        print(f"[预训练] 未找到讲义目录 {args.note_dir}，跳过")
    if lyrics_file.exists():
        lyric_text = normalize_text(lyrics_file.read_text(encoding="utf-8", errors="ignore"))
        parts.append(lyric_text)
        print(f"[预训练] 歌词 {lyrics_file.name}，{len(lyric_text):,} 字符")
        # 单独存一份歌词，供「歌词生成」这个下游微调任务使用
        (paths.data / "lyrics.txt").write_text(lyric_text, encoding="utf-8")
        print(f"[微调] 歌词语料 {len(lyric_text):,} 字符（任务：歌词生成 poetry generation）")
    else:
        print(f"[预训练] 未找到歌词文件 {lyrics_file}，跳过")
        lyric_text = ""
    pretrain_text = normalize_text("\n\n".join(parts))
    if len(pretrain_text) < 10_000:
        print("[预训练] 可用语料过少，请检查 --note-dir / --lyrics 路径")
    (paths.data / "pretrain.txt").write_text(pretrain_text, encoding="utf-8")

    # ------------------------------------------------------------ 2) 微调语料
    code_files = collect_code(repo_root)
    code_chunks = []
    for p in code_files:
        code_chunks.append(f"# ===== {p.relative_to(repo_root).as_posix()} =====\n"
                           + p.read_text(encoding="utf-8", errors="ignore"))
    code_text = normalize_text("\n\n".join(code_chunks))
    (paths.data / "finetune_code.txt").write_text(code_text, encoding="utf-8")
    print(f"[微调] {len(code_files)} 个 Python 文件，{len(code_text):,} 字符（代码补全任务）")

    # ------------------------------------------------------------ 3) 词表
    tokenizer = CharTokenizer.train([pretrain_text, code_text], min_freq=args.min_freq, verbose=True)
    tokenizer.save(paths.data / "tokenizer.json")

    # ------------------------------------------------------------ 4) 元信息
    meta = {
        "pretrain": {"file": "pretrain.txt", **corpus_stats(pretrain_text),
                     "sources": [str(p) for p in note_files] + ([str(lyrics_file)] if lyrics_file.exists() else [])},
        "finetune": {"file": "finetune_code.txt", **corpus_stats(code_text),
                     "files": [str(p.relative_to(repo_root)) for p in code_files]},
        "finetune_lyrics": {"file": "lyrics.txt", **corpus_stats(lyric_text)},
        "tokenizer": {"type": "char", "vocab_size": tokenizer.vocab_size, "min_freq": args.min_freq},
        "val_ratio": args.val_ratio,
    }
    save_json(meta, paths.data / "meta.json")

    print("\n" + "=" * 70)
    print(f"词表大小：{tokenizer.vocab_size}")
    print(f"预训练语料：{len(pretrain_text):,} 字符（{pretrain_text.count(chr(10)):,} 行）")
    print(f"微调语料  ：{len(code_text):,} 字符")
    print(f"输出目录  ：{paths.data}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
