"""清洗 data/lyrics 下的歌词: 把"唱不出来"的行全部删掉。

会删的内容（都能在现有语料里找到实例）:
    标题行       Susan说 - 陶喆 (David Zee Tao)
    制作名单     监：Edward Chan/Charles Lee/方大同
                 弦乐编曲：The Benjamin Wright "String" Orchestra
                 混音助理工程师：Daniela Rivera / 鼓和钢琴：Soulboy
    字段单词行   词 / 曲 / 编曲 / 鼓 / 制作协力 / /
    LRC 残留     [ti:花田错 (Sony Ericsson W900i 广告主题曲)] / [00:12.34]
    括号注记     （电视剧《XXX》主题曲）
    英文名       David Zee Tao / Khalil Fong / Michael / the
    版权声明     未经著作权人许可…禁止用于人工智能(AI)的训练…违者必究
    站点水印     QQ音乐 / 网易云 / www.xxx.com
    纯符号/数字   -  /  …  123  12:34
    歌手名标记   周杰伦 周杰伦

用法:
    python 清洗歌词.py                          # 原地清洗, 首次自动备份到 data/lyrics_backup
    python 清洗歌词.py --dry-run --show 5       # 只预览: 统计 + 每类被删样例, 不改文件
    python 清洗歌词.py --out-dir data/lyrics_clean   # 写到新目录, 原文件不动
    python 清洗歌词.py --dedupe                 # 顺便删掉完全重复的行(副歌复读)

注意: 改了语料必须重建词表并重训, 否则 model/*.pth 和 data/vocab.json 里还是旧词:
    python pretrain.py --max-vocab 12000 --window 128 --stride 64 ...
    python finetune.py --window 128 --stride 64 --freeze-layers 2 ...
"""

import argparse
import glob
import os
import re
import shutil
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "data", "lyrics")
DEFAULT_BACKUP = os.path.join(HERE, "data", "lyrics_backup")

# ---------------------------------------------------------------- 正则规则
_LRC_TAG = re.compile(r"\[[^\]]{0,40}\]")                       # [00:12.34] [ti:xx] [Chorus]
_BRACKET_ONLY = re.compile(r"^[\(（\[【][^)）\]】]{0,60}[\)）\]】]$")   # 整行都是括号注记
_DASH_SPLIT = re.compile(r"\s+[-–—－]\s+")                      # 歌名 - 歌手
_TITLE_PAREN = re.compile(r"^.{1,30}[\(（][^)）]{0,40}[A-Za-z][^)）]{0,40}[\)）]$")

_CREDIT_STRONG = ("作词", "作曲", "编曲", "填词", "制作", "监制", "出品", "发行", "录音",
                  "录制", "混音", "母带", "吉他", "贝斯", "低音", "键盘", "钢琴", "弦乐",
                  "和声", "统筹", "策划", "企划", "演唱", "原唱", "翻唱", "后期", "封面",
                  "文案", "工程师", "助理", "总监", "编辑", "编程", "协力", "中文词",
                  "外文词", "op", "sp", "studio", "lyric", "compos", "arrang", "produc",
                  "music", "vocal", "mix", "master")
_CREDIT_SHORT = {"词", "曲", "鼓", "监"}

# 关键字(可带 English 后缀)紧跟冒号: 编曲： / 词Lyrics by： / 曲Composed by： / by：
_CREDIT_INLINE = re.compile(
    r"(?:作词|作曲|编曲|填词|制作人?|监制|出品人?|发行|录音师?|混音师?|母带|吉他|贝斯|"
    r"低音吉他|鼓|键盘|钢琴|弦乐|和声|统筹|策划|企划|演唱|原唱|翻唱|后期|封面|文案|"
    r"工程师|协力|中文词|外文词|词|曲|OP|SP|Lyricist|Composer|Arranger|Producer|by)"
    r"\s*(?:by|Lyrics|Composed|Arranged|Produced)?\s*[:：]", re.I)

# 整行只有一个制作字段
_CREDIT_ONLY = re.compile(
    r"^[\s/、·]*(" + "|".join(["作词", "作曲", "编曲", "填词", "词", "曲", "制作人",
                                 "制作协力", "监制", "监", "出品", "发行", "录音", "混音",
                                 "母带", "吉他", "贝斯", "鼓", "键盘", "和声", "统筹",
                                 "策划", "企划", "演唱", "翻唱", "OP", "SP"]) +
    r")[\s/、·]*$", re.I)

# 没有冒号的英文制作署名: Produced by David / Lyrics: xxx / © / ℗
_CREDIT_EN = re.compile(r"℗|©|\b(?:Lyrics?|Composed|Arranged|Produced?|Producer|Composer|"
                        r"Lyricist|Arranger|Mixing|Mastering|Vocal|Copyright)\b", re.I)

_DECLARATION = re.compile(r"著作权|版权所有|版权归|未经授权|严禁以任何方式|违者必究|"
                          r"人工智能|AI[\)）]")
_WATERMARK = re.compile(r"QQ音乐|网易云|酷狗|酷我|虾米|5nd|歌词制作|歌词上传|上传者|"
                        r"www\.|https?://|纯音乐|没有填词|暂无歌词|请您欣赏|该歌曲暂无", re.I)

_ASCII_ONLY = re.compile(r"^[\x20-\x7e]+$")
_SYMBOL_ONLY = re.compile(r"^[\W_]+$")
_DIGIT_ONLY = re.compile(r"^[\d\s:：.,\-]+$")
_MULTI_SPACE = re.compile(r"\s{2,}")
_SUSPECT = re.compile(r"编曲|作曲|作词|制作人|监制|出品人?|录音师?|混音师?|母带|"
                      r"Lyrics by|Composed by|Arranged by", re.I)

# 合法的英文语气词/和声词, 不当作"英文名"删掉
_ASCII_OK = {"yeah", "yeh", "ya", "oh", "ooh", "woo", "woah", "whoa", "hey", "baby",
             "babe", "no", "yes", "la", "na", "ha", "da", "du", "ah", "eh", "ay",
             "hmm", "mmm", "uh", "come", "on", "go", "so", "and", "the", "a", "i",
             "you", "me", "my", "we", "it", "do", "love"}


def _is_credit_head(line):
    """冒号左边是制作字段: 弦乐总监：/ 混音助理工程师：/ 额外编程："""
    head, sep, _ = line.replace("：", ":").partition(":")
    if not sep:
        return False
    head = head.strip()
    if not head:
        return False
    if head in _CREDIT_SHORT:                 # 词：/ 曲：/ 鼓：/ 监：
        return True
    if len(head) > 14:
        return False
    low = head.lower()
    return any(k in low for k in _CREDIT_STRONG)


def _is_english_noise(line):
    """纯 ASCII 行里, 哪些是英文名/标注, 哪些是真正的英文歌词"""
    words = [w.strip(".,!?'\"()[]") for w in line.split()]
    words = [w for w in words if w]
    if not words:
        return True
    if all(w.lower() in _ASCII_OK for w in words):
        return False                          # Yeah / Na na na / Oh yeah
    if len(words) == 1:
        return True                           # David / Michael / the / by
    return len(words) <= 3 and all(w[:1].isupper() or w.isdigit() for w in words)


def clean_line(raw, singer="", min_len=2):
    """返回 (清洗后的行, 丢弃原因); 保留时原因为 None"""
    line = _LRC_TAG.sub("", raw)
    line = line.replace("\u3000", " ").replace("\ufeff", "").strip()
    line = _MULTI_SPACE.sub(" ", line)

    if not line:
        return "", "空行/只有LRC标签"
    if _BRACKET_ONLY.match(line):
        return "", "括号注记"
    core = re.sub(r"[\W_]+", "", line)
    if singer and core in (singer, singer * 2, singer * 3):
        return "", "歌手名标记"
    if singer and len(line) <= 45 and _DASH_SPLIT.search(line) and singer in line:
        return "", "标题行(歌名-歌手)"
    if _TITLE_PAREN.match(line):
        return "", "标题行(英文别名/主题曲)"
    if _CREDIT_INLINE.search(line) or _is_credit_head(line) or _CREDIT_EN.search(line):
        return "", "制作/版权名单"
    if _CREDIT_ONLY.match(line):
        return "", "制作字段单词行"
    if _DECLARATION.search(line):
        return "", "版权声明"
    if _WATERMARK.search(line):
        return "", "站点水印"
    if _ASCII_ONLY.match(line) and _is_english_noise(line):
        return "", "英文名/标注"
    if _SYMBOL_ONLY.match(line):
        return "", "纯符号"
    if _DIGIT_ONLY.match(line):
        return "", "纯数字"
    if len(line) < min_len:
        return "", "太短"
    return line, None


def clean_file(path, out_path, *, dedupe=False, min_len=2, show=3, dry_run=False):
    singer = os.path.splitext(os.path.basename(path))[0]
    kept, reasons, examples, seen = [], Counter(), defaultdict(list), set()
    total = dup = 0

    with open(path, encoding="utf-8-sig", errors="ignore") as f:
        for raw in f:
            total += 1
            line, why = clean_line(raw, singer, min_len)
            if why is None:
                if line in seen:
                    dup += 1
                    if dedupe:
                        why = "重复行"
                else:
                    seen.add(line)
            if why:
                reasons[why] += 1
                if len(examples[why]) < show:
                    examples[why].append(raw.strip()[:50] or "<空行>")
                continue
            kept.append(line)

    if not dry_run:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + ("\n" if kept else ""))

    return {"path": path, "total": total, "kept": kept, "reasons": reasons,
            "examples": examples, "dup": dup}


def main():
    ap = argparse.ArgumentParser(description="清洗歌词: 删掉标题行/制作名单/英文名/LRC残留")
    ap.add_argument("--dir", default=DEFAULT_DIR, help="歌词目录或单个文件")
    ap.add_argument("--out-dir", default=None, help="输出目录(默认原地覆盖)")
    ap.add_argument("--backup-dir", default=DEFAULT_BACKUP, help="原地清洗时的备份目录")
    ap.add_argument("--dry-run", action="store_true", help="只统计, 不写文件")
    ap.add_argument("--dedupe", action="store_true", help="删除完全重复的行(副歌复读)")
    ap.add_argument("--show", type=int, default=3, help="每类原因打印几条被删样例")
    ap.add_argument("--min-len", type=int, default=2, help="保留行的最小长度")
    args = ap.parse_args()

    if os.path.isfile(args.dir):
        files = [args.dir]
        in_dir = os.path.dirname(os.path.abspath(args.dir))
    else:
        in_dir = os.path.abspath(args.dir)
        files = sorted(glob.glob(os.path.join(in_dir, "*.txt")))
    if not files:
        print(f"没有找到歌词文件: {args.dir}")
        return 1

    inplace = not args.out_dir or os.path.abspath(args.out_dir) == in_dir
    out_dir = in_dir if inplace else os.path.abspath(args.out_dir)

    if inplace and not args.dry_run:
        os.makedirs(args.backup_dir, exist_ok=True)
        copied = 0
        for p in files:
            dst = os.path.join(args.backup_dir, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy2(p, dst)
                copied += 1
        print(f"原文件已备份 {copied} 个 -> {args.backup_dir}\n")

    print(f"{'文件':<16}{'原始':>8}{'保留':>8}{'删除':>8}{'保留率':>9}   主要删除原因")
    print("-" * 92)

    results, reason_total, example_total = [], Counter(), defaultdict(list)
    for p in files:
        out_path = os.path.join(out_dir, os.path.basename(p))
        r = clean_file(p, out_path, dedupe=args.dedupe, min_len=args.min_len,
                       show=args.show, dry_run=args.dry_run)
        results.append(r)
        reason_total.update(r["reasons"])
        for k, v in r["examples"].items():
            example_total[k].extend(f"{os.path.basename(p)}: {s}" for s in v)

        n_out, removed = len(r["kept"]), r["total"] - len(r["kept"])
        top = ", ".join(f"{k}{v}" for k, v in r["reasons"].most_common(2))
        print(f"{os.path.basename(p):<16}{r['total']:>8}{n_out:>8}{removed:>8}"
              f"{n_out / max(r['total'], 1):>9.1%}   {top}")
        if not n_out:
            print(f"  [!] {os.path.basename(p)} 清洗后没有内容了, 请检查规则")

    total_in = sum(r["total"] for r in results)
    total_out = sum(len(r["kept"]) for r in results)
    total_dup = sum(r["dup"] for r in results)
    print("-" * 92)
    print(f"合计: {total_in} 行 -> {total_out} 行, 删除 {total_in - total_out} 行 "
          f"({(total_in - total_out) / max(total_in, 1):.1%})")

    if reason_total:
        print("\n删除原因统计:")
        for name, cnt in reason_total.most_common():
            sample = example_total[name][0] if example_total[name] else ""
            print(f"  {name:<16}{cnt:>7}   例: {sample}")

    if total_dup and not args.dedupe:
        print(f"\n提示: 还有 {total_dup} 行完全重复(副歌), 加 --dedupe 可一并删除")

    leftover = [l for r in results for l in r["kept"] if _SUSPECT.search(l)]
    print(f"\n残留检查: 含制作字段的行 {len(leftover)} 条")
    for line in leftover[:10]:
        print(f"  {line[:60]}")

    if args.dry_run:
        print("\n[预览模式] 没有写入任何文件")
    elif inplace:
        print(f"\n已原地清洗 {len(files)} 个文件; 原文件在 {args.backup_dir}")

    print("\n下一步(词表/权重必须重建, 否则旧词 David/编曲 还在):")
    print("  python pretrain.py --max-vocab 12000 --window 128 --stride 64 --epochs 40 --lr 8e-4")
    print("  python finetune.py --window 128 --stride 64 --lr 5e-5 --epochs 30 --freeze-layers 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())