"""从 QQ 音乐抓取指定歌手的歌词, 清洗成"一行一句"的纯文本。

用途: 给 GPT2 歌词生成器补充同分布语料（现在只有 5.8k 行周杰伦, 远远不够）。
仅供个人学习研究, 请遵守目标站点服务条款, 不要高频请求或公开分发结果。

用法:
    python 爬取歌词.py --singer 周杰伦 林俊杰 陈奕迅
    python 爬取歌词.py --singer-file singers.txt --limit 150
    python 爬取歌词.py --singer 周杰伦 --limit 80 --delay 1.5
    python 爬取歌词.py --list-singers 200        # 先把热门歌手名单拉下来
    python 爬取歌词.py --singer 周杰伦 --force    # 忽略本地缓存重抓

产出:
    corpus/lyrics/<歌手名>.txt      每行一句歌词
    corpus/lyrics/_singer_list.txt  歌手名 -> singer_mid（--list-singers 时生成）
"""

import argparse
import base64
import json
import os
import random
import re
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "corpus", "lyrics")
COOKIE_FILE = os.path.join(HERE, "cookie.txt")        # 放整行 Cookie, 记得加进 .gitignore

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Referer": "https://y.qq.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 登录态: 接口返回 code=2001 时需要
#   方式A(推荐): 把浏览器里整行 Cookie 粘贴到脚本同目录的 cookie.txt
#   方式B: $env:QQ_MUSIC_COOKIE = "uin=o0123456789; qm_keyst=Q_H_L_..."
def _load_cookie():
    raw = os.environ.get("QQ_MUSIC_COOKIE", "").strip()
    if not raw and os.path.isfile(COOKIE_FILE):
        with open(COOKIE_FILE, encoding="utf-8") as f:
            raw = f.read().strip()
    return raw


COOKIE = _load_cookie()


def _cookie_get(key):
    """从 Cookie 字符串里取某个 key 的值"""
    for part in COOKIE.split(";"):
        k, _, v = part.strip().partition("=")
        if k == key:
            return v.strip()
    return ""


# QQ 音乐接口要 comm.uin + comm.authst 才认登录态
UIN = (os.environ.get("QQ_MUSIC_UIN", "").strip()
       or _cookie_get("uin") or _cookie_get("euin") or _cookie_get("wxuin") or "0")
AUTHST = _cookie_get("qm_keyst") or _cookie_get("qqmusic_key")


def comm(ct=24, cv=0):
    """统一 comm 头: 不带 uin/authst 的话接口会返回 code=2001"""
    c = {"ct": ct, "cv": cv, "format": "json", "uin": UIN or "0", "tmeAppID": "qqmusic"}
    if AUTHST:
        c["authst"] = AUTHST
    return c


def headers():
    """请求头: 读到 Cookie 就带上, 否则接口多半返回 code=2001"""
    h = dict(HEADERS)
    if COOKIE:
        h["Cookie"] = COOKIE
    return h


API_SEARCH = "https://c.y.qq.com/soso/fcgi-bin/client_search_cp"
API_SMARTBOX = "https://c.y.qq.com/splcloud/fcgi-bin/smartbox_new.fcg"
API_MUSICU = "https://u.y.qq.com/cgi-bin/musicu.fcg"      # 新版统一入口
API_SINGER_LIST = API_MUSICU
API_LYRIC_MUSICU = API_MUSICU
API_LYRIC_LEGACY = "https://c.y.qq.com/lyric/fcgi-bin/fcg_query_lyric_new.fcg"

# ---- LRC 清洗规则 -----------------------------------------------------------
_LRC_TIME = re.compile(r"\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\]")          # [00:12.34] / [01:02]
_META_TAG = re.compile(r"\[(?:ti|ar|al|by|offset|re|ve|length|kana)\s*:[^\]]*\]", re.I)
_ANY_BRACKET = re.compile(r"\[[^\]]{0,40}\]")                            # [Chorus] [x2] 之类
_NOISE = ("纯音乐", "没有填词", "暂无歌词", "该歌曲暂无", "请您欣赏")
_BAD_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# 署名/制作信息: 冒号前极短且含这些词 -> 整行丢弃。
# 单字关键词必须整个匹配(否则 "台词：" / "戏曲：" 会被误杀), 多字关键词用包含判断
# (这样 "鼓和钢琴：Soulboy" 也能命中)。
_CREDIT_HEAD = re.compile(r"^\s*([^:：]{1,8})\s*[:：]")
_SHORT_CREDIT = {"词", "曲", "监", "鼓", "编", "唱", "词曲"}
_LONG_CREDIT = (
    "作词", "作曲", "编曲", "制作", "出品", "监制", "录音", "录制", "混音", "母带", "吉他", "贝斯",
    "键盘", "钢琴", "弦乐", "和声", "和音", "统筹", "发行", "策划", "企划", "演唱", "原唱", "翻唱",
    "后期", "视觉", "封面", "文案", "设计", "摄影", "美术", "导演", "翻译", "校对", "鸣谢", "致谢",
    "版权", "授权", "助理", "工程", "协力", "编程", "口琴", "小提琴", "大提琴", "长笛", "萨克斯",
    "打击乐", "合成", "配唱", "制作人", "出品人", "发行人", "曲绘", "调教", "混缩", "修音",
)
_CREDIT_EN = re.compile(
    r"^\s*(lyrics?|composed?|arrang\w*|produced?|producer|mixed?|master\w*|guitar|bass|drum\w*|"
    r"piano|strings?|recorded?|engineer\w*|written\s+by|music\s+by|words\s+by)\b", re.I)
# 版权行 / 声明 / 站点水印
_DECLARATION = (
    "未经许可", "不得翻唱", "不得转载", "不得用于", "版权所有", "侵权", "必究",
    "AI训练", "AI 训练", "人工智能", "歌词来自互联网", "歌词编辑", "本歌词", "更多歌词",
    "www.", "http://", "https://", "QQ音乐", "QQ 音乐", "酷狗", "网易云",
)
_COPYRIGHT = re.compile(r"^[℗©®]|[℗©]|\(p\)|\(c\)", re.I)
# 纯英文短行(歌手英文名/制作名单)的特征: 词数少 + 不含语气词
_ASCII_LINE = re.compile(r"^[A-Za-z][A-Za-z'’.\- ]*$")
_ASCII_OK = {
    "yeah", "yea", "oh", "ohh", "ooh", "la", "na", "baby", "hey", "huh", "ah", "ahh",
    "wo", "woo", "woah", "wow", "damn", "girl", "boy", "love", "you", "me", "i", "and",
    "the", "so", "no", "yes", "come", "on", "go", "my", "your", "we", "us", "ha", "haha",
}


# ---------------------------------------------------------------- HTTP
def get_json(url, params=None, method="get", payload=None, retries=3, timeout=15):
    """请求并把响应解析成 dict; QQ 的接口偶尔会包一层 callback(), 这里一并剥掉。"""
    last = None
    for i in range(retries):
        try:
            if method == "post":
                resp = requests.post(url, json=payload, headers=headers(), timeout=timeout)
            else:
                resp = requests.get(url, params=params, headers=headers(), timeout=timeout)
            resp.raise_for_status()
            text = (resp.text or "").strip()
            if not text.startswith(("{", "[")):
                text = text[text.find("{"):text.rfind("}") + 1]
            return json.loads(text)
        except Exception as e:                  # 网络抖动 / 频率限制, 退避重试
            last = e
            time.sleep(1.5 * (i + 1) + random.random())
    print(f"  [请求失败] {url} -> {last}")
    return None


def _dig(data, *keys):
    """安全地一层层取值，任意一层缺失就返回 None，避免每处都写 (a or {}).get(...)"""
    for k in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(k)
    return data


def _dump(tag, data, debug):
    """debug 时先打关键摘要(code / req.code / 各 list 条数), 再打 400 字原文"""
    if not debug:
        return
    if isinstance(data, dict):
        body = _dig(data, "req", "data", "body") or {}
        lens = {k: len(v.get("list") or []) for k, v in body.items()
                if isinstance(v, dict) and "list" in v}
        print(f"  [debug] {tag}: code={data.get('code')} "
              f"req.code={_dig(data, 'req', 'code')} 各list条数={lens}")
    text = json.dumps(data, ensure_ascii=False) if data is not None else "None"
    print(f"  [debug] {tag}(原文前400字): {text[:400]}")


def _search_musicu(name, debug=False):
    """① 新版搜索: music.search.SearchCgiService（QQ 音乐网页自己在用，最稳）"""
    data = get_json(API_SINGER_LIST, method="post", payload={
        "comm": comm("19", "1859"),
        "req": {"method": "DoSearchForQQMusicDesktop",
                "module": "music.search.SearchCgiService",
                "param": {"num_per_page": 5, "page_num": 1,
                          "query": name, "search_type": 0}},
    })
    _dump("musicu", data, debug)
    for s in _dig(data, "req", "data", "body", "singer", "list") or []:
        mid = s.get("mid") or s.get("singer_mid")
        if mid:
            return mid, s.get("name") or s.get("title") or name
    return None


def _search_smartbox(name, debug=False):
    """② 输入框联想接口，很轻量，几乎不会被拦"""
    data = get_json(API_SMARTBOX, {"key": name, "format": "json", "g_tk": 5381})
    _dump("smartbox", data, debug)
    for s in _dig(data, "data", "singer", "itemlist") or []:
        if s.get("mid"):
            return s["mid"], s.get("name") or name
    return None


def _search_client(name, debug=False):
    """③ 老版搜索接口（经常返回空 singer.list，只当兜底）"""
    data = get_json(API_SEARCH, {
        "ct": 24, "qqmusic_ver": 1298, "new_json": 1, "remoteplace": "txt.yqq.song",
        "t": 1, "aggr": 1, "cr": 1, "catZhida": 1, "lossless": 0, "flag_qc": 0,
        "p": 1, "n": 5, "w": name, "g_tk": 5381, "format": "json",
    })
    _dump("client_search", data, debug)
    for s in _dig(data, "data", "singer", "list") or []:
        mid = s.get("singer_mid") or s.get("mid")
        if mid:
            return mid, s.get("singer_name") or s.get("name") or name
    for song in _dig(data, "data", "song", "list") or []:
        for sg in song.get("singer") or []:
            if sg.get("mid"):
                return sg["mid"], sg.get("name") or name
    return None


def search_singer(name, debug=False):
    """歌手名 -> (singer_mid, 显示名)，三个接口依次回退"""
    for fn in (_search_musicu, _search_smartbox, _search_client):
        hit = fn(name, debug=debug)
        if hit:
            return hit
    return None


def list_singers(limit=200, page_size=80):
    """热门歌手列表（对应网页上的 singer_list 页）"""
    singers, page = [], 1
    while len(singers) < limit:
        data = get_json(API_SINGER_LIST, payload={
            "comm": comm(24, 0),
            "req": {"module": "music.musichallSinger.SingerList",
                    "method": "GetSingerList",
                    "param": {"area": -100, "sex": -100, "genre": -100, "index": -100,
                              "page": page, "sin": (page - 1) * page_size, "cur_page": page}},
        }, method="post")
        batch = (((data or {}).get("req") or {}).get("data") or {}).get("singerlist") or []
        if not batch:
            break
        for s in batch:
            mid = s.get("singer_mid") or s.get("mid")
            if mid:
                singers.append((s.get("singer_name") or s.get("name"), mid))
        page += 1
        time.sleep(0.8)
    return singers[:limit]


def _songs_musicu(singer_mid, limit=200, delay=1.0):
    """新版歌曲列表接口（结构会变，拿不到就交给搜索方案）"""
    songs, begin = [], 0
    while len(songs) < limit:
        data = get_json(API_SINGER_LIST, method="post", payload={
            "comm": comm(24, 0),
            "req": {"module": "music.musichallSong.SingerSongs",
                    "method": "GetSingerSongList",
                    "param": {"singerMid": singer_mid, "songNum": 80,
                              "songBegin": begin, "order": 0}},
        })
        batch = _dig(data, "req", "data", "songList") or []
        if not batch:
            break
        for item in batch:
            s = item.get("songInfo") or item
            mid = s.get("mid") or s.get("songmid")
            name = s.get("name") or s.get("title") or s.get("songname")
            if mid and name:
                songs.append({"mid": mid, "name": name, "id": s.get("id") or 0})
        begin += len(batch)
        time.sleep(delay)
    return songs[:limit]


def _songs_by_search(singer_name, singer_mid, limit=200, page_size=30, delay=1.0, debug=False):
    """按歌手名搜单曲, 再用 singer.mid 过滤。

    老接口 fcg_v8_singer_track_c4 已 404, 新版 SingerSongs 常返回空,
    这条是实测能用的主力路径: 综合搜索(search_type=0)的 song.list 里带 singer[].mid。
    注意 search_type 别乱改: 传 1 时接口会返回 code=2001 且所有 list 都为空。
    """
    songs, seen = [], set()
    page = 1
    while len(songs) < limit and page <= 12:
        data = get_json(API_MUSICU, method="post", payload={
            "comm": comm("19", "1859"),
            "req": {"method": "DoSearchForQQMusicDesktop",
                    "module": "music.search.SearchCgiService",
                    "param": {"num_per_page": page_size, "page_num": page,
                              "query": singer_name, "search_type": 0}},
        })
        _dump(f"搜索第{page}页", data, debug)
        if _dig(data, "req", "code") == 2001:
            print("  [提示] 接口要求登录(code=2001)。浏览器登录 y.qq.com, F12 复制 Cookie, "
                  "设到环境变量 QQ_MUSIC_COOKIE 后重跑")
            break
        batch = _dig(data, "req", "data", "body", "song", "list") or []
        if not batch:
            break
        for s in batch:
            mid = s.get("mid") or s.get("songmid")
            name = re.sub(r"<[^>]+>", "", s.get("name") or s.get("title") or "").strip()
            if not mid or not name or mid in seen:
                continue
            # 只留这个歌手自己的歌: mid 精确匹配, 对不上时退回歌手名匹配
            singers = s.get("singer") or []
            if singer_mid and not any(
                    sg.get("mid") == singer_mid
                    or (singer_name and singer_name in re.sub(r"<[^>]+>", "", sg.get("name") or ""))
                    for sg in singers):
                continue
            seen.add(mid)
            songs.append({"mid": mid, "name": name, "id": s.get("id") or 0})
        page += 1
        time.sleep(delay)
    return songs[:limit]


def list_songs(singer_mid, limit=200, page_size=80, delay=1.0, singer_name=None, debug=False):
    """歌手的歌曲列表（songmid 用于取歌词）。

    两条路: 新版 SingerSongs 优先, 拿不到就用搜索接口兜底。
    """
    songs = _songs_musicu(singer_mid, limit, delay)
    if not songs and singer_name:
        print("  [提示] 新版歌曲列表没返回, 改用搜索接口按歌手名取歌")
        songs = _songs_by_search(singer_name, singer_mid, limit, delay=delay, debug=debug)
    return songs[:limit]


# ---------------------------------------------------------------- 歌词
def _lyric_musicu(song):
    """新版接口: music.musichallSong.PlayLyricInfo（返回 base64）"""
    data = get_json(API_LYRIC_MUSICU, method="post", payload={
        "comm": comm(24, 0),
        "req": {"module": "music.musichallSong.PlayLyricInfo",
                "method": "GetPlayLyricInfo",
                "param": {"songMID": song["mid"], "songID": song.get("id") or 0}},
    })
    raw = (((data or {}).get("req") or {}).get("data") or {}).get("lyric") or ""
    if not raw:
        return ""
    try:
        return base64.b64decode(raw).decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _lyric_legacy(song_mid):
    """老接口: fcg_query_lyric_new（nobase64=1 直接给明文 LRC）"""
    data = get_json(API_LYRIC_LEGACY, {
        "songmid": song_mid, "format": "json", "nobase64": 1, "g_tk": 5381,
    })
    return (data or {}).get("lyric") or ""


def fetch_lyric(song):
    return _lyric_musicu(song) or _lyric_legacy(song["mid"])


def _is_title(text, song_name, singer, hard=False):
    """标题行判断: 爬取时手里就有歌名和歌手名, 比事后猜准得多。

    hard=False 只接受"歌名 - 歌手"这种带分隔符的;
    hard=True(仅首尾两行)才接受"去掉歌名/歌手后几乎不剩东西"的纯标题。
    这样 "Susan说 - 陶喆 (David Zee Tao)" 会被删,
    而副歌里正常出现的 "Susan说 Susan说" 不会被误杀。
    """
    names = [n for n in (song_name, singer) if n]
    if not names or len(text) > 40 or not any(n in text for n in names):
        return False
    if re.search(r"[-–—－]", text):
        return True
    if not hard:
        return False
    rest = text
    for n in names:
        rest = rest.replace(n, "")
    rest = re.sub(r"[\s()（）\[\]【】《》<>\"'“”‘’·,，.。!！?？~～]", "", rest)
    return len(rest) <= 2


def _clean_line(raw, song_name="", singer="", hard_title=False, drop_english=True):
    """单行清洗。返回 (文本, 丢弃原因); 要保留时原因为空串。"""
    text = _BAD_CHARS.sub("", raw)
    if _META_TAG.search(text):
        return "", "元信息标签"
    text = _ANY_BRACKET.sub("", text).strip()
    if not text:
        return "", "空行/只有标签"

    if any(n in text for n in _NOISE):
        return "", "纯音乐提示"
    if _COPYRIGHT.search(text):
        return "", "版权符号"
    if _is_title(text, song_name, singer, hard_title):
        return "", "标题行"

    m = _CREDIT_HEAD.match(text)
    if m:
        head = m.group(1).strip()
        if head in _SHORT_CREDIT or any(w in head for w in _LONG_CREDIT):
            return "", f"署名:{head}"
    if _CREDIT_EN.match(text):
        return "", "英文署名"
    if any(k in text for k in _DECLARATION):
        return "", "声明/水印"
    if not re.search(r"[\u4e00-\u9fffA-Za-z]", text):
        return "", "纯符号/数字"

    if drop_english and _ASCII_LINE.match(text):
        words = [w.strip(".,'’-_") for w in text.lower().split()]
        if len(words) <= 4 and not any(w in _ASCII_OK for w in words):
            return "", "纯英文短行(人名)"

    text = text.strip(" -—–·|/\\、,，.。:：;；!！?？\"'“”‘’()（）[]【】<>《》")
    if not text:
        return "", "只有标点"
    return text, ""


def _audit(lines, show=5):
    """写完文件前自查: 把仍然可疑的行打出来, 方便判断规则够不够用"""
    bad = []
    for l in lines:
        m = _CREDIT_HEAD.match(l)
        if m and (m.group(1).strip() in _SHORT_CREDIT
                  or any(w in m.group(1) for w in _LONG_CREDIT)):
            bad.append(("疑似署名", l))
        elif _ASCII_LINE.match(l):
            bad.append(("纯英文", l))
        elif len(l) > 60:
            bad.append(("过长", l))
    if bad:
        print(f"  [自查] 仍有 {len(bad)} 行可疑, 比如:")
        for tag, l in bad[:show]:
            print(f"         {tag}: {l[:50]}")
    return bad


def lrc_to_lines(lrc, song_name="", singer="", dedupe=True, min_len=4,
                 drop_english=True, debug=False):
    """从 LRC / 纯文本歌词里只取真正的歌词行。

    核心判据是 LRC 的 [00:12.34] 时间轴:
      - 带时间轴的行够多时, 只保留这些行。标题行、[ti:]/[ar:] 元信息、歌手署名、
        制作名单、版权声明天然都没有时间轴, 一次性排除, 不用堆正则。
      - 遇到纯文本歌词(整份都没有时间轴)才退回逐行规则清洗。
    保留下来的行仍要再过一遍规则: 时间轴后面同样可能挂 "作词：xxx" / "歌名 - 歌手"。
    """
    timed, plain = [], []
    for raw in (lrc or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        if _LRC_TIME.search(s):
            timed.append(_LRC_TIME.sub("", s).strip())      # 一行可能挂多个时间轴
        elif _META_TAG.search(s):
            continue                                        # [ti:] [ar:] [by:] 直接丢
        else:
            plain.append(s)

    use_timed = len(timed) >= len(plain)
    body = timed if use_timed else plain
    edge = 6 if use_timed else 12           # 标题/署名集中在首尾, 只在这些位置才拿歌名比对

    seen, lines, drops = set(), [], {}
    total = len(body)
    for i, s in enumerate(body):
        at_edge = i < edge or i >= total - edge
        hard = i == 0 or i == total - 1     # 首尾两行才允许"只含歌名/歌手名"就判标题
        text, why = _clean_line(s, song_name if at_edge else "",
                                singer if at_edge else "", hard, drop_english)
        if not text:
            if why:
                drops[why] = drops.get(why, 0) + 1
            continue
        if len(text) < min_len:
            drops["太短"] = drops.get("太短", 0) + 1
            continue
        if dedupe:
            if text in seen:
                drops["重复"] = drops.get("重复", 0) + 1
                continue
            seen.add(text)
        lines.append(text)

    if debug and drops:
        print("    [清洗] " + ", ".join(f"{k} {v}" for k, v in
                                       sorted(drops.items(), key=lambda x: -x[1])))
    return lines


# ---------------------------------------------------------------- 主流程
def crawl_singer(name, out_dir, limit, delay, force, keep_repeat,
                 min_len=4, drop_english=True, debug=False):
    """抓单个歌手的全部歌词, 写到 <out_dir>/<歌手>.txt, 返回成功抓到的歌曲数"""
    safe = re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_") or "unknown"
    out_path = os.path.join(out_dir, f"{safe}.txt")
    if os.path.isfile(out_path) and not force:
        print(f"[跳过] {name} 已有 {out_path}（加 --force 重抓）")
        return 0

    # 支持 "名字@mid" 直接跳过搜索
    if "@" in name:
        title, singer_mid = name.split("@", 1)
        print(f"[歌手] {title} (手动指定 mid={singer_mid})")
    else:
        hit = search_singer(name, debug=debug)
        if not hit:
            print(f"[失败] 搜不到歌手: {name}")
            print("       可在 y.qq.com 点进歌手页，从 URL 里抄 mid，然后用: "
                  f"--singer {name}@<mid>")
            return 0
        singer_mid, title = hit
        print(f"[歌手] {name} -> {title} (mid={singer_mid})")

    songs = list_songs(singer_mid, limit, delay=delay, singer_name=title, debug=debug)
    print(f"[歌曲] 拿到 {len(songs)} 首")
    if not songs:
        print(f"[失败] {name}: 没拿到歌曲列表（接口可能又变了，加 --debug 看返回结构）")
        return 0

    all_lines, ok, done_name = [], 0, set()
    for i, song in enumerate(songs, 1):
        if song["name"] in done_name:                 # 同名不同版本只留一份
            continue
        done_name.add(song["name"])
        time.sleep(delay + random.random() * 0.5)

        lines = lrc_to_lines(fetch_lyric(song), song_name=song["name"], singer=title,
                             dedupe=not keep_repeat, min_len=min_len,
                             drop_english=drop_english, debug=debug)
        if not lines:
            print(f"  [{i}/{len(songs)}] {song['name']}: 跳过（无歌词/纯音乐）")
            continue
        all_lines.extend(lines)
        ok += 1
        print(f"  [{i}/{len(songs)}] {song['name']}: {len(lines)} 行")

    if not all_lines:
        print(f"[失败] {name} 一首都没抓到，多半是被限频了，把 --delay 调大重试")
        return 0

    _audit(all_lines)
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines) + "\n")
    chars = sum(len(l) for l in all_lines)
    print(f"[完成] {name}: {ok} 首, {len(all_lines)} 行, {chars:,} 字符 -> {out_path}")
    return ok


def main():
    parser = argparse.ArgumentParser(description="抓取 QQ 音乐歌手歌词, 清洗成训练语料")
    parser.add_argument("--singer", nargs="*", default=[],
                        help="歌手名, 可给多个; 搜索失败时可写 名字@mid, 如 林俊杰@001BL8BL1N2Z1P")
    parser.add_argument("--singer-file", default=None, help="歌手名列表文件(每行一个)")
    parser.add_argument("--list-singers", type=int, default=0, help="拉取前 N 个热门歌手名单")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=120, help="每个歌手最多抓多少首")
    parser.add_argument("--delay", type=float, default=1.0, help="每次请求间隔秒数, 别低于 1")
    parser.add_argument("--force", action="store_true", help="忽略已有文件重新抓")
    parser.add_argument("--debug", action="store_true", help="打印接口原始返回, 排查用")
    parser.add_argument("--keep-repeat", action="store_true",
                        help="保留副歌重复行（默认去重, 防止模型学会无限重复）")
    parser.add_argument("--min-len", type=int, default=4,
                        help="丢弃长度小于该值的行（过滤 Yeah/Oh/啊）")
    parser.add_argument("--keep-english", action="store_true",
                        help="保留纯英文短行（爬英文歌手时用; 默认当人名/制作名单丢弃）")
    args = parser.parse_args()

    if COOKIE:
        print(f"登录态: 已加载 Cookie（{len(COOKIE)} 字符, uin={UIN}）")
    else:
        print("登录态: 无 Cookie —— 若接口返回 code=2001, 请把 Cookie 粘到 cookie.txt")

    os.makedirs(args.out_dir, exist_ok=True)

    if args.list_singers:
        singers = list_singers(args.list_singers)
        path = os.path.join(args.out_dir, "_singer_list.txt")
        with open(path, "w", encoding="utf-8") as f:
            for name, mid in singers:
                f.write(f"{name}\t{mid}\n")
        print(f"歌手名单 {len(singers)} 个 -> {path}")
        return 0

    names = list(args.singer)
    if args.singer_file and os.path.isfile(args.singer_file):
        with open(args.singer_file, encoding="utf-8") as f:
            names += [l.strip() for l in f if l.strip()]
    if not names:
        print("请用 --singer 指定歌手, 或 --list-singers 先拉名单")
        return 1

    total = 0
    for name in dict.fromkeys(names):              # 去重且保序
        total += crawl_singer(name, args.out_dir, args.limit, args.delay,
                              args.force, args.keep_repeat,
                              min_len=args.min_len,
                              drop_english=not args.keep_english,
                              debug=args.debug)
    print(f"\n全部完成: {total} 首歌 -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
